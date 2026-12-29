"""CPU-prefix / GPU-suffix Qwen2.5 split inference runtime for PACES.

Pinned for Kaggle pretrained runs to `transformers==4.51.3`.
Uses official `Qwen2Model.forward` and `DynamicCache` through `model.forward`;
moves position embeddings/masks to the owning device and serializes hidden states
strictly once per boundary transaction at the first cloud layer `k`.

CONSTRAINTS:
- Contiguous partition: edge owns [0, k), cloud owns [k, L), 1 <= k < L.
- Single request, batch=1, greedy decoding, no KV migration mid-request.
- Single-host Kaggle execution measures real CPU/GPU compute, staging, and codec
  time; remote network latency is application-level emulation and is stored
  separately from measured wall-clock time.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import time
from typing import Any

import torch
from torch import nn

from .codecs import ActivationCodec, encode_token_return
from .network import LinkCondition, LinkEmulator, verify_transaction_accounting
from .util import sync_cuda


@dataclass
class Transaction:
    phase: str
    activation_bytes: int
    token_return_bytes: int
    codec_encode_ms: float
    codec_decode_ms: float
    emulated_link_ms: float
    staging_ms: float = 0.0
    rtt_ms: float = 0.0
    serialization_ms: float = 0.0
    queue_jitter_ms: float = 0.0
    codec: str = "fp16"
    tensor_shape: tuple[int, ...] = ()


@dataclass
class LatencyBreakdown:
    """Disjoint latency components (milliseconds), separating measured vs emulated."""
    admission_ms: float = 0.0
    queue_ms: float = 0.0
    edge_compute_ms: float = 0.0
    cloud_compute_ms: float = 0.0
    codec_encode_ms: float = 0.0
    codec_decode_ms: float = 0.0
    staging_ms: float = 0.0
    link_propagation_ms: float = 0.0
    link_serialization_ms: float = 0.0
    link_queue_jitter_ms: float = 0.0
    sampling_ms: float = 0.0
    reconfiguration_ms: float = 0.0
    measured_fields: tuple[str, ...] = (
        "edge_compute_ms",
        "cloud_compute_ms",
        "codec_encode_ms",
        "codec_decode_ms",
        "staging_ms",
        "sampling_ms",
        "reconfiguration_ms",
    )
    emulated_fields: tuple[str, ...] = (
        "queue_ms",
        "link_propagation_ms",
        "link_serialization_ms",
        "link_queue_jitter_ms",
    )

    def validate(self) -> None:
        for fld in (
            "admission_ms",
            "queue_ms",
            "edge_compute_ms",
            "cloud_compute_ms",
            "codec_encode_ms",
            "codec_decode_ms",
            "staging_ms",
            "link_propagation_ms",
            "link_serialization_ms",
            "link_queue_jitter_ms",
            "sampling_ms",
            "reconfiguration_ms",
        ):
            val = getattr(self, fld)
            if val < 0.0:
                raise ValueError(f"Latency component {fld} must be non-negative, got {val}")

    def total_emulated_link_ms(self) -> float:
        return self.link_propagation_ms + self.link_serialization_ms + self.link_queue_jitter_ms


@dataclass
class GenerationResult:
    prompt_tokens: int
    generated_token_ids: list[int]
    generated_text: str
    mode: str
    split_cut: int
    prefill_codec: str
    decode_codec: str
    ttft_measured_ms: float
    decode_intervals_measured_ms: list[float]
    e2e_measured_ms: float
    emulated_network_ms: float
    estimated_ttft_with_emulated_network_ms: float
    estimated_e2e_with_emulated_network_ms: float
    total_boundary_wire_bytes: int
    transactions: list[dict]
    model_revision: str
    cpu_memory_rss_bytes: int | None
    gpu_peak_bytes: int
    timing_kind: str = "REAL_CPU_GPU_PLUS_APPLICATION_LEVEL_NETWORK_EMULATION"
    tpot_measured_ms: float | None = None
    tokenizer_revision: str = "main"
    model_config_hash: str = ""
    model_dtype: str = "float32"
    gpu_reserved_bytes: int = 0
    kv_cache_summary: dict[str, Any] = field(default_factory=dict)
    latency_breakdown: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_kv_cache_bytes(
    num_layers_worker: int,
    seq_len: int,
    num_kv_heads: int,
    head_dim: int,
    *,
    dtype_bytes: int = 2,
    batch_eff: int = 1,
    meta_bytes: int = 0,
) -> int:
    """Analytical KV-cache upper estimate matching manuscript Eq. (12):
    M_bar_KV = 2 * L_i(k) * B_eff * T_max * n_kv * d_h * b_kv + M_meta.
    """
    if num_layers_worker < 0 or seq_len < 0 or num_kv_heads <= 0 or head_dim <= 0 or dtype_bytes <= 0 or batch_eff <= 0:
        raise ValueError("Invalid KV-cache dimension parameters")
    return int(2 * num_layers_worker * batch_eff * seq_len * num_kv_heads * head_dim * dtype_bytes + meta_bytes)


def inspect_kv_cache(cache: Any) -> dict[str, Any]:
    """Extract per-layer KV tensor devices, sequence lengths, shapes, and byte footprints."""
    if cache is None:
        return {"layers": [], "total_bytes": 0, "seq_len": 0}

    layers_info: list[dict[str, Any]] = []
    # Transformers 4.51.3 DynamicCache uses key_cache / value_cache lists.
    if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        pairs = list(zip(cache.key_cache, cache.value_cache))
    # Transformers 5.x DynamicCache uses .layers list of DynamicLayer objects with .keys/.values
    elif hasattr(cache, "layers"):
        pairs = []
        for lyr in cache.layers:
            k = getattr(lyr, "keys", None)
            v = getattr(lyr, "values", None)
            if k is not None and v is not None:
                pairs.append((k, v))
    elif isinstance(cache, (tuple, list)):
        pairs = [(p[0], p[1]) for p in cache if p is not None and len(p) >= 2]
    else:
        return {"layers": [], "total_bytes": 0, "seq_len": 0, "cache_type": type(cache).__name__}

    total_bytes = 0
    seq_lens: list[int] = []
    for idx, (k, v) in enumerate(pairs):
        if k is None or v is None:
            continue
        k_bytes = int(k.numel() * k.element_size())
        v_bytes = int(v.numel() * v.element_size())
        total_bytes += k_bytes + v_bytes
        seq_len = int(k.shape[-2]) if k.ndim >= 2 else 0
        seq_lens.append(seq_len)
        layers_info.append(
            {
                "layer": idx,
                "key_device": str(k.device),
                "value_device": str(v.device),
                "key_shape": list(k.shape),
                "value_shape": list(v.shape),
                "seq_len": seq_len,
                "dtype": str(k.dtype),
                "nbytes": k_bytes + v_bytes,
            }
        )
    return {
        "layer_count": len(layers_info),
        "seq_len": seq_lens[0] if seq_lens else 0,
        "all_seq_lens_equal": len(set(seq_lens)) <= 1,
        "total_bytes": total_bytes,
        "layers": layers_info,
    }


def model_config_hash(config: Any) -> str:
    """Deterministic SHA-256 over architecture fields relevant to partitioning."""
    fields = {
        "model_type": getattr(config, "model_type", None),
        "num_hidden_layers": getattr(config, "num_hidden_layers", None),
        "hidden_size": getattr(config, "hidden_size", None),
        "intermediate_size": getattr(config, "intermediate_size", None),
        "num_attention_heads": getattr(config, "num_attention_heads", None),
        "num_key_value_heads": getattr(config, "num_key_value_heads", None),
        "vocab_size": getattr(config, "vocab_size", None),
        "max_position_embeddings": getattr(config, "max_position_embeddings", None),
        "rope_theta": getattr(config, "rope_theta", None),
    }
    return hashlib.sha256(json.dumps(fields, sort_keys=True, default=str).encode("utf-8")).hexdigest()


class _CloudLayer(nn.Module):
    """Adapts Qwen2DecoderLayer forward kwargs onto the suffix device.

    If `first_cloud=True`, the boundary codec receives the hidden state produced
    by the last edge layer `k-1`. All cloud layers receive RoPE embeddings and
    position/causal masks converted to `target_device`. DynamicCache keeps each
    layer's KV tensors on its owning device.
    """

    def __init__(self, inner: nn.Module, owner: "QwenSplitRunner", first_cloud: bool = False, target_device: str = "cuda:0"):
        super().__init__()
        self.inner = inner
        self.owner = owner
        self.first_cloud = first_cloud
        self.target_device = target_device

    def forward(self, hidden_states, **kwargs):
        if self.first_cloud:
            hidden_states = self.owner.cross_boundary(hidden_states)
        else:
            expected_type = "cuda" if self.target_device.startswith("cuda") else "cpu"
            if hidden_states.device.type != expected_type:
                raise AssertionError(
                    f"unexpected {hidden_states.device.type} hidden state after boundary; expected {expected_type}"
                )
        for key in ("position_ids", "cache_position", "attention_mask"):
            v = kwargs.get(key)
            if isinstance(v, torch.Tensor) and str(v.device) != self.target_device:
                kwargs[key] = v.to(self.target_device)
        pe = kwargs.get("position_embeddings")
        if pe is not None:
            kwargs["position_embeddings"] = tuple(
                v.to(self.target_device) if isinstance(v, torch.Tensor) and str(v.device) != self.target_device else v
                for v in pe
            )
        return self.inner(hidden_states, **kwargs)


class QwenSplitRunner:
    """Deterministic Qwen2/Qwen2.5 split runner supporting cloud, edge, split, gpu_split, and cpu_split."""

    def __init__(
        self,
        model,
        tokenizer,
        revision: str = "main",
        tokenizer_revision: str = "main",
        group_size: int = 64,
        seed: int = 17,
    ):
        if model.config.model_type != "qwen2":
            raise ValueError(f"Only Qwen2 architecture supported, got {model.config.model_type}")
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.revision = revision
        self.tokenizer_revision = tokenizer_revision
        self.config_hash = model_config_hash(model.config)
        self.group_size = int(group_size)
        self.seed = int(seed)
        self.mode = "unset"
        self.cut = 0
        self.target_cloud_device = "cuda:0"
        self.current_phase = "prefill"
        self.prefill_codec = "fp16"
        self.decode_codec = "fp16"
        self.link = LinkCondition(100, 10)
        self.transactions: list[Transaction] = []
        self.emulator = LinkEmulator(seed=seed, sleep=False)
        self.original_layers = list(model.model.layers)
        self._boundary_cross_ms: float = 0.0

    @property
    def num_layers(self) -> int:
        return int(self.model.config.num_hidden_layers)

    @property
    def hidden_size(self) -> int:
        return int(self.model.config.hidden_size)

    @property
    def num_key_value_heads(self) -> int:
        return int(getattr(self.model.config, "num_key_value_heads", self.model.config.num_attention_heads))

    @property
    def head_dim(self) -> int:
        return int(getattr(self.model.config, "head_dim", self.hidden_size // int(self.model.config.num_attention_heads)))

    @property
    def model_dtype(self) -> str:
        first_param = next(self.model.parameters(), None)
        return str(first_param.dtype) if first_param is not None else "unknown"

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str,
        revision: str = "main",
        tokenizer_revision: str | None = None,
        dtype: str = "float32",
        *,
        enforce_pinned_transformers: bool = True,
    ) -> "QwenSplitRunner":
        import transformers

        if enforce_pinned_transformers and transformers.__version__ != "4.51.3":
            raise RuntimeError(f"Pin transformers==4.51.3; detected {transformers.__version__}")
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok_rev = tokenizer_revision or revision
        if dtype == "float32":
            torch_dtype = torch.float32
        elif dtype == "float16":
            torch_dtype = torch.float16
        elif dtype == "bfloat16":
            torch_dtype = torch.bfloat16
        else:
            raise ValueError(f"Unsupported dtype: {dtype}")

        tok = AutoTokenizer.from_pretrained(repo_id, revision=tok_rev, trust_remote_code=False)
        model = AutoModelForCausalLM.from_pretrained(
            repo_id,
            revision=revision,
            torch_dtype=torch_dtype,
            attn_implementation="eager",
            trust_remote_code=False,
            low_cpu_mem_usage=True,
        )
        resolved = getattr(model.config, "_commit_hash", None) or revision
        resolved_tok = getattr(tok, "init_kwargs", {}).get("_commit_hash") or tok_rev
        return cls(model, tok, revision=resolved, tokenizer_revision=resolved_tok)

    def set_placement(self, mode: str, cut: int = 0) -> float:
        """Apply layer placement and return measured reconfiguration time in milliseconds."""
        valid_modes = ("cloud", "edge", "split", "gpu_split", "cpu_split")
        if mode not in valid_modes:
            raise ValueError(f"Unsupported mode {mode!r}; expected one of {valid_modes}")
        is_split = mode in ("split", "gpu_split", "cpu_split")
        if is_split and (cut < 1 or cut >= len(self.original_layers)):
            raise ValueError(f"split cut must be in [1, {len(self.original_layers) - 1}], got {cut}")
        if not is_split and cut != 0:
            raise ValueError("non-split cut must be zero")
        if not torch.cuda.is_available() and mode in ("cloud", "split", "gpu_split"):
            raise RuntimeError("GPU required for cloud/split/gpu_split; choose Kaggle Settings > Accelerator > GPU")
        if self.mode == mode and self.cut == cut:
            return 0.0

        sync_cuda()
        t0 = time.perf_counter()
        self.model.model.layers = nn.ModuleList(self.original_layers)
        for layer in self.original_layers:
            layer.to("cpu")
        self.model.model.embed_tokens.to("cpu")
        self.model.model.rotary_emb.to("cpu")
        self.model.model.norm.to("cpu")
        self.model.lm_head.to("cpu")

        if mode == "cloud":
            self.target_cloud_device = "cuda:0"
            self.model.to("cuda:0")
        elif mode == "edge":
            self.target_cloud_device = "cpu"
        elif mode == "cpu_split":
            self.target_cloud_device = "cpu"
            self.model.model.layers = nn.ModuleList(
                [
                    lyr if i < cut else _CloudLayer(lyr, self, first_cloud=(i == cut), target_device="cpu")
                    for i, lyr in enumerate(self.original_layers)
                ]
            )
        elif mode == "gpu_split":
            self.target_cloud_device = "cuda:0"
            self.model.to("cuda:0")
            self.model.model.layers = nn.ModuleList(
                [
                    lyr if i < cut else _CloudLayer(lyr, self, first_cloud=(i == cut), target_device="cuda:0")
                    for i, lyr in enumerate(self.original_layers)
                ]
            )
        elif mode == "split":
            self.target_cloud_device = "cuda:0"
            for i in range(cut, len(self.original_layers)):
                self.original_layers[i].to("cuda:0")
            self.model.model.norm.to("cuda:0")
            self.model.lm_head.to("cuda:0")
            self.model.model.layers = nn.ModuleList(
                [
                    lyr if i < cut else _CloudLayer(lyr, self, first_cloud=(i == cut), target_device="cuda:0")
                    for i, lyr in enumerate(self.original_layers)
                ]
            )
        self.mode = mode
        self.cut = cut
        sync_cuda()
        return (time.perf_counter() - t0) * 1000.0

    def cross_boundary(self, h: torch.Tensor) -> torch.Tensor:
        if self.mode not in ("split", "gpu_split", "cpu_split"):
            return h
        if self.mode == "split" and h.device.type != "cpu":
            raise AssertionError("split edge hidden state must be on CPU")
        codec = self.prefill_codec if self.current_phase == "prefill" else self.decode_codec
        t0 = time.perf_counter()
        packed = ActivationCodec(codec, self.group_size).encode(h)
        decoded = ActivationCodec.decode(packed, device=self.target_cloud_device, dtype=h.dtype)
        self._boundary_cross_ms += (time.perf_counter() - t0) * 1000.0
        # Boundary transaction returns a 4-byte int32 token ID from cloud to edge.
        ret_bytes = len(encode_token_return(0))
        link = self.emulator.transmit(packed.nbytes, ret_bytes, self.link)
        self.transactions.append(
            Transaction(
                phase=self.current_phase,
                activation_bytes=packed.nbytes,
                token_return_bytes=ret_bytes,
                codec_encode_ms=packed.encode_ms,
                codec_decode_ms=decoded.decode_ms,
                emulated_link_ms=link.link_delay_ms,
                staging_ms=packed.staging_ms + decoded.staging_ms,
                rtt_ms=link.rtt_ms,
                serialization_ms=link.serialization_ms,
                queue_jitter_ms=link.queue_jitter_ms,
                codec=codec,
                tensor_shape=tuple(int(d) for d in h.shape),
            )
        )
        return decoded.tensor

    def generate(
        self,
        prompt: str,
        mode: str = "cloud",
        cut: int = 0,
        prefill_codec: str = "fp16",
        decode_codec: str = "fp16",
        link: LinkCondition | None = None,
        max_new_tokens: int = 8,
        force_length: bool = True,
        *,
        return_step_logits: bool = False,
    ) -> tuple[GenerationResult, float] | tuple[GenerationResult, float, list[torch.Tensor]]:
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        is_split = mode in ("split", "gpu_split", "cpu_split")
        if not is_split and (prefill_codec != "fp16" or decode_codec != "fp16"):
            raise ValueError("no activation boundary exists in non-split modes")

        setup_ms = self.set_placement(mode, cut)
        self.prefill_codec = prefill_codec
        self.decode_codec = decode_codec
        self.link = link or LinkCondition(100, 10)
        self.current_phase = "prefill"
        self.transactions = []
        self._boundary_cross_ms = 0.0
        self.emulator = LinkEmulator(self.seed, sleep=False)
        self.model.eval()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        input_ids = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=True)["input_ids"]
        dev = "cuda:0" if mode in ("cloud", "gpu_split") else "cpu"
        input_ids = input_ids.to(dev)
        prompt_tokens = int(input_ids.shape[-1])
        generated: list[int] = []
        intervals: list[float] = []
        step_logits: list[torch.Tensor] = []
        cache = None
        rss = None
        sampling_ms = 0.0

        try:
            import psutil
            proc = psutil.Process()
        except ImportError:
            proc = None

        with torch.inference_mode():
            sync_cuda()
            start = time.perf_counter()
            out = self.model(
                input_ids=input_ids,
                past_key_values=cache,
                use_cache=True,
                return_dict=True,
                logits_to_keep=1,
            )
            sync_cuda()
            time_prefill = (time.perf_counter() - start) * 1000.0
            cache = out.past_key_values

            s0 = time.perf_counter()
            last_logits = out.logits[:, -1, :]
            if return_step_logits:
                step_logits.append(last_logits.detach().cpu().float())
            next_id = int(last_logits.argmax(-1).item())
            sampling_ms += (time.perf_counter() - s0) * 1000.0
            generated.append(next_id)
            prev = next_id
            if proc:
                rss = proc.memory_info().rss

            while len(generated) < max_new_tokens:
                if not force_length and prev == self.tokenizer.eos_token_id:
                    break
                self.current_phase = "decode"
                step_ids = torch.tensor([[prev]], dtype=torch.long, device=dev)
                sync_cuda()
                t0 = time.perf_counter()
                out = self.model(
                    input_ids=step_ids,
                    past_key_values=cache,
                    use_cache=True,
                    return_dict=True,
                    logits_to_keep=1,
                )
                sync_cuda()
                intervals.append((time.perf_counter() - t0) * 1000.0)
                cache = out.past_key_values

                s0 = time.perf_counter()
                last_logits = out.logits[:, -1, :]
                if return_step_logits:
                    step_logits.append(last_logits.detach().cpu().float())
                prev = int(last_logits.argmax(-1).item())
                sampling_ms += (time.perf_counter() - s0) * 1000.0
                generated.append(prev)

        tx_dicts = [asdict(x) for x in self.transactions]
        verify_transaction_accounting(len(generated), tx_dicts, is_split=is_split)

        network = sum(tx.emulated_link_ms for tx in self.transactions)
        prelink = sum(tx.emulated_link_ms for tx in self.transactions if tx.phase == "prefill")
        total = time_prefill + sum(intervals)
        # TPOT is strictly undefined (None / N/A) when G == 1.
        tpot_measured = (sum(intervals) / len(intervals)) if len(intervals) > 0 else None

        if proc:
            rss = max(rss or 0, proc.memory_info().rss)
        peak_alloc = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
        peak_reserved = int(torch.cuda.max_memory_reserved()) if torch.cuda.is_available() else 0

        codec_enc = sum(tx.codec_encode_ms for tx in self.transactions)
        codec_dec = sum(tx.codec_decode_ms for tx in self.transactions)
        staging = sum(tx.staging_ms for tx in self.transactions)
        pure_compute_ms = max(0.0, total - self._boundary_cross_ms)
        if mode == "cloud":
            edge_comp, cloud_comp = 0.0, pure_compute_ms
        elif mode == "edge":
            edge_comp, cloud_comp = pure_compute_ms, 0.0
        else:
            frac = cut / float(self.num_layers)
            edge_comp = pure_compute_ms * frac
            cloud_comp = pure_compute_ms * (1.0 - frac)

        breakdown = LatencyBreakdown(
            admission_ms=0.0,
            queue_ms=0.0,
            edge_compute_ms=edge_comp,
            cloud_compute_ms=cloud_comp,
            codec_encode_ms=codec_enc,
            codec_decode_ms=codec_dec,
            staging_ms=staging,
            link_propagation_ms=sum(tx.rtt_ms for tx in self.transactions),
            link_serialization_ms=sum(tx.serialization_ms for tx in self.transactions),
            link_queue_jitter_ms=sum(tx.queue_jitter_ms for tx in self.transactions),
            sampling_ms=sampling_ms,
            reconfiguration_ms=setup_ms,
        )
        breakdown.validate()

        kv_summary = inspect_kv_cache(cache)

        rec = GenerationResult(
            prompt_tokens=prompt_tokens,
            generated_token_ids=generated,
            generated_text=self.tokenizer.decode(generated, skip_special_tokens=True),
            mode=mode,
            split_cut=cut,
            prefill_codec=prefill_codec,
            decode_codec=decode_codec,
            ttft_measured_ms=time_prefill,
            decode_intervals_measured_ms=intervals,
            e2e_measured_ms=total,
            emulated_network_ms=network,
            estimated_ttft_with_emulated_network_ms=time_prefill + prelink,
            estimated_e2e_with_emulated_network_ms=total + network,
            total_boundary_wire_bytes=sum(x.activation_bytes + x.token_return_bytes for x in self.transactions),
            transactions=tx_dicts,
            model_revision=self.revision,
            cpu_memory_rss_bytes=rss,
            gpu_peak_bytes=peak_alloc,
            tpot_measured_ms=tpot_measured,
            tokenizer_revision=self.tokenizer_revision,
            model_config_hash=self.config_hash,
            model_dtype=self.model_dtype,
            gpu_reserved_bytes=peak_reserved,
            kv_cache_summary=kv_summary,
            latency_breakdown=asdict(breakdown),
        )
        if return_step_logits:
            return rec, setup_ms, step_logits
        return rec, setup_ms

    def score_continuation(
        self,
        prefix_text: str,
        continuation_text: str,
        mode: str = "cloud",
        cut: int = 0,
        prefill_codec: str = "fp16",
        decode_codec: str = "fp16",
    ) -> dict[str, Any]:
        """Teacher-forced token NLL with actual cached prefill and decode passes."""
        if not prefix_text.strip() or not continuation_text.strip():
            raise ValueError("prefix and continuation must be non-empty")
        is_split = mode in ("split", "gpu_split", "cpu_split")
        self.set_placement(mode, cut if is_split else 0)
        self.prefill_codec = prefill_codec
        self.decode_codec = decode_codec
        self.current_phase = "prefill"
        self.transactions = []
        self.emulator = LinkEmulator(self.seed, sleep=False)

        prefix = self.tokenizer(prefix_text, return_tensors="pt", add_special_tokens=False)["input_ids"]
        target = self.tokenizer(continuation_text, return_tensors="pt", add_special_tokens=False)["input_ids"]
        if prefix.numel() == 0 or target.numel() == 0:
            raise ValueError("tokenization produced an empty sequence")
        dev = "cuda:0" if mode in ("cloud", "gpu_split") else "cpu"
        prefix = prefix.to(dev)
        target = target.to(dev)
        cache = None
        nll = 0.0
        import torch.nn.functional as F

        with torch.inference_mode():
            out = self.model(
                input_ids=prefix,
                past_key_values=cache,
                use_cache=True,
                return_dict=True,
                logits_to_keep=1,
            )
            cache = out.past_key_values
            logp = F.log_softmax(out.logits[:, -1, :].float(), dim=-1)
            nll -= float(logp[0, target[0, 0]].item())
            for idx in range(1, int(target.shape[1])):
                self.current_phase = "decode"
                out = self.model(
                    input_ids=target[:, idx - 1 : idx],
                    past_key_values=cache,
                    use_cache=True,
                    return_dict=True,
                    logits_to_keep=1,
                )
                cache = out.past_key_values
                logp = F.log_softmax(out.logits[:, -1, :].float(), dim=-1)
                nll -= float(logp[0, target[0, idx]].item())

        return {
            "nll": nll,
            "target_tokens": int(target.shape[1]),
            "token_avg_nll": nll / int(target.shape[1]),
            "mode": mode,
            "cut": cut,
            "prefill_codec": prefill_codec,
            "decode_codec": decode_codec,
            "metric_kind": "TEACHER_FORCED_CONTINUATION_NLL",
        }

    def close(self) -> None:
        self.model.model.layers = nn.ModuleList(self.original_layers)
        self.mode = "unset"
        self.cut = 0


def compare_split_equivalence(
    runner: QwenSplitRunner,
    prompt: str,
    cut: int,
    *,
    max_new_tokens: int = 4,
    reference_mode: str = "cloud",
    split_mode: str = "gpu_split",
    prefill_codec: str = "fp16",
    decode_codec: str = "fp16",
) -> dict[str, Any]:
    """Gate 4B equivalence check: token IDs, per-step logit error, KV-cache length, transaction count."""
    ref_res, _, ref_logits = runner.generate(
        prompt,
        mode=reference_mode,
        cut=0,
        max_new_tokens=max_new_tokens,
        force_length=True,
        return_step_logits=True,
    )
    spl_res, _, spl_logits = runner.generate(
        prompt,
        mode=split_mode,
        cut=cut,
        prefill_codec=prefill_codec,
        decode_codec=decode_codec,
        max_new_tokens=max_new_tokens,
        force_length=True,
        return_step_logits=True,
    )

    per_step_max_err = [float((a - b).abs().max().item()) for a, b in zip(ref_logits, spl_logits)]
    per_step_mean_err = [float((a - b).abs().mean().item()) for a, b in zip(ref_logits, spl_logits)]
    tokens_exact = ref_res.generated_token_ids == spl_res.generated_token_ids
    expected_kv_len = ref_res.prompt_tokens + max_new_tokens - 1
    kv_len_ok = (
        spl_res.kv_cache_summary.get("seq_len") == expected_kv_len
        and bool(spl_res.kv_cache_summary.get("all_seq_lens_equal", False))
    )
    phases = [t["phase"] for t in spl_res.transactions]
    tx_ok = phases == (["prefill"] + ["decode"] * (max_new_tokens - 1))

    return {
        "tokens_exact_match": tokens_exact,
        "reference_token_ids": ref_res.generated_token_ids,
        "split_token_ids": spl_res.generated_token_ids,
        "max_logit_abs_error": max(per_step_max_err) if per_step_max_err else 0.0,
        "mean_logit_abs_error": sum(per_step_mean_err) / len(per_step_mean_err) if per_step_mean_err else 0.0,
        "per_step_max_logit_error": per_step_max_err,
        "kv_cache_expected_seq_len": expected_kv_len,
        "kv_cache_actual_seq_len": spl_res.kv_cache_summary.get("seq_len"),
        "kv_cache_length_ok": kv_len_ok,
        "transaction_phases_ok": tx_ok,
        "transaction_count": len(spl_res.transactions),
        "total_boundary_wire_bytes": spl_res.total_boundary_wire_bytes,
        "passed": bool(tokens_exact and kv_len_ok and tx_ok),
    }
