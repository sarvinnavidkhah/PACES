"""Real whole-request and per-layer profiling with held-out calibration validation.

Emulated network latency is explicitly excluded from compute timings.
Warm-up iterations are separated from measured repeats, and raw timing samples
are retained alongside summary statistics.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
import statistics
import time
from typing import Any

import numpy as np

from .codecs import ActivationCodec
from .manifest import compute_source_tree_hash
from .network import LinkCondition
from .qwen_split import QwenSplitRunner, estimate_kv_cache_bytes, model_config_hash
from .util import hardware, sync_cuda, write_json


def make_prompt(tokenizer, length: int) -> str:
    if length <= 1:
        raise ValueError("length must be >1")
    seed = "The following is an intentionally repeated benchmark sentence about networking and AI. "
    candidate = seed * max(2, length // 8)
    ids = tokenizer(candidate, add_special_tokens=False)["input_ids"]
    if len(ids) < length:
        ids = ids * (length // max(1, len(ids)) + 2)
    ids = ids[:length]
    return tokenizer.decode(ids, skip_special_tokens=False)


@dataclass(frozen=True)
class LayerTimingRecord:
    device: str  # "edge" (cpu) or "cloud" (cuda:0)
    layer_index: int
    phase: str  # "prefill" or "decode"
    context_tokens: int
    batch_size: int
    samples_ms: tuple[float, ...]
    median_ms: float
    mean_ms: float
    weight_bytes: int


@dataclass
class LayerProfileTable:
    """Per-layer compute, non-layer overhead, codec, and memory profile (`paces.layer-profile.v1`)."""
    model_id: str
    model_revision: str
    num_layers: int
    hidden_size: int
    num_kv_heads: int
    head_dim: int
    model_dtype: str
    edge_prefill_ms: dict[int, list[float]]  # prompt_len -> [t_{e,0}, ..., t_{e,L-1}]
    cloud_prefill_ms: dict[int, list[float]]
    edge_decode_ms: dict[int, list[float]]   # context_len -> [t_{e,0}, ..., t_{e,L-1}]
    cloud_decode_ms: dict[int, list[float]]
    edge_non_layer_prefill_ms: dict[int, float] = field(default_factory=dict)
    cloud_non_layer_prefill_ms: dict[int, float] = field(default_factory=dict)
    edge_non_layer_decode_ms: dict[int, float] = field(default_factory=dict)
    cloud_non_layer_decode_ms: dict[int, float] = field(default_factory=dict)
    codec_prefill_ms: dict[tuple[int, str], float] = field(default_factory=dict)
    codec_decode_ms: dict[str, float] = field(default_factory=dict)
    staging_prefill_ms: dict[int, float] = field(default_factory=dict)
    staging_decode_ms: float = 0.0
    layer_weight_mb: list[float] = field(default_factory=list)
    non_layer_weight_mb: float = 0.0
    runtime_overhead_mb: float = 128.0
    provenance: str = "MEASURED_KAGGLE_CPU_GPU_WITHOUT_EMULATED_LINK"
    schema_version: str = "paces.layer-profile.v1"

    def predict_request(
        self,
        mode: str,
        cut: int,
        prompt_tokens: int,
        generated_tokens: int,
        prefill_codec: str = "fp16",
        decode_codec: str = "fp16",
        *,
        kv_dtype_bytes: int = 2,
        margin_mb: float = 64.0,
    ) -> dict[str, Any]:
        """Predict prefix/suffix compute latency and conservative memory bounds.

        Refuses unprofiled prompt/context buckets instead of silently extrapolating.
        """
        if prompt_tokens not in self.edge_prefill_ms or prompt_tokens not in self.cloud_prefill_ms:
            raise KeyError(f"Prompt bucket {prompt_tokens} not in per-layer profile")
        if generated_tokens <= 0:
            raise ValueError("generated_tokens must be positive")

        if mode == "cloud":
            if cut != 0:
                raise ValueError("cloud mode requires cut == 0")
            prefill_ms = sum(self.cloud_prefill_ms[prompt_tokens]) + self.cloud_non_layer_prefill_ms.get(prompt_tokens, 0.0)
            decode_per_tok = self._predict_decode_step(mode, 0, prompt_tokens, generated_tokens, "fp16")
            edge_layers, cloud_layers = 0, self.num_layers
        elif mode == "edge":
            if cut != 0:
                raise ValueError("edge mode requires cut == 0")
            prefill_ms = sum(self.edge_prefill_ms[prompt_tokens]) + self.edge_non_layer_prefill_ms.get(prompt_tokens, 0.0)
            decode_per_tok = self._predict_decode_step(mode, 0, prompt_tokens, generated_tokens, "fp16")
            edge_layers, cloud_layers = self.num_layers, 0
        elif mode == "split":
            if not 1 <= cut < self.num_layers:
                raise ValueError(f"split cut must be in [1, {self.num_layers - 1}]")
            e_pre = sum(self.edge_prefill_ms[prompt_tokens][:cut]) + self.edge_non_layer_prefill_ms.get(prompt_tokens, 0.0)
            c_pre = sum(self.cloud_prefill_ms[prompt_tokens][cut:]) + self.cloud_non_layer_prefill_ms.get(prompt_tokens, 0.0)
            codec_pre = self.codec_prefill_ms.get((prompt_tokens, prefill_codec), 0.0)
            stage_pre = self.staging_prefill_ms.get(prompt_tokens, 0.0)
            prefill_ms = e_pre + c_pre + codec_pre + stage_pre
            decode_per_tok = self._predict_decode_step(mode, cut, prompt_tokens, generated_tokens, decode_codec)
            edge_layers, cloud_layers = cut, self.num_layers - cut
        else:
            raise ValueError(f"Unsupported mode: {mode}")

        decode_steps = max(0, generated_tokens - 1)
        e2e_ms = prefill_ms + (decode_steps * decode_per_tok if decode_per_tok is not None else 0.0)

        # Conservative memory bounds matching Eq. (12)-(13).
        t_max = prompt_tokens + generated_tokens
        edge_w = sum(self.layer_weight_mb[:edge_layers]) + (self.non_layer_weight_mb if edge_layers > 0 else 0.0)
        cloud_w = sum(self.layer_weight_mb[self.num_layers - cloud_layers :]) + (
            self.non_layer_weight_mb if cloud_layers > 0 else 0.0
        )
        edge_kv = estimate_kv_cache_bytes(
            edge_layers, t_max, self.num_kv_heads, self.head_dim, dtype_bytes=kv_dtype_bytes
        ) / 1048576.0
        cloud_kv = estimate_kv_cache_bytes(
            cloud_layers, t_max, self.num_kv_heads, self.head_dim, dtype_bytes=kv_dtype_bytes
        ) / 1048576.0
        edge_mem = (edge_w + edge_kv + self.runtime_overhead_mb + margin_mb) if edge_layers > 0 else 0.0
        cloud_mem = (cloud_w + cloud_kv + self.runtime_overhead_mb + margin_mb) if cloud_layers > 0 else 0.0

        return {
            "mode": mode,
            "cut": cut,
            "prompt_tokens": prompt_tokens,
            "generated_tokens": generated_tokens,
            "prefill_codec": prefill_codec,
            "decode_codec": decode_codec,
            "predicted_ttft_compute_ms": float(prefill_ms),
            "predicted_tpot_compute_ms": float(decode_per_tok) if decode_per_tok is not None else None,
            "predicted_e2e_compute_ms": float(e2e_ms),
            "predicted_edge_mem_bound_mb": float(edge_mem),
            "predicted_cloud_mem_bound_mb": float(cloud_mem),
        }

    def _predict_decode_step(
        self,
        mode: str,
        cut: int,
        prompt_tokens: int,
        generated_tokens: int,
        decode_codec: str,
    ) -> float | None:
        if generated_tokens <= 1:
            return None  # TPOT is N/A for G=1
        if not self.edge_decode_ms or not self.cloud_decode_ms:
            raise KeyError("Per-layer decode profiles are empty")
        # Require exact context bucket for prompt_tokens (no silent extrapolation beyond profiled context).
        if prompt_tokens not in self.edge_decode_ms or prompt_tokens not in self.cloud_decode_ms:
            raise KeyError(f"Decode context bucket {prompt_tokens} not in per-layer profile")
        if mode == "cloud":
            return sum(self.cloud_decode_ms[prompt_tokens]) + self.cloud_non_layer_decode_ms.get(prompt_tokens, 0.0)
        if mode == "edge":
            return sum(self.edge_decode_ms[prompt_tokens]) + self.edge_non_layer_decode_ms.get(prompt_tokens, 0.0)
        e_dec = sum(self.edge_decode_ms[prompt_tokens][:cut]) + self.edge_non_layer_decode_ms.get(prompt_tokens, 0.0)
        c_dec = sum(self.cloud_decode_ms[prompt_tokens][cut:]) + self.cloud_non_layer_decode_ms.get(prompt_tokens, 0.0)
        return e_dec + c_dec + self.codec_decode_ms.get(decode_codec, 0.0) + self.staging_decode_ms


class LayerProfiler:
    """Measure per-layer CPU and GPU execution times via forward hooks with warm-up separation."""

    def __init__(self, runner: QwenSplitRunner, *, warmup: int = 1, repeats: int = 3):
        if warmup < 0 or repeats < 1:
            raise ValueError("warmup must be >= 0 and repeats must be >= 1")
        self.runner = runner
        self.warmup = int(warmup)
        self.repeats = int(repeats)

    def _measure_device_layers(self, device_mode: str, prompt_lengths: list[int]) -> dict[str, Any]:
        import torch

        self.runner.set_placement(device_mode, cut=0)
        layers = list(self.runner.original_layers)
        L = len(layers)
        prefill_by_len: dict[int, list[float]] = {}
        decode_by_len: dict[int, list[float]] = {}
        non_layer_prefill: dict[int, float] = {}
        non_layer_decode: dict[int, float] = {}
        raw_records: list[dict[str, Any]] = []

        dev = "cuda:0" if device_mode == "cloud" else "cpu"

        for p_len in prompt_lengths:
            prompt = make_prompt(self.runner.tokenizer, p_len)
            input_ids = self.runner.tokenizer(prompt, return_tensors="pt", add_special_tokens=True)["input_ids"].to(dev)
            actual_p = int(input_ids.shape[-1])
            pre_samples = [[] for _ in range(L)]
            dec_samples = [[] for _ in range(L)]
            pre_total_samples: list[float] = []
            dec_total_samples: list[float] = []

            for trial in range(self.warmup + self.repeats):
                layer_starts: dict[int, float] = {}
                layer_durations: dict[int, float] = {}
                handles = []

                def make_pre(idx):
                    def hook(_mod, _inp):
                        sync_cuda()
                        layer_starts[idx] = time.perf_counter()
                    return hook

                def make_post(idx):
                    def hook(_mod, _inp, _out):
                        sync_cuda()
                        layer_durations[idx] = (time.perf_counter() - layer_starts[idx]) * 1000.0
                    return hook

                for idx, lyr in enumerate(layers):
                    handles.append(lyr.register_forward_pre_hook(make_pre(idx)))
                    handles.append(lyr.register_forward_hook(make_post(idx)))

                try:
                    with torch.inference_mode():
                        # Prefill pass
                        sync_cuda()
                        t0 = time.perf_counter()
                        out = self.runner.model(input_ids=input_ids, use_cache=True, return_dict=True, logits_to_keep=1)
                        sync_cuda()
                        pre_total = (time.perf_counter() - t0) * 1000.0
                        if trial >= self.warmup:
                            pre_total_samples.append(pre_total)
                            for idx in range(L):
                                pre_samples[idx].append(layer_durations.get(idx, 0.0))

                        # Single decode pass at context length `actual_p`
                        next_id = int(out.logits[:, -1, :].argmax(-1).item())
                        step_ids = torch.tensor([[next_id]], dtype=torch.long, device=dev)
                        layer_durations.clear()
                        sync_cuda()
                        t0 = time.perf_counter()
                        _ = self.runner.model(
                            input_ids=step_ids,
                            past_key_values=out.past_key_values,
                            use_cache=True,
                            return_dict=True,
                            logits_to_keep=1,
                        )
                        sync_cuda()
                        dec_total = (time.perf_counter() - t0) * 1000.0
                        if trial >= self.warmup:
                            dec_total_samples.append(dec_total)
                            for idx in range(L):
                                dec_samples[idx].append(layer_durations.get(idx, 0.0))
                finally:
                    for h in handles:
                        h.remove()

            med_pre = [float(statistics.median(s)) for s in pre_samples]
            med_dec = [float(statistics.median(s)) for s in dec_samples]
            prefill_by_len[actual_p] = med_pre
            decode_by_len[actual_p] = med_dec
            non_layer_prefill[actual_p] = max(0.0, float(statistics.median(pre_total_samples)) - sum(med_pre))
            non_layer_decode[actual_p] = max(0.0, float(statistics.median(dec_total_samples)) - sum(med_dec))

            for idx in range(L):
                w_bytes = sum(p.numel() * p.element_size() for p in layers[idx].parameters())
                raw_records.append(
                    asdict(
                        LayerTimingRecord(
                            device=device_mode,
                            layer_index=idx,
                            phase="prefill",
                            context_tokens=actual_p,
                            batch_size=1,
                            samples_ms=tuple(pre_samples[idx]),
                            median_ms=med_pre[idx],
                            mean_ms=float(statistics.mean(pre_samples[idx])),
                            weight_bytes=int(w_bytes),
                        )
                    )
                )
                raw_records.append(
                    asdict(
                        LayerTimingRecord(
                            device=device_mode,
                            layer_index=idx,
                            phase="decode",
                            context_tokens=actual_p,
                            batch_size=1,
                            samples_ms=tuple(dec_samples[idx]),
                            median_ms=med_dec[idx],
                            mean_ms=float(statistics.mean(dec_samples[idx])),
                            weight_bytes=int(w_bytes),
                        )
                    )
                )

        return {
            "prefill": prefill_by_len,
            "decode": decode_by_len,
            "non_layer_prefill": non_layer_prefill,
            "non_layer_decode": non_layer_decode,
            "raw_records": raw_records,
        }

    def profile_layers(
        self,
        prompt_lengths: list[int],
        codecs: tuple[str, ...] = ("fp16", "int8", "int4"),
        *,
        cloud_mode: str = "cloud",
        edge_mode: str = "edge",
    ) -> tuple[LayerProfileTable, list[dict[str, Any]]]:
        import torch

        edge_res = self._measure_device_layers(edge_mode, prompt_lengths)
        cloud_res = self._measure_device_layers(cloud_mode, prompt_lengths)

        # Measure codec + staging overhead on representative boundary activation shapes
        H = self.runner.hidden_size
        target_dev = "cuda:0" if (cloud_mode == "cloud" and torch.cuda.is_available()) else "cpu"
        codec_pre_ms: dict[tuple[int, str], float] = {}
        codec_dec_ms: dict[str, float] = {}
        stage_pre_ms: dict[int, float] = {}
        stage_dec_samples: list[float] = []

        for p_len in edge_res["prefill"].keys():
            dummy_pre = torch.randn((1, p_len, H), dtype=torch.float32)
            for cname in codecs:
                c = ActivationCodec(cname, self.runner.group_size)
                enc_dec_trials = []
                stage_trials = []
                for _ in range(self.repeats):
                    enc = c.encode(dummy_pre)
                    dec = ActivationCodec.decode(enc, device=target_dev, dtype=torch.float32)
                    enc_dec_trials.append(enc.encode_ms + dec.decode_ms)
                    stage_trials.append(enc.staging_ms + dec.staging_ms)
                codec_pre_ms[(p_len, cname)] = float(statistics.median(enc_dec_trials))
                if cname == "fp16":
                    stage_pre_ms[p_len] = float(statistics.median(stage_trials))

        dummy_dec = torch.randn((1, 1, H), dtype=torch.float32)
        for cname in codecs:
            c = ActivationCodec(cname, self.runner.group_size)
            enc_dec_trials = []
            for _ in range(self.repeats):
                enc = c.encode(dummy_dec)
                dec = ActivationCodec.decode(enc, device=target_dev, dtype=torch.float32)
                enc_dec_trials.append(enc.encode_ms + dec.decode_ms)
                if cname == "fp16":
                    stage_dec_samples.append(enc.staging_ms + dec.staging_ms)
            codec_dec_ms[cname] = float(statistics.median(enc_dec_trials))

        layer_w_mb = [
            sum(p.numel() * p.element_size() for p in lyr.parameters()) / 1048576.0
            for lyr in self.runner.original_layers
        ]
        total_w_mb = sum(p.numel() * p.element_size() for p in self.runner.model.parameters()) / 1048576.0
        non_layer_w_mb = max(0.0, total_w_mb - sum(layer_w_mb))

        table = LayerProfileTable(
            model_id=getattr(self.runner.model.config, "_name_or_path", "unknown"),
            model_revision=self.runner.revision,
            num_layers=self.runner.num_layers,
            hidden_size=self.runner.hidden_size,
            num_kv_heads=self.runner.num_key_value_heads,
            head_dim=self.runner.head_dim,
            model_dtype=self.runner.model_dtype,
            edge_prefill_ms=edge_res["prefill"],
            cloud_prefill_ms=cloud_res["prefill"],
            edge_decode_ms=edge_res["decode"],
            cloud_decode_ms=cloud_res["decode"],
            edge_non_layer_prefill_ms=edge_res["non_layer_prefill"],
            cloud_non_layer_prefill_ms=cloud_res["non_layer_prefill"],
            edge_non_layer_decode_ms=edge_res["non_layer_decode"],
            cloud_non_layer_decode_ms=cloud_res["non_layer_decode"],
            codec_prefill_ms=codec_pre_ms,
            codec_decode_ms=codec_dec_ms,
            staging_prefill_ms=stage_pre_ms,
            staging_decode_ms=float(statistics.median(stage_dec_samples)) if stage_dec_samples else 0.0,
            layer_weight_mb=layer_w_mb,
            non_layer_weight_mb=non_layer_w_mb,
        )
        return table, edge_res["raw_records"] + cloud_res["raw_records"]


def evaluate_calibration_error(
    predictions: list[dict[str, Any]],
    measured: list[dict[str, Any]],
    *,
    metric_pred_key: str = "predicted_e2e_compute_ms",
    metric_meas_key: str = "e2e_measured_ms",
    fit_keys: set[tuple] | None = None,
    seed: int = 17,
    resamples: int = 2000,
) -> dict[str, Any]:
    """Compare per-layer predictions against separately measured split requests.

    Refuses sample overlap between calibration fitting keys and held-out validation keys.
    Returns MAE, RMSE, MAPE, median/p95 absolute and relative error, and 95% bootstrap CIs.
    """
    def _key(rec: dict[str, Any]) -> tuple:
        return (
            rec["mode"],
            int(rec.get("cut", rec.get("split_cut", 0))),
            int(rec["prompt_tokens"]),
            int(rec["generated_tokens"]),
            rec.get("prefill_codec", "fp16"),
            rec.get("decode_codec", "fp16"),
        )

    pred_map = {_key(r): r for r in predictions}
    meas_map = {_key(r): r for r in measured}
    common = sorted(set(pred_map.keys()) & set(meas_map.keys()))
    if not common:
        raise ValueError("No matching (mode, cut, prompt, gen, codecs) keys between predictions and measurements")
    if fit_keys is not None:
        overlap = set(common) & set(fit_keys)
        if overlap:
            raise ValueError(f"Calibration leakage: held-out evaluation keys overlap fit_keys: {sorted(overlap)[:5]}")

    abs_errs: list[float] = []
    rel_errs: list[float] = []
    signed_errs: list[float] = []
    per_cell: list[dict[str, Any]] = []
    for k in common:
        p = float(pred_map[k][metric_pred_key])
        m = float(meas_map[k][metric_meas_key])
        if m <= 0:
            raise ValueError(f"Non-positive measured latency {m} for key {k}")
        err = p - m
        aerr = abs(err)
        rerr = aerr / m
        signed_errs.append(err)
        abs_errs.append(aerr)
        rel_errs.append(rerr)
        per_cell.append({"key": list(k), "predicted_ms": p, "measured_ms": m, "abs_error_ms": aerr, "rel_error": rerr})

    abs_arr = np.asarray(abs_errs, dtype=float)
    rel_arr = np.asarray(rel_errs, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(abs_arr)
    boot_mae = np.empty(resamples, dtype=float)
    boot_mape = np.empty(resamples, dtype=float)
    for b in range(resamples):
        idx = rng.integers(0, n, size=n)
        boot_mae[b] = abs_arr[idx].mean()
        boot_mape[b] = rel_arr[idx].mean()

    return {
        "schema_version": "paces.calibration-error.v1",
        "n_heldout_cells": n,
        "mae_ms": float(abs_arr.mean()),
        "mae_ci95_ms": [float(np.quantile(boot_mae, 0.025)), float(np.quantile(boot_mae, 0.975))],
        "rmse_ms": float(math.sqrt(float(np.mean(np.square(signed_errs))))),
        "median_abs_error_ms": float(np.median(abs_arr)),
        "p95_abs_error_ms": float(np.quantile(abs_arr, 0.95)),
        "mape": float(rel_arr.mean()),
        "mape_ci95": [float(np.quantile(boot_mape, 0.025)), float(np.quantile(boot_mape, 0.975))],
        "median_rel_error": float(np.median(rel_arr)),
        "p95_rel_error": float(np.quantile(rel_arr, 0.95)),
        "cells": per_cell,
    }


def profile_model(
    model_id: str,
    rows_path: str | Path,
    cuts=(4,),
    codecs=("fp16",),
    prompt_lengths=(128,),
    generated_lengths=(8,),
    repeat: int = 1,
    warmup: int = 1,
    revision: str = "main",
    dtype: str = "float32",
    edge_mem_mb: float = 12000.0,
    cloud_mem_mb: float | None = None,
    approve_uncompressed_validation: bool = False,
) -> dict[str, Any]:
    if repeat < 1:
        raise ValueError("repeat must be >=1")
    if warmup < 0:
        raise ValueError("warmup must be >=0")
    runner = QwenSplitRunner.from_pretrained(model_id, revision=revision, dtype=dtype)
    num_layers = runner.num_layers
    import torch

    if cloud_mem_mb is None:
        cloud_mem_mb = (torch.cuda.get_device_properties(0).total_memory / 1048576.0) if torch.cuda.is_available() else 0.0
    rows: list[dict[str, Any]] = []
    raw: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    try:
        for prompt_len in prompt_lengths:
            prompt = make_prompt(runner.tokenizer, prompt_len)
            for output_len in generated_lengths:
                cases = [("cloud", 0, "fp16", "fp16"), ("edge", 0, "fp16", "fp16")]
                for cut in cuts:
                    if not 1 <= cut < num_layers:
                        raise ValueError(f"invalid cut {cut} for L={num_layers}")
                    for cp in codecs:
                        for cd in codecs:
                            cases.append(("split", cut, cp, cd))
                for mode, cut, cp, cd in cases:
                    trials = []
                    setup_samples: list[float] = []
                    # Explicit warm-up excluded from measured repeats.
                    for _ in range(warmup):
                        try:
                            runner.generate(
                                prompt,
                                mode=mode,
                                cut=cut,
                                prefill_codec=cp,
                                decode_codec=cd,
                                link=LinkCondition(100, 0),
                                max_new_tokens=output_len,
                                force_length=True,
                            )
                        except (RuntimeError, MemoryError) as e:
                            failures.append(
                                {
                                    "stage": "warmup",
                                    "mode": mode,
                                    "cut": cut,
                                    "prefill_codec": cp,
                                    "decode_codec": cd,
                                    "prompt_tokens": prompt_len,
                                    "generated_tokens": output_len,
                                    "error": str(e),
                                }
                            )
                            if "out of memory" in str(e).lower() and torch.cuda.is_available():
                                torch.cuda.empty_cache()
                            break

                    for rep in range(repeat):
                        try:
                            result, setup = runner.generate(
                                prompt,
                                mode=mode,
                                cut=cut,
                                prefill_codec=cp,
                                decode_codec=cd,
                                link=LinkCondition(100, 0),
                                max_new_tokens=output_len,
                                force_length=True,
                            )
                            trials.append(result)
                            setup_samples.append(setup)
                            raw.append({**result.to_dict(), "setup_ms": setup, "repeat": rep})
                        except (RuntimeError, MemoryError) as e:
                            rec = {
                                "stage": "measure",
                                "mode": mode,
                                "cut": cut,
                                "prefill_codec": cp,
                                "decode_codec": cd,
                                "prompt_tokens": prompt_len,
                                "generated_tokens": output_len,
                                "error": str(e),
                                "repeat": rep,
                            }
                            raw.append(rec)
                            failures.append(rec)
                            if "out of memory" in str(e).lower() and torch.cuda.is_available():
                                torch.cuda.empty_cache()
                            break
                    if not trials:
                        continue
                    pre_bytes = [sum(tx["activation_bytes"] for tx in x.transactions if tx["phase"] == "prefill") for x in trials]
                    decode_bytes = [sum(tx["activation_bytes"] for tx in x.transactions if tx["phase"] == "decode") for x in trials]
                    cpu_rss = max(x.cpu_memory_rss_bytes or 0 for x in trials) / 1048576.0
                    peak_gpu = max(x.gpu_peak_bytes for x in trials) / 1048576.0
                    reserved_gpu = max(x.gpu_reserved_bytes for x in trials) / 1048576.0
                    ttft_samples = [float(x.ttft_measured_ms) for x in trials]
                    if output_len > 1:
                        dec_samples = [
                            float(sum(x.decode_intervals_measured_ms) / len(x.decode_intervals_measured_ms))
                            for x in trials
                            if x.decode_intervals_measured_ms
                        ]
                        tpot_med: float | None = float(statistics.median(dec_samples)) if dec_samples else None
                    else:
                        dec_samples = []
                        tpot_med = None

                    enc_ms = [sum(tx["codec_encode_ms"] for tx in x.transactions) for x in trials]
                    dec_ms = [sum(tx["codec_decode_ms"] for tx in x.transactions) for x in trials]
                    stg_ms = [sum(tx.get("staging_ms", 0.0) for tx in x.transactions) for x in trials]

                    rows.append(
                        dict(
                            mode=mode,
                            cut=cut,
                            prefill_codec=cp,
                            decode_codec=cd,
                            prompt_tokens=trials[0].prompt_tokens,
                            generated_tokens=output_len,
                            ttft_compute_ms=float(statistics.median(ttft_samples)),
                            decode_compute_ms_per_token=tpot_med,
                            prefill_payload_bytes=int(statistics.median(pre_bytes)),
                            decode_payload_bytes_per_token=int(
                                round(statistics.median((b / (output_len - 1)) if output_len > 1 else 0 for b in decode_bytes))
                            ),
                            edge_used_mb=cpu_rss if mode != "cloud" else 0.0,
                            cloud_used_mb=peak_gpu if mode != "edge" else 0.0,
                            gpu_reserved_mb=reserved_gpu if mode != "edge" else 0.0,
                            codec_encode_ms=float(statistics.median(enc_ms)),
                            codec_decode_ms=float(statistics.median(dec_ms)),
                            staging_ms=float(statistics.median(stg_ms)),
                            reconfiguration_ms=float(statistics.median(setup_samples)) if setup_samples else 0.0,
                            raw_ttft_samples_ms=ttft_samples,
                            raw_decode_samples_ms=dec_samples,
                            valid_quality=bool(
                                mode in ("cloud", "edge") or (cp == "fp16" and cd == "fp16" and approve_uncompressed_validation)
                            ),
                            measured=True,
                        )
                    )
        out = {
            "schema_version": "paces.profile.v1",
            "provenance": "MEASURED_KAGGLE_CPU_GPU_WITHOUT_EMULATED_LINK",
            "model_id": model_id,
            "model_revision": runner.revision,
            "tokenizer_revision": runner.tokenizer_revision,
            "model_config_hash": model_config_hash(runner.model.config),
            "model_dtype": runner.model_dtype,
            "hidden_size": runner.hidden_size,
            "model_layers": num_layers,
            "edge_mem_mb": edge_mem_mb,
            "cloud_mem_mb": cloud_mem_mb,
            "warmup_repeats": warmup,
            "measured_repeats": repeat,
            "source_sha256": compute_source_tree_hash()["source_sha256"],
            "rows": rows,
            "failures": failures,
            "hardware": hardware(),
            "quality_gate_note": (
                "INT8/INT4 require separate frozen validation gate; FP16 split explicitly approved "
                "only if --approve-uncompressed-validation"
            ),
        }
        write_json(rows_path, out)
        write_json(str(Path(rows_path).with_suffix("")) + "_raw.json", raw)
        return out
    finally:
        runner.close()
