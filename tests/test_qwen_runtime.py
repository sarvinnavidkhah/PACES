"""Local CPU tests for QwenSplitRunner, KV-cache continuity, LayerProfiler, and calibration error.

Uses a tiny random Qwen2ForCausalLM (no pretrained weights download) so full forward,
KV-cache, boundary codec, per-layer profiling, and held-out calibration error paths
are verified locally on CPU. Pretrained GPU checks remain separately gated in
`tests/test_hf_split_integration.py`.
"""
import pytest
import torch

from paces.profiling import LayerProfiler, evaluate_calibration_error
from paces.qwen_split import (
    QwenSplitRunner,
    compare_split_equivalence,
    estimate_kv_cache_bytes,
)


class _TinyTokenizer:
    eos_token_id = 127

    def __call__(self, text, return_tensors=None, add_special_tokens=True):
        vals = [int(ord(ch) % 100) + 1 for ch in text][:24]
        if not vals:
            vals = [1, 2]
        if return_tensors:
            return {"input_ids": torch.tensor([vals], dtype=torch.long)}
        return {"input_ids": vals}

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr((int(i) % 26) + 65) for i in ids)


def _make_tiny_runner(dtype=torch.float32):
    pytest.importorskip("transformers")
    from transformers import Qwen2Config, Qwen2ForCausalLM

    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        attention_dropout=0.0,
        pad_token_id=0,
    )
    torch.manual_seed(42)
    model = Qwen2ForCausalLM(cfg).to(dtype=dtype).eval()
    return QwenSplitRunner(model, _TinyTokenizer(), revision="tiny_unit_rev", tokenizer_revision="tiny_tok_rev")


def test_tiny_qwen_cpu_split_equivalence_and_kv_continuity():
    runner = _make_tiny_runner(dtype=torch.float16)
    try:
        eq = compare_split_equivalence(
            runner,
            "Hello PACES world",
            cut=2,
            max_new_tokens=4,
            reference_mode="edge",
            split_mode="cpu_split",
            prefill_codec="fp16",
            decode_codec="fp16",
        )
        assert eq["passed"] is True
        assert eq["tokens_exact_match"] is True
        assert eq["max_logit_abs_error"] < 1e-4
        assert eq["kv_cache_length_ok"] is True
        assert eq["transaction_phases_ok"] is True
        assert eq["transaction_count"] == 4
        assert eq["total_boundary_wire_bytes"] > 0

        # G=1 -> TPOT must be None (N/A), never 0.0; 1 prefill + 0 decode transactions
        res_g1, _ = runner.generate("Hello PACES", mode="cpu_split", cut=2, max_new_tokens=1)
        assert res_g1.tpot_measured_ms is None
        assert len(res_g1.transactions) == 1
        assert res_g1.transactions[0]["phase"] == "prefill"

        # Continuation NLL equivalence on same-device FP16 split
        nll_ref = runner.score_continuation("Hello PACES", "world", mode="edge")
        nll_spl = runner.score_continuation("Hello PACES", "world", mode="cpu_split", cut=2)
        assert nll_ref["nll"] == pytest.approx(nll_spl["nll"], abs=1e-3)
    finally:
        runner.close()


def test_analytical_kv_cache_memory_bound():
    # Eq. (12): 2 * L_i * B * T_max * n_kv * d_h * b_kv + meta
    b = estimate_kv_cache_bytes(
        num_layers_worker=14,
        seq_len=256,
        num_kv_heads=2,
        head_dim=128,
        dtype_bytes=2,
        batch_eff=1,
        meta_bytes=1024,
    )
    assert b == 2 * 14 * 1 * 256 * 2 * 128 * 2 + 1024


def test_layer_profiler_and_heldout_calibration_error():
    runner = _make_tiny_runner(dtype=torch.float32)
    try:
        profiler = LayerProfiler(runner, warmup=0, repeats=1)
        table, raw_records = profiler.profile_layers(
            prompt_lengths=[8],
            codecs=("fp16", "int8"),
            cloud_mode="edge",
            edge_mode="edge",
        )
        assert len(raw_records) == 4 * 2 * 2  # 4 layers * 2 phases * 2 devices
        p_len = next(iter(table.edge_prefill_ms.keys()))
        pred = table.predict_request("split", cut=2, prompt_tokens=p_len, generated_tokens=3, prefill_codec="fp16", decode_codec="fp16")
        assert pred["predicted_ttft_compute_ms"] >= 0.0
        assert pred["predicted_tpot_compute_ms"] is not None
        assert pred["predicted_edge_mem_bound_mb"] > 0.0

        # Unprofiled prompt bucket MUST raise KeyError (no silent extrapolation)
        with pytest.raises(KeyError):
            table.predict_request("split", cut=2, prompt_tokens=9999, generated_tokens=3)

        # Calibration error report + leakage refusal
        preds = [
            {"mode": "split", "cut": 1, "prompt_tokens": 8, "generated_tokens": 3, "predicted_e2e_compute_ms": 11.0},
            {"mode": "split", "cut": 2, "prompt_tokens": 8, "generated_tokens": 3, "predicted_e2e_compute_ms": 19.0},
        ]
        meas = [
            {"mode": "split", "cut": 1, "prompt_tokens": 8, "generated_tokens": 3, "e2e_measured_ms": 10.0},
            {"mode": "split", "cut": 2, "prompt_tokens": 8, "generated_tokens": 3, "e2e_measured_ms": 20.0},
        ]
        cal = evaluate_calibration_error(preds, meas, fit_keys={("split", 3, 8, 3, "fp16", "fp16")}, resamples=200)
        assert cal["n_heldout_cells"] == 2
        assert cal["mae_ms"] == pytest.approx(1.0)
        assert cal["mape"] == pytest.approx(0.075)

        # Overlapping fit_keys MUST raise ValueError (leakage guard)
        with pytest.raises(ValueError, match="leakage"):
            evaluate_calibration_error(preds, meas, fit_keys={("split", 1, 8, 3, "fp16", "fp16")}, resamples=100)
    finally:
        runner.close()
