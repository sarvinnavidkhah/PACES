"""Kaggle GPU integration & pretrained Qwen2.5 correctness gates.

- Local/Kaggle GPU tiny-Qwen gate: run with `PACES_GPU_TEST=1 pytest -q tests/test_hf_split_integration.py`
- Pretrained Qwen2.5 integration gates: require a compatible GPU runtime with
  `PACES_GPU_TEST=1 PACES_KAGGLE_PRETRAINED=1 pytest -q tests/test_hf_split_integration.py`

DO NOT mark these tests as passed unless executed on CUDA / Kaggle with real pretrained weights.
"""
import os
import pytest


@pytest.mark.gpu
@pytest.mark.skipif(os.getenv("PACES_GPU_TEST") != "1", reason="GPU integration opt-in (set PACES_GPU_TEST=1)")
def test_tiny_qwen_same_gpu_fp16_equivalence():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from paces.qwen_split import QwenSplitRunner, compare_split_equivalence

    class TinyTokenizer:
        eos_token_id = 127

        def __call__(self, text, return_tensors=None, add_special_tokens=True):
            vals = [int(ord(ch) % 100) + 1 for ch in text][:20]
            if return_tensors:
                return {"input_ids": torch.tensor([vals], dtype=torch.long)}
            return {"input_ids": vals}

        def decode(self, ids, skip_special_tokens=True):
            return " ".join(map(str, ids))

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
    torch.manual_seed(123)
    model = Qwen2ForCausalLM(cfg).half().eval()
    runner = QwenSplitRunner(model, TinyTokenizer())
    try:
        eq = compare_split_equivalence(runner, "Hello Paces", cut=2, max_new_tokens=3, reference_mode="cloud", split_mode="gpu_split")
        assert eq["passed"] is True
        assert eq["tokens_exact_match"] is True
        assert eq["kv_cache_length_ok"] is True
        assert eq["transaction_phases_ok"] is True
        assert eq["total_boundary_wire_bytes"] > 0

        # Also validate heterogeneous CPU-prefix / CUDA-suffix split mechanics + device placement
        het, _ = runner.generate("Hello Paces", mode="split", cut=2, prefill_codec="fp16", decode_codec="fp16", max_new_tokens=3)
        assert len(het.generated_token_ids) == 3
        assert [t["phase"] for t in het.transactions] == ["prefill", "decode", "decode"]
        kv_layers = het.kv_cache_summary.get("layers", [])
        assert len(kv_layers) == 4
        assert all(l["key_device"] == "cpu" for l in kv_layers[:2])
        assert all(l["key_device"].startswith("cuda") for l in kv_layers[2:])
    finally:
        runner.close()


@pytest.mark.kaggle_pretrained
@pytest.mark.skipif(
    os.getenv("PACES_KAGGLE_PRETRAINED") != "1",
    reason="PENDING_GPU_VALIDATION: requires a compatible CUDA runtime, transformers==4.51.3, and pretrained Qwen2.5 weights",
)
def test_kaggle_pretrained_qwen05b_gates_4a_4b_4c():
    """Mandatory Kaggle pretrained Gates 4A (cloud), 4B (same-GPU FP16 split), and 4C (CPU/GPU split)."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    assert torch.cuda.is_available(), "Kaggle CUDA GPU required"
    assert transformers.__version__ == "4.51.3", f"Expected pinned transformers==4.51.3, got {transformers.__version__}"

    from paces.network import LinkCondition
    from paces.qwen_split import QwenSplitRunner, compare_split_equivalence

    model_id = os.getenv("PACES_SMOKE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
    revision = os.getenv("PACES_MODEL_REVISION", "main")

    # Gates 4A & 4B: FP16 cloud vs FP16 same-GPU split token identity
    runner_fp16 = QwenSplitRunner.from_pretrained(model_id, revision=revision, dtype="float16")
    try:
        eq = compare_split_equivalence(
            runner_fp16,
            "The capital of France is",
            cut=4,
            max_new_tokens=4,
            reference_mode="cloud",
            split_mode="gpu_split",
        )
        assert eq["passed"] is True, f"Gate 4B failed: {eq}"
    finally:
        runner_fp16.close()

    # Gate 4C: Heterogeneous CPU-prefix / GPU-suffix split
    runner_fp32 = QwenSplitRunner.from_pretrained(model_id, revision=revision, dtype="float32")
    try:
        res, _ = runner_fp32.generate(
            "The capital of France is",
            mode="split",
            cut=4,
            prefill_codec="fp16",
            decode_codec="fp16",
            link=LinkCondition(50.0, 40.0),
            max_new_tokens=4,
        )
        assert len(res.generated_token_ids) == 4
        assert [t["phase"] for t in res.transactions] == ["prefill", "decode", "decode", "decode"]
        assert res.total_boundary_wire_bytes > 0
        assert res.emulated_network_ms > 0.0
    finally:
        runner_fp32.close()
