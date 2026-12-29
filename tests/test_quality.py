import json
import pytest

from paces.quality import (
    SplitManifest,
    apply_quality_gate_to_profile,
    assert_disjoint,
    format_arc_prompt,
    format_boolq_prompt,
    gate,
    parse_choice,
    parse_yes_no,
    wilson_ci,
)


def _mock_quality_run(part="validation", mode="cloud", cut=0, cp="fp16", cd="fp16", ppl=5.0, bq=0.80, arc=0.70, rev="rev1", msha="msha1"):
    return {
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "model_revision": rev,
        "manifest_sha256": msha,
        "part": part,
        "start_index": 32,
        "limit": 16,
        "mode": mode,
        "cut": cut,
        "prefill_codec": cp,
        "decode_codec": cd,
        "wikitext_continuation_nll": {"samples": 16, "exp_avg_nll": ppl},
        "boolq": {"correct": int(bq * 16), "total": 16, "accuracy": bq, "unparsed": 0, "example_ids": list(range(32, 48))},
        "arc_challenge": {"correct": int(arc * 16), "total": 16, "accuracy": arc, "unparsed": 0, "example_ids": list(range(32, 48))},
    }


def _mock_measured_profile():
    return {
        "schema_version": "paces.profile.v1",
        "provenance": "MEASURED_KAGGLE_CPU_GPU_WITHOUT_EMULATED_LINK",
        "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "model_revision": "rev1",
        "hidden_size": 896,
        "model_layers": 24,
        "edge_mem_mb": 12000.0,
        "cloud_mem_mb": 15000.0,
        "rows": [
            {
                "mode": "split",
                "cut": 4,
                "prefill_codec": "int8",
                "decode_codec": "int8",
                "prompt_tokens": 128,
                "generated_tokens": 32,
                "ttft_compute_ms": 50.0,
                "decode_compute_ms_per_token": 20.0,
                "prefill_payload_bytes": 100000,
                "decode_payload_bytes_per_token": 1000,
                "edge_used_mb": 1200.0,
                "cloud_used_mb": 2000.0,
                "valid_quality": False,
                "measured": True,
            }
        ],
    }


def test_split_manifest_disjoint_and_tamper_detection(tmp_path):
    m = SplitManifest.build_disjoint(cal_size=10, val_size=20, test_size=30, seed=17)
    p = m.save(tmp_path / "split_manifest.json")
    loaded = SplitManifest.load(p)
    assert loaded.sha256() == m.sha256()
    assert len(loaded.boolq.ids_for("calibration")) == 10
    assert len(loaded.boolq.ids_for("validation")) == 20
    assert len(loaded.boolq.ids_for("test")) == 30

    # Tampering invalidates SHA-256
    d = json.loads(p.read_text(encoding="utf-8"))
    d["boolq"]["validation"][0] = 999
    p.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        SplitManifest.load(p)


def test_parsers_prompts_and_wilson_ci():
    assert parse_yes_no("Yes, it is.") == "yes"
    assert parse_yes_no("No.") == "no"
    assert parse_yes_no("maybe unclear") is None
    assert parse_choice("The answer is C.") == "C"
    assert parse_choice("none of the above") is None
    assert "Answer yes or no" in format_boolq_prompt("Water is wet.", "Is water wet?")
    assert "A. One" in format_arc_prompt("Pick one", ["A", "B"], ["One", "Two"])
    lo, hi = wilson_ci(80, 100)
    assert 0.70 < lo < 0.80 < hi < 0.88


def test_quality_gate_accepts_validation_and_blocks_test_leakage():
    ref = _mock_quality_run(part="validation", mode="cloud", ppl=5.0, bq=0.80, arc=0.70)
    cand_ok = _mock_quality_run(part="validation", mode="split", cut=4, cp="int8", cd="int8", ppl=5.05, bq=0.795, arc=0.695)
    prof = _mock_measured_profile()

    updated, rec = apply_quality_gate_to_profile(ref, cand_ok, prof)
    assert rec["accepted"] is True
    assert updated["rows"][0]["valid_quality"] is True

    # Test-set leakage MUST raise ValueError
    cand_test = _mock_quality_run(part="test", mode="split", cut=4, cp="int8", cd="int8", ppl=5.01, bq=0.80, arc=0.70)
    with pytest.raises(ValueError, match="validation"):
        apply_quality_gate_to_profile(ref, cand_test, prof)

    # Calibration set MUST NOT certify quality gate either
    cand_cal = _mock_quality_run(part="calibration", mode="split", cut=4, cp="int8", cd="int8", ppl=5.01, bq=0.80, arc=0.70)
    with pytest.raises(ValueError, match="validation"):
        apply_quality_gate_to_profile(ref, cand_cal, prof)

    # Synthetic profile MUST be refused
    synth = _mock_measured_profile()
    synth["provenance"] = "SYNTHETIC_TOY_NOT_FOR_PAPER"
    with pytest.raises(ValueError, match="synthetic"):
        apply_quality_gate_to_profile(ref, cand_ok, synth)

    # Mismatched manifest hash MUST be refused
    cand_mismatch = _mock_quality_run(part="validation", mode="split", cut=4, cp="int8", cd="int8", msha="other")
    with pytest.raises(ValueError, match="manifest_sha256"):
        apply_quality_gate_to_profile(ref, cand_mismatch, prof)


def test_assert_disjoint_and_gate_math():
    assert gate(5.0, 5.05, {"boolq": 0.9}, {"boolq": 0.895})["accepted"]
    assert not gate(5.0, 5.5, {"boolq": 0.9}, {"boolq": 0.895})["accepted"]
    with pytest.raises(AssertionError):
        assert_disjoint([1, 2], [2, 3], [4])
