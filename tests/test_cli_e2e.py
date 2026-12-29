"""End-to-end CLI and helper-script tests on offline synthetic fixtures."""
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TOY = ROOT / "configs" / "toy_PROFILE_NOT_RESULTS.json"


def _run_py(*args, check=True):
    return subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True, check=check)


def test_cli_doctor_codec_trace_evaluate_and_suite(tmp_path):
    env_out = tmp_path / "env.json"
    _run_py("-m", "paces.cli", "doctor", "--out", str(env_out))
    env_data = json.loads(env_out.read_text(encoding="utf-8"))
    assert "python" in env_data and "platform" in env_data

    codec_res = _run_py("-m", "paces.cli", "codec-smoke", "--codec", "int4")
    codec_data = json.loads(codec_res.stdout)
    assert codec_data["checksum_verified"] is True
    assert codec_data["payload_bytes"] > 0

    trace_out = tmp_path / "toy_trace.json"
    _run_py("-m", "paces.cli", "make-trace", "--n", "8", "--seed", "17", "--out", str(trace_out))
    assert trace_out.is_file()

    # Evaluate MUST fail without --allow-toy on synthetic profile
    bad = _run_py(
        "-m", "paces.cli", "evaluate",
        "--profile", str(TOY),
        "--trace", str(trace_out),
        "--method", "joint_greedy",
        "--out", str(tmp_path / "fail_eval"),
        check=False,
    )
    assert bad.returncode != 0

    # Evaluate succeeds with --allow-toy and flags SYNTHETIC_TOY_NOT_FOR_PAPER
    eval_dir = tmp_path / "toy_eval"
    _run_py(
        "-m", "paces.cli", "evaluate",
        "--profile", str(TOY),
        "--trace", str(trace_out),
        "--method", "joint_greedy",
        "--allow-toy",
        "--out", str(eval_dir),
    )
    summ = json.loads((eval_dir / "joint_greedy_summary.json").read_text(encoding="utf-8"))
    assert summ["requests_total"] == 8
    assert summ["profile_provenance"] == ["SYNTHETIC_TOY_NOT_FOR_PAPER"]

    # End-to-end suite + refusal of toy manuscript export
    suite_dir = tmp_path / "toy_suite"
    _run_py(
        "-m", "paces.cli", "run-suite",
        "--profile", str(TOY),
        "--trace", str(trace_out),
        "--stages", "e4,e7",
        "--resamples", "100",
        "--allow-toy",
        "--out", str(suite_dir),
    )
    assert (suite_dir / "run_manifest.json").is_file()

    # Publication export MUST refuse toy suite
    bad_exp = _run_py(
        "-m", "paces.cli", "export-manuscript",
        "--run-dir", str(suite_dir),
        "--out-dir", str(tmp_path / "refused_export"),
        check=False,
    )
    assert bad_exp.returncode != 0


def test_make_profile_aligned_traces_script(tmp_path):
    traces_dir = tmp_path / "traces"
    _run_py(
        "scripts/make_profile_aligned_traces.py",
        "--profile", str(TOY),
        "--out-dir", str(traces_dir),
        "--requests-per-bucket", "5",
        "--allow-toy",
    )
    for name in ("train_trace.json", "validation_trace.json", "test_trace.json", "TRACE_MANIFEST.json"):
        assert (traces_dir / name).is_file()


def test_profile_grid_reproduction_script(tmp_path):
    out_dir = tmp_path / "profile_grid"
    _run_py(
        "scripts/reproduce_profile_grid.py",
        "--config", str(ROOT / "configs" / "paper_profile_grid.json"),
        "--out-dir", str(out_dir),
    )
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["scenario_count"] == 36
    assert summary["outcomes_per_method"]["static_int8"]["slo_attainment_percent"] == 100.0
    assert (out_dir / "scenario_results.csv").is_file()
    assert (out_dir / "run_metadata.json").is_file()
