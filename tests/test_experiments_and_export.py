import ast
import json
from pathlib import Path
import subprocess
import sys

import nbformat
import pandas as pd
import pytest

from paces.config import load_config
from paces.experiments import ExperimentOrchestrator
from paces.manifest import ProvenanceError
from paces.manuscript_export import export_all_manuscript_artifacts, validate_run_bundle_for_publication
from paces.profiles import ProfileStore, make_trace
from paces.stats import aggregate_seed_strata, holm_bonferroni, paired_bootstrap, request_level_ci

ROOT = Path(__file__).resolve().parents[1]
TOY = ROOT / "configs" / "toy_PROFILE_NOT_RESULTS.json"
CFG = ROOT / "configs" / "kaggle.yaml"


def test_stats_bootstrap_holm_and_seed_strata():
    df_a = pd.DataFrame({"request_id": [0, 1, 2, 3, 4], "e2e_ms": [100.0, 110.0, 105.0, 120.0, 95.0]})
    df_b = pd.DataFrame({"request_id": [0, 1, 2, 3, 4], "e2e_ms": [130.0, 140.0, 135.0, 150.0, 125.0]})
    pb = paired_bootstrap(df_a, df_b, metric="e2e_ms", stat="mean", seed=17, resamples=500)
    assert pb["a_minus_b_mean"] == pytest.approx(-30.0)
    assert pb["ci95_upper"] < 0.0
    assert pb["n_paired"] == 5

    # Missing paired request MUST raise ValueError
    with pytest.raises(ValueError, match="Missing paired"):
        paired_bootstrap(df_a, df_b.iloc[:4], metric="e2e_ms", resamples=100)

    hb = holm_bonferroni({"m1": 0.005, "m2": 0.03, "m3": 0.20}, alpha=0.05)
    assert hb["m1"]["reject_null"] is True
    assert hb["m1"]["adjusted_p_value"] == pytest.approx(0.015)
    assert hb["m3"]["reject_null"] is False

    ci = request_level_ci(df_a["e2e_ms"], stat="p95", seed=17, resamples=300)
    assert ci["ci95_lower"] <= ci["estimate"] <= ci["ci95_upper"]

    strata = aggregate_seed_strata(
        [{"p95_e2e_ms": 100.0, "slo_attainment": 0.9}, {"p95_e2e_ms": 110.0, "slo_attainment": 0.95}],
        metrics=("p95_e2e_ms", "slo_attainment"),
    )
    assert strata["n_seeds"] == 2
    assert strata["metrics"]["p95_e2e_ms"]["mean"] == pytest.approx(105.0)


def test_experiment_orchestrator_resumability_and_export_guards(tmp_path):
    cfg = load_config(CFG)
    store = ProfileStore(TOY, allow_synthetic=True)
    trace = make_trace(n=6, seed=17)

    run_dir = tmp_path / "toy_run"
    orch = ExperimentOrchestrator(cfg, store, run_dir, run_id="toy_test_run")
    orch.run_main_comparison(trace, methods=("cloud_only", "static_split_fp16", "joint_greedy"), resamples=200)
    orch.run_sensitivity_sweep(bandwidths=(20.0, 100.0), rtts=(10.0, 40.0), requests_per_cell=3, include_prompt_upload_sensitivity=False)
    orch.run_ablation_suite(trace, methods=("joint_greedy", "ablation_fp16_only"))
    mf = orch.finalize_manifest(commands=["pytest"])

    assert (run_dir / "run_manifest.json").is_file()
    assert len(mf.completed_cells) > 0 and len(mf.failed_cells) == 0

    # Resume run must reuse completed cells without duplicating failures
    orch2 = ExperimentOrchestrator(cfg, store, run_dir, run_id="toy_test_run")
    assert len(orch2.completed_cells) == len(mf.completed_cells)

    # PUBLICATION GUARD 1: Toy provenance MUST be hard-refused by default!
    with pytest.raises(ProvenanceError, match="synthetic/toy"):
        export_all_manuscript_artifacts(run_dir, tmp_path / "should_fail")

    # PUBLICATION GUARD 2: Even with allow_toy_software_test, writing into manuscript/manuscript MUST be refused!
    with pytest.raises(ProvenanceError, match="manuscript/manuscript"):
        export_all_manuscript_artifacts(
            run_dir,
            tmp_path / "manuscript" / "manuscript" / "tables",
            allow_toy_software_test=True,
        )

    # Quarantined toy software-test export works and applies watermark
    quar = export_all_manuscript_artifacts(
        run_dir,
        tmp_path / "quarantined_TOY_export",
        fidelity_csv=ROOT / "configs" / "baseline_fidelity.csv",
        allow_toy_software_test=True,
    )
    assert len(quar["tables"]) >= 3
    assert len(quar["figures"]) >= 2
    assert "SYNTHETIC TOY" in Path(quar["tables"][0]).read_text(encoding="utf-8")

    # PUBLICATION GUARD 3: Measured provenance with pinned revision passes; tampering fails!
    meas_prof = json.loads(TOY.read_text(encoding="utf-8"))
    meas_prof["provenance"] = "MEASURED_KAGGLE_CPU_GPU_WITHOUT_EMULATED_LINK"
    meas_prof["model_id"] = "Qwen/Qwen2.5-0.5B-Instruct"
    meas_prof["model_revision"] = "abc123def456"
    meas_store = ProfileStore(meas_prof, allow_synthetic=False)

    meas_dir = tmp_path / "meas_run"
    orch_m = ExperimentOrchestrator(cfg, meas_store, meas_dir, run_id="meas_mock")
    orch_m.run_main_comparison(trace, methods=("cloud_only", "joint_greedy"), resamples=200)
    orch_m.finalize_manifest(commands=["pytest"])

    validated = validate_run_bundle_for_publication(meas_dir)
    assert validated.model_revision == "abc123def456"

    # Tamper with one output file -> SHA-256 verification MUST fail!
    target_csv = meas_dir / "e4_main" / "cloud_only_requests.csv"
    target_csv.write_text(target_csv.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ProvenanceError, match="SHA-256"):
        validate_run_bundle_for_publication(meas_dir)


def test_notebook_schema_ast_and_portability():
    nb_path = ROOT / "notebooks" / "00_reproduce_profile_grid.ipynb"
    nb = nbformat.read(nb_path, as_version=4)
    nbformat.validate(nb)
    assert len(nb.cells) >= 3
    full_src = ""
    for cell in nb.cells:
        src = cell.source
        full_src += src + "\n"
        if cell.cell_type == "code":
            ast.parse(src)
    assert "reproduce_profile_grid.py" in full_src
    assert "C:\\Users" not in full_src and "F:\\University" not in full_src


def test_cli_help():
    for subcmd in ("--help", "doctor", "evaluate", "train-rl", "profile-llm", "smoke-llm", "run-suite", "export-manuscript"):
        args = [sys.executable, "-m", "paces.cli"] + (["--help"] if subcmd == "--help" else [subcmd, "--help"])
        r = subprocess.run(args, capture_output=True, text=True, check=True)
        assert r.returncode == 0
