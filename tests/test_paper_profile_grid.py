from __future__ import annotations

import math
from pathlib import Path

from paces.paper_grid import evaluate_grid, load_grid_config, summarize_outcomes


ROOT = Path(__file__).resolve().parents[1]


def _config():
    return load_grid_config(ROOT / "configs" / "paper_profile_grid.json")


def test_profile_grid_reproduces_manuscript_summary():
    config = _config()
    outcomes = evaluate_grid(config)
    summary = summarize_outcomes(outcomes, config)

    assert summary["scenario_count"] == 36
    assert len(outcomes) == 180

    expected = {
        "cloud_only": (3042.0, 25.0, 3817.0, 0.0, 66.6666666667),
        "edge_only": (180.0, 170.0, 5450.0, 0.0, 0.0),
        "static_fp16": (1464.2864, 135.1264, 5213.2048, 492.628, 100.0),
        "static_int8": (1172.4064, 135.7264, 5125.7312, 261.828, 100.0),
        "restricted_greedy": (3042.0, 73.6816, 3817.0, 72.73, 88.8888888889),
    }
    for method, values in expected.items():
        row = summary["outcomes_per_method"][method]
        actual = (
            row["ttft_p95_nearest_rank_ms"],
            row["tpot_p95_nearest_rank_ms"],
            row["e2e_p95_nearest_rank_ms"],
            row["boundary_kb_mean_decimal"],
            row["slo_attainment_percent"],
        )
        for got, want in zip(actual, values):
            assert math.isclose(got, want, rel_tol=0.0, abs_tol=1e-6)

    assert summary["outcomes_per_method"]["cloud_only"]["ttft_violation_count"] == 12
    assert summary["outcomes_per_method"]["edge_only"]["tpot_violation_count"] == 36
    assert summary["outcomes_per_method"]["static_int8"]["any_slo_violation_count"] == 0


def test_restricted_greedy_action_counts_match_paper():
    summary = summarize_outcomes(evaluate_grid(_config()), _config())
    counts = summary["restricted_greedy_actions_by_cloud_admission_ms"]

    assert counts["0"]["cloud_only"] == 12
    assert counts["1000"]["cloud_only"] == 10
    assert counts["1000"]["static_int8"] == 2
    assert counts["3000"]["cloud_only"] == 4
    assert counts["3000"]["static_int8"] == 8
    assert counts["3000"]["slo_attainment_percent"] == 100.0 * 8 / 12


def test_int8_latency_and_payload_reductions_match_paper():
    summary = summarize_outcomes(evaluate_grid(_config()), _config())
    comparison = summary["static_int8_vs_fp16"]
    assert math.isclose(comparison["mean_e2e_latency_reduction_ms"], 33.248, abs_tol=1e-9)
    assert math.isclose(comparison["maximum_e2e_latency_reduction_ms"], 273.28, abs_tol=1e-9)
    assert math.isclose(comparison["boundary_byte_reduction_percent"], 46.85, abs_tol=0.01)
