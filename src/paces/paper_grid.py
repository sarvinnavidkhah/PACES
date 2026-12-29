"""Reproduce the deterministic profile-driven comparison reported in the PACES paper.

The scenario grid is parameterized by ``configs/paper_profile_grid.json``.
It computes the five policies reported in the manuscript from the stated
compute profiles, serialized payload sizes, admission delays, and link model.
It does not run a pretrained language model or claim physical WAN measurements.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    bandwidth_mbps: float
    rtt_ms: float
    cloud_admission_ms: float


@dataclass(frozen=True)
class Outcome:
    scenario_id: str
    bandwidth_mbps: float
    rtt_ms: float
    cloud_admission_ms: float
    method: str
    selected_mode: str
    ttft_ms: float
    tpot_ms: float
    e2e_ms: float
    boundary_bytes: int
    objective: float | None
    ttft_slo_met: bool
    tpot_slo_met: bool
    e2e_slo_met: bool
    slo_met: bool


def _nearest_rank(values: Iterable[float], percentile: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("percentile requires at least one observation")
    if not 0.0 < percentile <= 1.0:
        raise ValueError("percentile must be in (0, 1]")
    rank = max(1, math.ceil(percentile * len(ordered)))
    return ordered[rank - 1]


def load_grid_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("schema_version") != "paces.paper-profile-grid.v1":
        raise ValueError(f"Unsupported profile-grid schema in {config_path}")
    return config


def build_scenarios(config: dict[str, Any]) -> list[Scenario]:
    grid = config["network_grid"]
    scenarios: list[Scenario] = []
    for bandwidth in grid["bandwidth_mbps"]:
        for rtt in grid["rtt_ms"]:
            for admission in grid["cloud_admission_ms"]:
                scenario_id = f"bw{bandwidth:g}_rtt{rtt:g}_q{admission:g}"
                scenarios.append(
                    Scenario(
                        scenario_id=scenario_id,
                        bandwidth_mbps=float(bandwidth),
                        rtt_ms=float(rtt),
                        cloud_admission_ms=float(admission),
                    )
                )
    return scenarios


def _raw_metrics(
    config: dict[str, Any], scenario: Scenario, action: str
) -> tuple[float, float, float, int]:
    workload = config["workload"]
    generated_tokens = int(workload["generated_tokens"])
    decode_transactions = max(0, generated_tokens - 1)
    compute = config["compute_profiles_ms"]
    framing = config["framing"]

    if action == "cloud_only":
        ttft = scenario.cloud_admission_ms + float(compute[action]["prefill_ms"])
        tpot = float(compute[action]["decode_ms_per_token"])
        return ttft, tpot, ttft + decode_transactions * tpot, 0

    if action == "edge_only":
        ttft = float(compute[action]["prefill_ms"])
        tpot = float(compute[action]["decode_ms_per_token"])
        return ttft, tpot, ttft + decode_transactions * tpot, 0

    if action not in {"static_fp16", "static_int8"}:
        raise ValueError(f"Unsupported profile-grid action: {action}")

    codec = "fp16" if action == "static_fp16" else "int8"
    profile = compute[action]
    payload = config["serialized_activation_bytes"][codec]
    prefill_bytes = int(payload["prefill"])
    decode_bytes = int(payload["decode"])
    return_bytes = int(framing["return_token_bytes_per_transaction"])
    split_admission = (
        scenario.cloud_admission_ms
        * float(config["network_grid"]["split_admission_fraction"])
    )
    bandwidth = scenario.bandwidth_mbps
    rtt = scenario.rtt_ms

    # 0.008 converts bytes / Mbps to milliseconds, as specified in the paper.
    ttft = (
        split_admission
        + float(profile["prefill_ms"])
        + rtt
        + 0.008 * (prefill_bytes + return_bytes) / bandwidth
    )
    tpot = (
        float(profile["decode_ms_per_token"])
        + rtt
        + 0.008 * (decode_bytes + return_bytes) / bandwidth
    )
    boundary_bytes = (
        prefill_bytes
        + decode_transactions * decode_bytes
        + int(framing["fixed_request_bytes"])
    )
    e2e = ttft + decode_transactions * tpot
    return ttft, tpot, e2e, boundary_bytes


def _objective(config: dict[str, Any], e2e_ms: float, boundary_bytes: int) -> float:
    weights = config["restricted_greedy_objective"]
    return (
        e2e_ms / float(weights["e2e_normalizer_ms"])
        + float(weights["payload_weight"])
        * boundary_bytes
        / float(weights["payload_normalizer_bytes"])
    )


def evaluate_action(
    config: dict[str, Any], scenario: Scenario, action: str, *, method: str | None = None
) -> Outcome:
    ttft, tpot, e2e, boundary_bytes = _raw_metrics(config, scenario, action)
    slo = config["slo_ms"]
    ttft_ok = ttft <= float(slo["ttft"])
    tpot_ok = tpot <= float(slo["tpot"])
    e2e_ok = e2e <= float(slo["e2e"])
    objective = (
        _objective(config, e2e, boundary_bytes)
        if method == "restricted_greedy"
        else None
    )
    return Outcome(
        scenario_id=scenario.scenario_id,
        bandwidth_mbps=scenario.bandwidth_mbps,
        rtt_ms=scenario.rtt_ms,
        cloud_admission_ms=scenario.cloud_admission_ms,
        method=method or action,
        selected_mode=action,
        ttft_ms=ttft,
        tpot_ms=tpot,
        e2e_ms=e2e,
        boundary_bytes=boundary_bytes,
        objective=objective,
        ttft_slo_met=ttft_ok,
        tpot_slo_met=tpot_ok,
        e2e_slo_met=e2e_ok,
        slo_met=ttft_ok and tpot_ok and e2e_ok,
    )


def evaluate_grid(config: dict[str, Any]) -> list[Outcome]:
    scenarios = build_scenarios(config)
    methods = (
        ("cloud_only", "cloud_only"),
        ("edge_only", "edge_only"),
        ("static_fp16", "static_fp16"),
        ("static_int8", "static_int8"),
    )
    outcomes: list[Outcome] = []
    for scenario in scenarios:
        for method_name, action in methods:
            outcomes.append(evaluate_action(config, scenario, action, method=method_name))

        candidates = [
            evaluate_action(config, scenario, action, method="restricted_greedy")
            for action in config["restricted_greedy_objective"]["candidate_actions"]
        ]
        # Stable tie-breaking follows the candidate order in the configuration.
        selected = min(candidates, key=lambda item: float(item.objective))
        outcomes.append(selected)
    return outcomes


def summarize_outcomes(outcomes: list[Outcome], config: dict[str, Any]) -> dict[str, Any]:
    methods = ("cloud_only", "edge_only", "static_fp16", "static_int8", "restricted_greedy")
    summary: dict[str, Any] = {
        "schema_version": "paces.paper-profile-grid-summary.v1",
        "evaluation_scope": (
            "Deterministic profile-driven 36-scenario calculation; "
            "not a live pretrained-model benchmark or physical WAN measurement."
        ),
        "scenario_count": len({row.scenario_id for row in outcomes}),
        "outcomes_per_method": {},
        "restricted_greedy_actions_by_cloud_admission_ms": {},
        "static_int8_vs_fp16": {},
    }
    for method in methods:
        rows = [row for row in outcomes if row.method == method]
        if not rows:
            raise ValueError(f"No outcomes found for {method}")
        n = len(rows)
        summary["outcomes_per_method"][method] = {
            "n": n,
            "ttft_p95_nearest_rank_ms": _nearest_rank((r.ttft_ms for r in rows), 0.95),
            "tpot_p95_nearest_rank_ms": _nearest_rank((r.tpot_ms for r in rows), 0.95),
            "e2e_p95_nearest_rank_ms": _nearest_rank((r.e2e_ms for r in rows), 0.95),
            "e2e_mean_ms": sum(r.e2e_ms for r in rows) / n,
            "boundary_kb_mean_decimal": sum(r.boundary_bytes for r in rows) / n / 1000.0,
            "slo_met_count": sum(r.slo_met for r in rows),
            "slo_attainment_percent": 100.0 * sum(r.slo_met for r in rows) / n,
            "ttft_violation_count": sum(not r.ttft_slo_met for r in rows),
            "tpot_violation_count": sum(not r.tpot_slo_met for r in rows),
            "e2e_violation_count": sum(not r.e2e_slo_met for r in rows),
            "any_slo_violation_count": sum(not r.slo_met for r in rows),
        }

    greedy_rows = [r for r in outcomes if r.method == "restricted_greedy"]
    for admission in sorted({r.cloud_admission_ms for r in greedy_rows}):
        rows = [r for r in greedy_rows if r.cloud_admission_ms == admission]
        summary["restricted_greedy_actions_by_cloud_admission_ms"][str(int(admission))] = {
            action: sum(r.selected_mode == action for r in rows)
            for action in ("cloud_only", "edge_only", "static_fp16", "static_int8")
        }
        summary["restricted_greedy_actions_by_cloud_admission_ms"][str(int(admission))][
            "slo_attainment_percent"
        ] = 100.0 * sum(r.slo_met for r in rows) / len(rows)

    fp16 = [r for r in outcomes if r.method == "static_fp16"]
    int8 = [r for r in outcomes if r.method == "static_int8"]
    paired_differences = [a.e2e_ms - b.e2e_ms for a, b in zip(fp16, int8)]
    summary["static_int8_vs_fp16"] = {
        "mean_e2e_latency_reduction_ms": sum(paired_differences) / len(paired_differences),
        "maximum_e2e_latency_reduction_ms": max(paired_differences),
        "boundary_byte_reduction_percent": 100.0 * (
            1.0
            - sum(r.boundary_bytes for r in int8)
            / sum(r.boundary_bytes for r in fp16)
        ),
    }
    return summary


def write_results(
    config: dict[str, Any],
    outcomes: list[Outcome],
    out_dir: str | Path,
    *,
    config_path: str | Path,
) -> dict[str, Path]:
    destination = Path(out_dir)
    destination.mkdir(parents=True, exist_ok=True)
    csv_path = destination / "scenario_results.csv"
    summary_path = destination / "summary.json"
    metadata_path = destination / "run_metadata.json"

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(outcomes[0]).keys()))
        writer.writeheader()
        writer.writerows(asdict(row) for row in outcomes)

    config_bytes = Path(config_path).read_bytes()
    summary = summarize_outcomes(outcomes, config)
    summary["config_sha256"] = hashlib.sha256(config_bytes).hexdigest()
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    metadata = {
        "schema_version": "paces.paper-profile-grid-run.v1",
        "config_file": str(config_path).replace("\\", "/"),
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "scenario_count": summary["scenario_count"],
        "method_count": len(summary["outcomes_per_method"]),
        "outcome_count": len(outcomes),
        "provenance": "MANUSCRIPT_PARAMETERIZED_DETERMINISTIC_PROFILE_EVALUATION",
        "measurement_note": (
            "Values are calculated from the manuscript's declared profile parameters; "
            "they are not measurements from a live Qwen execution."
        ),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return {"csv": csv_path, "summary": summary_path, "metadata": metadata_path}
