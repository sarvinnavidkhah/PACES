"""PACES held-out evaluation entry points wrapping discrete-event simulation & cost model."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .baselines import build_scheduler
from .cost import CostModel, slo_violation_indicators
from .profiles import ProfileStore, Request
from .simulator import DiscreteEventSimulator, summarize_simulation


def run_eval(
    store: ProfileStore,
    trace: list[Request],
    method: str,
    seed: int = 17,
    fixed_cut: int = 8,
    model_policy: Any = None,
    account_cloud_input: bool = False,
    *,
    slo: tuple[float, float, float] = (2000.0, 150.0, 15000.0),
    weights: tuple[float, float, float] = (1.0, 0.25, 0.02),
    normalizers: tuple[float, float, float] = (15000.0, 1e7, 1.0),
    use_simulator: bool = True,
    enforce_quality: bool = True,
    enforce_memory: bool = True,
    queue_discipline: str | None = None,
) -> pd.DataFrame:
    """Evaluate a method over a request trace without leaking actual_generation_tokens.

    When `use_simulator=True` (default), runs `DiscreteEventSimulator` so arrival clocks,
    per-tier queues, per-token intervals, failure records, and SLO goodput are computed.
    When `use_simulator=False`, runs the conservative non-overlapping single-request model.
    """
    if method == "ablation_no_quality_mask_diagnostic":
        enforce_quality = False

    if use_simulator:
        sim = DiscreteEventSimulator(
            store,
            network_seed=seed,
            slo=slo,
            weights=weights,
            normalizers=normalizers,
            account_cloud_input=account_cloud_input,
            enforce_quality=enforce_quality,
            enforce_memory=enforce_memory,
        )
        df, _ = sim.run(
            trace,
            method,
            fixed_cut=fixed_cut,
            policy_seed=seed,
            model_policy=model_policy,
            queue_discipline=queue_discipline,
        )
        return df

    # Single-request non-overlapping mode (backward-compatible legacy path).
    actions = store.actions()
    model = CostModel(
        store,
        seed=seed,
        account_cloud_input=account_cloud_input,
        enforce_quality=enforce_quality,
        enforce_memory=enforce_memory,
    )
    sched = build_scheduler(
        method,
        fixed_cut=fixed_cut,
        seed=seed,
        model_policy=model_policy,
        slo=slo,
        weights=weights,
        normalizers=normalizers,
    )
    rows = []
    last = None
    for req in trace:
        obs = req.to_observation(queue_depth=0.0, last_action=last)
        plan = sched.select_plan(obs, actions, model)
        action = plan.to_action()
        estimate = model.evaluate(action, req, realized=True, last_action=last)
        if not estimate.feasible:
            raise RuntimeError(f"infeasible selection {action.label()} on request {req.request_id}: {estimate.reason}")
        prediction_match = req.predicted_generation_tokens == req.actual_generation_tokens
        viols = slo_violation_indicators(estimate.ttft_ms, estimate.tpot_p95_ms, estimate.e2e_ms, slo=slo)
        slo_ok = sum(viols) == 0.0
        rows.append(
            dict(
                request_id=req.request_id,
                method=sched.canonical_name,
                fidelity_status=sched.fidelity_status,
                status="completed",
                failure_reason="",
                action=action.label(),
                mode=action.mode,
                cut=action.cut,
                prefill_codec=action.prefill_codec,
                decode_codec=action.decode_codec,
                used_fallback=plan.used_fallback,
                controller_overhead_ms=plan.controller_overhead_ms,
                prompt_tokens=req.prompt_tokens,
                predicted_output_tokens=req.predicted_generation_tokens,
                actual_output_tokens=req.actual_generation_tokens,
                prediction_matches_realization=prediction_match,
                bandwidth_mbps=req.bandwidth_mbps,
                rtt_ms=req.rtt_ms,
                ttft_ms=estimate.ttft_ms,
                tpot_ms=estimate.tpot_ms,
                tpot_p95_ms=estimate.tpot_p95_ms,
                e2e_ms=estimate.e2e_ms,
                total_bytes=estimate.bytes,
                prefill_wire_bytes=estimate.prefill_wire_bytes,
                decode_wire_bytes=estimate.decode_wire_bytes,
                emulated_link_ms=estimate.link_ms,
                codec_ms=estimate.codec_ms,
                g_ttft=viols[0],
                g_tpot=viols[1],
                g_e2e=viols[2],
                slo_met=bool(slo_ok),
                metric_provenance=estimate.provenance,
                output_kind="PROFILE_DRIVEN_EMULATED_OUTCOME_NOT_PHYSICAL_REQUEST",
                network_kind="APPLICATION_LEVEL_EMULATION",
            )
        )
        last = action
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> dict[str, Any]:
    if df.empty:
        return {}
    if "completion_time_ms" in df.columns and "arrival_time_ms" in df.columns and "status" in df.columns:
        return summarize_simulation(df)
    valid_tpot = df["tpot_ms"].dropna() if "tpot_ms" in df.columns else pd.Series([], dtype=float)
    return {
        "requests": len(df),
        "p50_e2e_ms": float(df["e2e_ms"].median()),
        "p95_e2e_ms": float(np.quantile(df["e2e_ms"], 0.95)),
        "p99_e2e_ms": float(np.quantile(df["e2e_ms"], 0.99)),
        "p95_ttft_ms": float(np.quantile(df["ttft_ms"], 0.95)),
        "p95_tpot_ms": float(np.quantile(valid_tpot, 0.95)) if len(valid_tpot) else None,
        "bytes_per_request": float(df["total_bytes"].mean()),
        "slo_attainment": float(df["slo_met"].mean()),
        "profile_provenance": sorted(df["metric_provenance"].unique().tolist()),
        "output_kind": "PROFILE_DRIVEN_EMULATED_OUTCOME_NOT_PHYSICAL_REQUEST",
        "network_kind": "APPLICATION_LEVEL_EMULATION",
    }
