"""Discrete-event workload, queueing, and concurrency simulator for PACES.

Models arrival timestamps, per-tier compute queues (edge CPU and cloud GPU),
emulated boundary link serialization queues, FCFS and SLICE-style SLO-slack
queue disciplines, token-level inter-token intervals D_j, and exact SLO goodput
G_SLO over the simulated observation window T_w (manuscript Appendix A).

IMPORTANT PROVENANCE NOTE:
Queueing and link delays are simulated from measured compute profiles and seeded
application-level link parameters (`PROFILE_DRIVEN_EMULATED_OUTCOME_NOT_PHYSICAL_REQUEST`).
Never present discrete-event simulation outputs as physical multi-host WAN measurements.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np
import pandas as pd

from .actions import Action, ExecutionPlan
from .baselines import BaseScheduler, NoFeasibleActionError, build_scheduler
from .cost import CostModel, compute_base_cost, slo_violation_indicators
from .network import LinkEmulator
from .profiles import ProfileStore, Request, RequestObservation


@dataclass(frozen=True)
class SimulatedRequestRecord:
    request_id: int
    method: str
    fidelity_status: str
    queue_discipline: str
    status: str  # "completed", "infeasible", "missing_profile"
    failure_reason: str
    action: str
    mode: str
    cut: int
    prefill_codec: str
    decode_codec: str
    used_fallback: bool
    controller_overhead_ms: float
    prompt_tokens: int
    predicted_output_tokens: int
    actual_output_tokens: int
    prediction_matches_realization: bool
    bandwidth_mbps: float
    rtt_ms: float
    jitter_ms: float
    offered_load: float
    queue_depth_at_admission: int
    arrival_time_ms: float
    admitted_time_ms: float
    prefill_start_ms: float
    first_token_time_ms: float
    completion_time_ms: float
    edge_queue_ms: float
    cloud_queue_ms: float
    link_queue_ms: float
    reconfiguration_ms: float
    ttft_ms: float
    tpot_ms: float | None
    tpot_p95_ms: float | None
    e2e_ms: float
    total_bytes: int
    prefill_wire_bytes: int
    decode_wire_bytes: int
    emulated_link_ms: float
    codec_ms: float
    staging_ms: float
    switched: bool
    base_cost: float
    g_ttft: float
    g_tpot: float
    g_e2e: float
    slo_met: bool
    edge_used_mb: float
    cloud_used_mb: float
    metric_provenance: str
    output_kind: str = "PROFILE_DRIVEN_EMULATED_OUTCOME_NOT_PHYSICAL_REQUEST"
    network_kind: str = "APPLICATION_LEVEL_EMULATION"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def generate_poisson_trace(
    buckets: list[tuple[int, int]],
    *,
    n_requests: int = 60,
    arrival_rate_rps: float = 1.0,
    bandwidth_choices: tuple[float, ...] = (5.0, 20.0, 50.0, 100.0),
    rtt_choices: tuple[float, ...] = (10.0, 40.0, 100.0),
    jitter_choices: tuple[float, ...] = (0.0, 5.0),
    seed: int = 17,
    split: str = "test",
    provenance: str = "SYNTHETIC_TOY_NOT_FOR_PAPER",
    prediction_noise_prob: float = 0.0,
) -> list[Request]:
    """Generate a seeded Poisson-arrival trace aligned to profiled (prompt, generation) buckets."""
    if n_requests <= 0 or arrival_rate_rps <= 0 or not buckets:
        raise ValueError("n_requests, arrival_rate_rps, and buckets must be positive/non-empty")
    rng = np.random.default_rng(seed)
    gen_choices = sorted({g for _, g in buckets})
    reqs: list[Request] = []
    t_ms = 0.0
    for i in range(n_requests):
        if i > 0:
            t_ms += float(rng.exponential(1000.0 / arrival_rate_rps))
        p, g_act = buckets[int(rng.integers(0, len(buckets)))]
        if prediction_noise_prob > 0.0 and len(gen_choices) > 1 and rng.random() < prediction_noise_prob:
            g_pred = int(rng.choice([g for g in gen_choices if g != g_act]))
        else:
            g_pred = int(g_act)
        reqs.append(
            Request(
                request_id=i,
                prompt_tokens=int(p),
                predicted_generation_tokens=g_pred,
                actual_generation_tokens=int(g_act),
                bandwidth_mbps=float(rng.choice(bandwidth_choices)),
                rtt_ms=float(rng.choice(rtt_choices)),
                jitter_ms=float(rng.choice(jitter_choices)),
                offered_load=float(min(arrival_rate_rps / 5.0, 1.0)),
                arrival_time_ms=round(t_ms, 4),
                trace_seed=int(seed),
                split=split,
                provenance=provenance,
            )
        )
    return reqs


def generate_bursty_trace(
    buckets: list[tuple[int, int]],
    *,
    n_requests: int = 60,
    base_rate_rps: float = 0.5,
    burst_rate_rps: float = 4.0,
    burst_prob: float = 0.3,
    burst_length: int = 5,
    bandwidth_choices: tuple[float, ...] = (5.0, 20.0, 50.0, 100.0),
    rtt_choices: tuple[float, ...] = (10.0, 40.0, 100.0),
    jitter_choices: tuple[float, ...] = (0.0, 5.0),
    seed: int = 29,
    split: str = "test",
    provenance: str = "SYNTHETIC_TOY_NOT_FOR_PAPER",
) -> list[Request]:
    """Generate a seeded bursty (on/off) arrival trace for robustness & queueing evaluation."""
    if n_requests <= 0 or base_rate_rps <= 0 or burst_rate_rps <= 0 or not buckets:
        raise ValueError("Invalid bursty trace parameters")
    rng = np.random.default_rng(seed)
    reqs: list[Request] = []
    t_ms = 0.0
    in_burst = 0
    for i in range(n_requests):
        if in_burst <= 0 and rng.random() < burst_prob:
            in_burst = burst_length
        rate = burst_rate_rps if in_burst > 0 else base_rate_rps
        if i > 0:
            t_ms += float(rng.exponential(1000.0 / rate))
        p, g_act = buckets[int(rng.integers(0, len(buckets)))]
        reqs.append(
            Request(
                request_id=i,
                prompt_tokens=int(p),
                predicted_generation_tokens=int(g_act),
                actual_generation_tokens=int(g_act),
                bandwidth_mbps=float(rng.choice(bandwidth_choices)),
                rtt_ms=float(rng.choice(rtt_choices)),
                jitter_ms=float(rng.choice(jitter_choices)),
                offered_load=float(min(rate / 5.0, 1.0)),
                arrival_time_ms=round(t_ms, 4),
                trace_seed=int(seed),
                split=split,
                provenance=provenance,
            )
        )
        if in_burst > 0:
            in_burst -= 1
    return reqs


class DiscreteEventSimulator:
    """Deterministic discrete-event edge-cloud request simulator.

    Tracks per-device clocks (`edge_free_at`, `cloud_free_at`, `link_free_at`)
    and active in-flight completion times so `queue_depth`, waiting times, TTFT,
    per-token decode intervals D_j, E2E latency, and SLO goodput G_SLO are all
    internally consistent and analytically verifiable.
    """

    def __init__(
        self,
        store: ProfileStore,
        *,
        network_seed: int = 17,
        slo: tuple[float, float, float] = (2000.0, 150.0, 15000.0),
        weights: tuple[float, float, float] = (1.0, 0.25, 0.02),
        normalizers: tuple[float, float, float] = (15000.0, 1e7, 1.0),
        account_cloud_input: bool = False,
        enforce_quality: bool = True,
        enforce_memory: bool = True,
        margin_mb: float = 0.0,
    ):
        self.store = store
        self.network_seed = int(network_seed)
        self.slo = slo
        self.weights = weights
        self.normalizers = normalizers
        self.account_cloud_input = bool(account_cloud_input)
        self.cost_model = CostModel(
            store,
            seed=network_seed,
            account_cloud_input=account_cloud_input,
            enforce_quality=enforce_quality,
            enforce_memory=enforce_memory,
            margin_mb=margin_mb,
        )

    def _order_batch_by_discipline(
        self,
        pending: list[Request],
        discipline: str,
        current_time_ms: float,
    ) -> list[Request]:
        if discipline == "fcfs" or len(pending) <= 1:
            return sorted(pending, key=lambda r: (r.arrival_time_ms, r.request_id))
        if discipline == "slice_edf":
            # SLICE-style earliest-deadline-slack priority using ONLY observable arrival + predicted length.
            def slack_key(r: Request) -> tuple[float, int]:
                deadline = r.arrival_time_ms + self.slo[2]
                est_work = float(r.prompt_tokens) * 0.2 + float(r.predicted_generation_tokens) * 20.0
                return ((deadline - current_time_ms) - est_work, r.request_id)

            return sorted(pending, key=slack_key)
        raise ValueError(f"Unknown queue discipline: {discipline}")

    def run(
        self,
        trace: list[Request],
        scheduler: BaseScheduler | str,
        *,
        fixed_cut: int = 8,
        policy_seed: int = 17,
        model_policy: Any = None,
        queue_discipline: str | None = None,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        if isinstance(scheduler, str):
            sched = build_scheduler(
                scheduler,
                fixed_cut=fixed_cut,
                seed=policy_seed,
                model_policy=model_policy,
                slo=self.slo,
                weights=self.weights,
                normalizers=self.normalizers,
            )
        else:
            sched = scheduler

        discipline = queue_discipline or sched.queue_discipline
        actions = self.store.actions()

        # Sort incoming arrivals monotonically by simulated clock.
        arrivals = sorted(trace, key=lambda r: (r.arrival_time_ms, r.request_id))
        remaining = list(arrivals)

        edge_free_at = 0.0
        cloud_free_at = 0.0
        link_free_at = 0.0
        in_flight_completions: list[float] = []
        last_action: Action | None = None
        records: list[SimulatedRequestRecord] = []

        while remaining:
            # Determine which requests have already arrived by the earliest busy-server release,
            # allowing SLICE-style priority reordering among queued arrivals without looking into the future!
            server_ready = min(max(edge_free_at, cloud_free_at), max(edge_free_at, cloud_free_at, remaining[0].arrival_time_ms))
            waiting = [r for r in remaining if r.arrival_time_ms <= server_ready]
            if not waiting:
                waiting = [remaining[0]]
            ordered = self._order_batch_by_discipline(waiting, discipline, server_ready)
            req = ordered[0]
            remaining.remove(req)

            t_arr = float(req.arrival_time_ms)
            # Prune completed requests before computing live queue depth at admission.
            in_flight_completions = [c for c in in_flight_completions if c > t_arr]
            q_depth = len(in_flight_completions)
            edge_util = 1.0 if edge_free_at > t_arr else 0.0
            cloud_util = 1.0 if cloud_free_at > t_arr else 0.0

            obs = req.to_observation(
                queue_depth=float(q_depth),
                edge_utilization=edge_util,
                cloud_utilization=cloud_util,
                last_action=last_action,
            )

            # 1. Decision (strictly on RequestObservation — zero actual_generation_tokens leakage).
            try:
                plan: ExecutionPlan = sched.select_plan(obs, actions, self.cost_model)
            except NoFeasibleActionError as exc:
                records.append(self._failed_record(req, sched, discipline, q_depth, "infeasible", str(exc)))
                continue

            action = plan.to_action()
            # 2. Evaluator scores with actual_generation_tokens.
            gen_act = int(req.actual_generation_tokens)
            row = self.store.get(action, req.prompt_tokens, gen_act)
            if row is None:
                records.append(
                    self._failed_record(
                        req,
                        sched,
                        discipline,
                        q_depth,
                        "missing_profile",
                        f"no measured bucket for ({action.label()}, P={req.prompt_tokens}, G_act={gen_act})",
                        plan=plan,
                    )
                )
                continue
            if not self.cost_model.store.valid(
                row,
                req.edge_free_mb,
                req.cloud_free_mb,
                enforce_quality=self.cost_model.enforce_quality,
                enforce_memory=self.cost_model.enforce_memory,
                margin_mb=self.cost_model.margin_mb,
            ):
                records.append(
                    self._failed_record(
                        req,
                        sched,
                        discipline,
                        q_depth,
                        "infeasible",
                        f"realized action {action.label()} failed memory/quality constraints at G_act={gen_act}",
                        plan=plan,
                    )
                )
                continue

            switched = last_action is not None and last_action != action
            reconfig_ms = float(row.reconfiguration_ms) if switched else 0.0
            t_ready = t_arr + reconfig_ms
            decode_cnt = max(0, gen_act - 1)
            dec_comp = 0.0 if row.decode_compute_ms_per_token is None else float(row.decode_compute_ms_per_token)
            emu = LinkEmulator(self.network_seed + req.request_id)

            edge_q_ms = 0.0
            cloud_q_ms = 0.0
            link_q_ms = 0.0
            pre_wire = 0
            dec_wire = 0
            emulated_link_ms = 0.0
            decode_intervals: list[float] = []

            if action.mode == "cloud":
                prefill_start = max(t_ready, cloud_free_at)
                cloud_q_ms = max(0.0, prefill_start - t_ready)
                t_cur = prefill_start
                if self.account_cloud_input:
                    payload = int(req.prompt_tokens) * 4
                    l_start = max(t_cur, link_free_at)
                    link_q_ms += max(0.0, l_start - t_cur)
                    lres = emu.transmit(payload, 0, req.link())
                    t_cur = l_start + lres.link_delay_ms
                    link_free_at = t_cur
                    pre_wire = lres.wire_bytes
                    emulated_link_ms += lres.link_delay_ms
                t_first = t_cur + row.ttft_compute_ms
                t_prev = t_first
                for _ in range(decode_cnt):
                    t_next = t_prev + dec_comp
                    decode_intervals.append(t_next - t_prev)
                    t_prev = t_next
                t_end = t_prev
                cloud_free_at = t_end

            elif action.mode == "edge":
                prefill_start = max(t_ready, edge_free_at)
                edge_q_ms = max(0.0, prefill_start - t_ready)
                t_first = prefill_start + row.ttft_compute_ms
                t_prev = t_first
                for _ in range(decode_cnt):
                    t_next = t_prev + dec_comp
                    decode_intervals.append(t_next - t_prev)
                    t_prev = t_next
                t_end = t_prev
                edge_free_at = t_end

            else:  # split: edge prefix [0, k) -> boundary link -> cloud suffix [k, L)
                frac = action.cut / float(self.store.model_layers)
                e_pre = row.ttft_compute_ms * frac
                c_pre = row.ttft_compute_ms * (1.0 - frac)
                e_dec = dec_comp * frac
                c_dec = dec_comp * (1.0 - frac)

                prefill_start = max(t_ready, edge_free_at)
                edge_q_ms += max(0.0, prefill_start - t_ready)
                t_after_e = prefill_start + e_pre
                edge_free_at = t_after_e

                l_start = max(t_after_e, link_free_at)
                link_q_ms += max(0.0, l_start - t_after_e)
                l_pre = emu.transmit(row.prefill_payload_bytes, 4, req.link())
                t_after_l = l_start + l_pre.link_delay_ms
                link_free_at = t_after_l
                pre_wire = l_pre.wire_bytes
                emulated_link_ms += l_pre.link_delay_ms

                c_start = max(t_after_l, cloud_free_at)
                cloud_q_ms += max(0.0, c_start - t_after_l)
                t_first = c_start + c_pre
                cloud_free_at = t_first

                t_prev = t_first
                for _ in range(decode_cnt):
                    es = max(t_prev, edge_free_at)
                    edge_q_ms += max(0.0, es - t_prev)
                    ea = es + e_dec
                    edge_free_at = ea

                    ls = max(ea, link_free_at)
                    link_q_ms += max(0.0, ls - ea)
                    ld = emu.transmit(row.decode_payload_bytes_per_token, 4, req.link())
                    la = ls + ld.link_delay_ms
                    link_free_at = la
                    dec_wire += ld.wire_bytes
                    emulated_link_ms += ld.link_delay_ms

                    cs = max(la, cloud_free_at)
                    cloud_q_ms += max(0.0, cs - la)
                    ca = cs + c_dec
                    cloud_free_at = ca

                    decode_intervals.append(ca - t_prev)
                    t_prev = ca
                t_end = t_prev

            ttft_ms = t_first - t_arr
            e2e_ms = t_end - t_arr
            if decode_cnt == 0:
                tpot_mean: float | None = None
                tpot_p95: float | None = None
            else:
                tpot_mean = sum(decode_intervals) / decode_cnt
                s_int = sorted(decode_intervals)
                idx95 = min(len(s_int) - 1, int(math.ceil(0.95 * len(s_int))) - 1)
                tpot_p95 = s_int[max(0, idx95)]

            total_bytes = pre_wire + dec_wire
            g_ttft, g_tpot, g_e2e = slo_violation_indicators(ttft_ms, tpot_p95, e2e_ms, slo=self.slo)
            slo_met = (g_ttft == 0.0) and (g_tpot == 0.0) and (g_e2e == 0.0)
            base_cost = compute_base_cost(
                e2e_ms, total_bytes, switched, weights=self.weights, normalizers=self.normalizers
            )

            in_flight_completions.append(t_end)
            last_action = action

            records.append(
                SimulatedRequestRecord(
                    request_id=req.request_id,
                    method=sched.canonical_name,
                    fidelity_status=sched.fidelity_status,
                    queue_discipline=discipline,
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
                    prediction_matches_realization=(req.predicted_generation_tokens == req.actual_generation_tokens),
                    bandwidth_mbps=req.bandwidth_mbps,
                    rtt_ms=req.rtt_ms,
                    jitter_ms=req.jitter_ms,
                    offered_load=req.offered_load,
                    queue_depth_at_admission=q_depth,
                    arrival_time_ms=t_arr,
                    admitted_time_ms=t_ready,
                    prefill_start_ms=prefill_start,
                    first_token_time_ms=t_first,
                    completion_time_ms=t_end,
                    edge_queue_ms=edge_q_ms,
                    cloud_queue_ms=cloud_q_ms,
                    link_queue_ms=link_q_ms,
                    reconfiguration_ms=reconfig_ms,
                    ttft_ms=ttft_ms,
                    tpot_ms=tpot_mean,
                    tpot_p95_ms=tpot_p95,
                    e2e_ms=e2e_ms,
                    total_bytes=total_bytes,
                    prefill_wire_bytes=pre_wire,
                    decode_wire_bytes=dec_wire,
                    emulated_link_ms=emulated_link_ms,
                    codec_ms=float(row.codec_encode_ms + row.codec_decode_ms),
                    staging_ms=float(row.staging_ms),
                    switched=switched,
                    base_cost=base_cost,
                    g_ttft=g_ttft,
                    g_tpot=g_tpot,
                    g_e2e=g_e2e,
                    slo_met=slo_met,
                    edge_used_mb=row.edge_used_mb,
                    cloud_used_mb=row.cloud_used_mb,
                    metric_provenance=self.store.provenance,
                )
            )

        df = pd.DataFrame([r.to_dict() for r in records])
        summary = summarize_simulation(df)
        return df, summary

    def _failed_record(
        self,
        req: Request,
        sched: BaseScheduler,
        discipline: str,
        q_depth: int,
        status: str,
        reason: str,
        plan: ExecutionPlan | None = None,
    ) -> SimulatedRequestRecord:
        return SimulatedRequestRecord(
            request_id=req.request_id,
            method=sched.canonical_name,
            fidelity_status=sched.fidelity_status,
            queue_discipline=discipline,
            status=status,
            failure_reason=reason,
            action=plan.to_action().label() if plan else "none",
            mode=plan.mode if plan else "none",
            cut=plan.cut if plan else 0,
            prefill_codec=plan.prefill_codec if plan else "none",
            decode_codec=plan.decode_codec if plan else "none",
            used_fallback=plan.used_fallback if plan else False,
            controller_overhead_ms=plan.controller_overhead_ms if plan else 0.0,
            prompt_tokens=req.prompt_tokens,
            predicted_output_tokens=req.predicted_generation_tokens,
            actual_output_tokens=req.actual_generation_tokens,
            prediction_matches_realization=(req.predicted_generation_tokens == req.actual_generation_tokens),
            bandwidth_mbps=req.bandwidth_mbps,
            rtt_ms=req.rtt_ms,
            jitter_ms=req.jitter_ms,
            offered_load=req.offered_load,
            queue_depth_at_admission=q_depth,
            arrival_time_ms=float(req.arrival_time_ms),
            admitted_time_ms=float("nan"),
            prefill_start_ms=float("nan"),
            first_token_time_ms=float("nan"),
            completion_time_ms=float("nan"),
            edge_queue_ms=0.0,
            cloud_queue_ms=0.0,
            link_queue_ms=0.0,
            reconfiguration_ms=0.0,
            ttft_ms=float("nan"),
            tpot_ms=None,
            tpot_p95_ms=None,
            e2e_ms=float("nan"),
            total_bytes=0,
            prefill_wire_bytes=0,
            decode_wire_bytes=0,
            emulated_link_ms=0.0,
            codec_ms=0.0,
            staging_ms=0.0,
            switched=False,
            base_cost=float("nan"),
            g_ttft=1.0,
            g_tpot=1.0,
            g_e2e=1.0,
            slo_met=False,
            edge_used_mb=0.0,
            cloud_used_mb=0.0,
            metric_provenance=self.store.provenance,
        )


def summarize_simulation(df: pd.DataFrame) -> dict[str, Any]:
    """Summarize discrete-event simulation results including Appendix A SLO goodput."""
    if df.empty:
        return {}
    completed = df[df["status"] == "completed"]
    n_total = len(df)
    n_completed = len(completed)
    n_failed = n_total - n_completed

    if n_completed == 0:
        return {
            "requests_total": n_total,
            "requests_completed": 0,
            "requests_failed": n_failed,
            "failure_rate": 1.0,
            "slo_attainment": 0.0,
            "goodput_rps": 0.0,
            "throughput_rps": 0.0,
            "output_tokens_per_sec": 0.0,
            "profile_provenance": sorted(df["metric_provenance"].unique().tolist()),
            "output_kind": "PROFILE_DRIVEN_EMULATED_OUTCOME_NOT_PHYSICAL_REQUEST",
            "network_kind": "APPLICATION_LEVEL_EMULATION",
        }

    t_start = float(completed["arrival_time_ms"].min())
    t_end = float(completed["completion_time_ms"].max())
    window_sec = max((t_end - t_start) / 1000.0, 1e-9)
    slo_count = int(completed["slo_met"].sum())
    total_gen_tokens = int(completed["actual_output_tokens"].sum())

    valid_tpot = completed["tpot_ms"].dropna()
    valid_tpot_p95 = completed["tpot_p95_ms"].dropna()

    action_dist = (completed["action"].value_counts(normalize=True)).to_dict()
    mode_dist = (completed["mode"].value_counts(normalize=True)).to_dict()

    return {
        "requests": n_total,
        "requests_total": n_total,
        "requests_completed": n_completed,
        "requests_failed": n_failed,
        "failure_rate": float(n_failed / n_total),
        "observation_window_sec": float(window_sec),
        "p50_e2e_ms": float(completed["e2e_ms"].median()),
        "p95_e2e_ms": float(np.quantile(completed["e2e_ms"], 0.95)),
        "p99_e2e_ms": float(np.quantile(completed["e2e_ms"], 0.99)),
        "mean_e2e_ms": float(completed["e2e_ms"].mean()),
        "p50_ttft_ms": float(completed["ttft_ms"].median()),
        "p95_ttft_ms": float(np.quantile(completed["ttft_ms"], 0.95)),
        "p95_tpot_ms": float(np.quantile(valid_tpot_p95, 0.95)) if len(valid_tpot_p95) else None,
        "mean_tpot_ms": float(valid_tpot.mean()) if len(valid_tpot) else None,
        "bytes_per_request": float(completed["total_bytes"].mean()),
        "prefill_bytes_per_request": float(completed["prefill_wire_bytes"].mean()),
        "decode_bytes_per_request": float(completed["decode_wire_bytes"].mean()),
        "mean_codec_ms": float(completed["codec_ms"].mean()),
        "mean_controller_overhead_ms": float(completed["controller_overhead_ms"].mean()),
        "mean_queue_ms": float(
            (completed["edge_queue_ms"] + completed["cloud_queue_ms"] + completed["link_queue_ms"]).mean()
        ),
        "slo_attainment": float(slo_count / n_total),
        "ttft_violation_rate": float(df["g_ttft"].mean()),
        "tpot_violation_rate": float(df["g_tpot"].mean()),
        "e2e_violation_rate": float(df["g_e2e"].mean()),
        "goodput_rps": float(slo_count / window_sec),
        "throughput_rps": float(n_completed / window_sec),
        "output_tokens_per_sec": float(total_gen_tokens / window_sec),
        "fallback_rate": float(completed["used_fallback"].mean()),
        "switch_rate": float(completed["switched"].mean()),
        "mode_distribution": {str(k): float(v) for k, v in mode_dist.items()},
        "action_distribution": {str(k): float(v) for k, v in action_dist.items()},
        "profile_provenance": sorted(df["metric_provenance"].unique().tolist()),
        "output_kind": "PROFILE_DRIVEN_EMULATED_OUTCOME_NOT_PHYSICAL_REQUEST",
        "network_kind": "APPLICATION_LEVEL_EMULATION",
    }
