"""PACES profile-driven cost model and unified objective calculation.

Request-specific network delay is application-level emulation, NOT physical WAN measurement.
Every profile row is looked up for the exact (prompt, generation, action) bucket.
Missing buckets are NEVER interpolated or extrapolated silently.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from .actions import Action
from .network import LinkEmulator
from .profiles import ProfileStore, Request, RequestObservation


@dataclass
class Estimate:
    action: Action
    feasible: bool
    ttft_ms: float = float("inf")
    tpot_ms: float | None = float("inf")
    tpot_p95_ms: float | None = float("inf")
    e2e_ms: float = float("inf")
    bytes: int = 0
    prefill_wire_bytes: int = 0
    decode_wire_bytes: int = 0
    link_ms: float = 0.0
    codec_ms: float = 0.0
    staging_ms: float = 0.0
    reconfiguration_ms: float = 0.0
    quality_valid: bool = False
    memory_feasible: bool = False
    reason: str = ""
    provenance: str = ""


def compute_base_cost(
    e2e_ms: float,
    total_bytes: int,
    switched: bool,
    *,
    weights: tuple[float, float, float] = (1.0, 0.25, 0.02),
    normalizers: tuple[float, float, float] = (15000.0, 1e7, 1.0),
) -> float:
    """Manuscript Eq. (20)/(24): c_t = alpha*(E2E/T0) + beta*(B_tx/B0) + delta*(C_switch/C0).

    Codec time is already embedded inside E2E; critical-path reconfiguration time is in T_adm/E2E.
    Neither is double-counted here.
    """
    alpha, beta, delta = weights
    t0, b0, c0 = normalizers
    if t0 <= 0 or b0 <= 0 or c0 <= 0:
        raise ValueError("Normalizers (T0, B0, C0) must be positive")
    churn = 1.0 if switched else 0.0
    return float(alpha * (e2e_ms / t0) + beta * (total_bytes / b0) + delta * (churn / c0))


def slo_violation_indicators(
    ttft_ms: float,
    tpot_ms: float | None,
    e2e_ms: float,
    slo: tuple[float, float, float] = (2000.0, 150.0, 15000.0),
) -> tuple[float, float, float]:
    """Request-level binary SLO violation indicators (g_TTFT, g_TPOT, g_E2E).

    When G=1, tpot_ms is None (N/A) and g_TPOT is 0.0 (not violated).
    """
    tau_ttft, tau_tpot, tau_e2e = slo
    g_ttft = 1.0 if ttft_ms > tau_ttft else 0.0
    g_tpot = 1.0 if (tpot_ms is not None and not math.isnan(tpot_ms) and tpot_ms > tau_tpot) else 0.0
    g_e2e = 1.0 if e2e_ms > tau_e2e else 0.0
    return (g_ttft, g_tpot, g_e2e)


class CostModel:
    """Profile-driven request cost estimator with strict no-leakage enforcement."""

    def __init__(
        self,
        store: ProfileStore,
        seed: int = 0,
        account_cloud_input: bool = False,
        *,
        enforce_quality: bool = True,
        enforce_memory: bool = True,
        margin_mb: float = 0.0,
    ):
        self.store = store
        self.seed = int(seed)
        self.account_cloud_input = bool(account_cloud_input)
        self.enforce_quality = bool(enforce_quality)
        self.enforce_memory = bool(enforce_memory)
        self.margin_mb = float(margin_mb)

    def evaluate(
        self,
        action: Action,
        req: Request | RequestObservation,
        realized: bool = False,
        *,
        last_action: Action | None = None,
        queue_delay_ms: float = 0.0,
    ) -> Estimate:
        """Estimate request metrics.

        When `realized=False` (decision time), ONLY `predicted_generation_tokens` is read.
        When `realized=True` (evaluator scoring), `actual_generation_tokens` is read from `Request`.
        """
        if realized:
            if not isinstance(req, Request):
                raise TypeError("realized=True requires evaluator Request with actual_generation_tokens")
            generation = int(req.actual_generation_tokens)
        else:
            generation = int(req.predicted_generation_tokens)

        if generation <= 0:
            raise ValueError("generation tokens must be positive")

        row = self.store.get(action, req.prompt_tokens, generation)
        if row is None:
            return Estimate(
                action,
                False,
                reason="missing profile bucket",
                provenance=self.store.provenance,
            )

        mem_ok = self.store.memory_feasible(row, req.edge_free_mb, req.cloud_free_mb, margin_mb=self.margin_mb)
        qual_ok = bool(row.valid_quality)
        if (self.enforce_quality and not qual_ok) or (self.enforce_memory and not mem_ok):
            reasons = []
            if self.enforce_quality and not qual_ok:
                reasons.append("invalid quality")
            if self.enforce_memory and not mem_ok:
                reasons.append("memory limit exceeded")
            return Estimate(
                action,
                False,
                quality_valid=qual_ok,
                memory_feasible=mem_ok,
                reason="; ".join(reasons),
                provenance=self.store.provenance,
            )

        switched = last_action is not None and last_action != action
        reconfig_ms = float(row.reconfiguration_ms) if switched else 0.0
        adm_ms = max(0.0, float(queue_delay_ms)) + reconfig_ms
        decode_cnt = max(0, generation - 1)
        dec_comp = 0.0 if row.decode_compute_ms_per_token is None else float(row.decode_compute_ms_per_token)

        if action.mode in ("cloud", "edge"):
            if self.account_cloud_input and action.mode == "cloud":
                payload = int(req.prompt_tokens) * 4  # int32 token IDs
                link = LinkEmulator(self.seed + req.request_id).transmit(payload, 0, req.link())
                ttft = adm_ms + row.ttft_compute_ms + link.link_delay_ms
                net = link.link_delay_ms
                wire = payload
            else:
                ttft = adm_ms + row.ttft_compute_ms
                net = 0.0
                wire = 0

            if decode_cnt == 0:
                tpot: float | None = None
                tpot_p95: float | None = None
                e2e = ttft
            else:
                tpot = dec_comp
                tpot_p95 = dec_comp
                e2e = ttft + decode_cnt * dec_comp
            return Estimate(
                action=action,
                feasible=True,
                ttft_ms=ttft,
                tpot_ms=tpot,
                tpot_p95_ms=tpot_p95,
                e2e_ms=e2e,
                bytes=wire,
                prefill_wire_bytes=wire,
                decode_wire_bytes=0,
                link_ms=net,
                codec_ms=0.0,
                staging_ms=0.0,
                reconfiguration_ms=reconfig_ms,
                quality_valid=qual_ok,
                memory_feasible=mem_ok,
                provenance=self.store.provenance,
            )

        emulator = LinkEmulator(self.seed + req.request_id)
        link_pre = emulator.transmit(row.prefill_payload_bytes, 4, req.link())
        link_decs = [emulator.transmit(row.decode_payload_bytes_per_token, 4, req.link()) for _ in range(decode_cnt)]
        ttft = adm_ms + row.ttft_compute_ms + link_pre.link_delay_ms

        if decode_cnt == 0:
            tpot = None
            tpot_p95 = None
            e2e = ttft
        else:
            dec_intervals = [dec_comp + x.link_delay_ms for x in link_decs]
            tpot = sum(dec_intervals) / decode_cnt
            # Empirical 95th percentile over per-token inter-token intervals D_j
            sorted_int = sorted(dec_intervals)
            idx95 = min(len(sorted_int) - 1, int(math.ceil(0.95 * len(sorted_int))) - 1)
            tpot_p95 = sorted_int[max(0, idx95)]
            e2e = ttft + sum(dec_intervals)

        dwire = sum(x.wire_bytes for x in link_decs)
        ntime = link_pre.link_delay_ms + sum(x.link_delay_ms for x in link_decs)
        return Estimate(
            action=action,
            feasible=True,
            ttft_ms=ttft,
            tpot_ms=tpot,
            tpot_p95_ms=tpot_p95,
            e2e_ms=e2e,
            bytes=link_pre.wire_bytes + dwire,
            prefill_wire_bytes=link_pre.wire_bytes,
            decode_wire_bytes=dwire,
            link_ms=ntime,
            codec_ms=float(row.codec_encode_ms + row.codec_decode_ms),
            staging_ms=float(row.staging_ms),
            reconfiguration_ms=reconfig_ms,
            quality_valid=qual_ok,
            memory_feasible=mem_ok,
            provenance=self.store.provenance,
        )


def choose_action(
    name: str,
    model: CostModel,
    req: Request | RequestObservation,
    actions: list[Action],
    fixed_cut: int | None = None,
    *,
    seed: int = 17,
    last_action: Action | None = None,
) -> Action:
    """Backward-compatible wrapper dispatching to `paces.baselines` schedulers.

    Always converts `Request` -> `RequestObservation` so hidden evaluator fields
    (`actual_generation_tokens`) can NEVER enter baseline selection.
    """
    from .baselines import build_scheduler

    obs = req.to_observation(last_action=last_action) if isinstance(req, Request) else req
    sched = build_scheduler(name, fixed_cut=fixed_cut or 8, seed=seed)
    plan = sched.select_plan(obs, actions, model)
    return plan.to_action()
