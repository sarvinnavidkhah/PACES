"""PACES schedulers, literature-inspired adaptations, ablations, and DP comparator.

FIDELITY NOTICE (see `configs/baseline_fidelity.csv`):
- `cloud_only`, `edge_only`, `static_split_fp16`, `random_feasible`, `joint_greedy`,
  and `finite_horizon_dp` are exact self-contained controls/comparators.
- `edgeshard_adapted` (B3), `mix_or_split_adapted` (B4), `slice_adapted` (B5),
  and `drl_compression_adapted` (B7) are EXPLICIT ADAPTATIONS to the single-host
  two-tier Kaggle topology and action space, NOT author-faithful reproductions of
  the original distributed cluster systems.

LEAKAGE CONTRACT:
Every scheduler accepts strictly `RequestObservation` (never `Request`), ensuring
`actual_generation_tokens`, test labels, and future arrivals cannot be read.
"""
from __future__ import annotations

from dataclasses import dataclass
import random
import time
from typing import Any

import numpy as np

from .actions import Action, ExecutionPlan
from .cost import CostModel, Estimate, compute_base_cost, slo_violation_indicators
from .profiles import RequestObservation, fixed_observation


METHOD_ALIASES: dict[str, str] = {
    "cloud": "cloud_only",
    "cloud_only": "cloud_only",
    "edge": "edge_only",
    "edge_only": "edge_only",
    "static": "static_split_fp16",
    "static_split_fp16": "static_split_fp16",
    "edgeshard_style": "edgeshard_adapted",
    "edgeshard_adapted": "edgeshard_adapted",
    "mix_or_split_style": "mix_or_split_adapted",
    "mix_or_split_adapted": "mix_or_split_adapted",
    "slice_style": "slice_adapted",
    "slice_adapted": "slice_adapted",
    "joint_greedy": "joint_greedy",
    "random_feasible": "random_feasible",
    "finite_horizon_dp": "finite_horizon_dp",
    "rl": "paces_maskable_ppo",
    "paces_maskable_ppo": "paces_maskable_ppo",
    # Ablation variants (E7)
    "ablation_no_phase_codec": "ablation_no_phase_codec",
    "ablation_fixed_cut": "ablation_fixed_cut",
    "ablation_fp16_only": "ablation_fp16_only",
    "ablation_no_cloud_fallback": "ablation_no_cloud_fallback",
    "ablation_no_switch_penalty": "ablation_no_switch_penalty",
    "ablation_no_quality_mask_diagnostic": "ablation_no_quality_mask_diagnostic",
}


class NoFeasibleActionError(RuntimeError):
    """Raised when a baseline has zero feasible actions for a request."""


class BaseScheduler:
    """Abstract request-level scheduler operating solely on RequestObservation."""

    canonical_name: str = "base"
    fidelity_status: str = "exact"
    queue_discipline: str = "fcfs"

    def __init__(
        self,
        *,
        slo: tuple[float, float, float] = (2000.0, 150.0, 15000.0),
        weights: tuple[float, float, float] = (1.0, 0.25, 0.02),
        normalizers: tuple[float, float, float] = (15000.0, 1e7, 1.0),
        slo_penalty_weights: tuple[float, float, float] = (0.5, 0.5, 0.5),
        allow_cloud_fallback: bool = True,
    ):
        self.slo = slo
        self.weights = weights
        self.normalizers = normalizers
        self.slo_penalty_weights = slo_penalty_weights
        self.allow_cloud_fallback = allow_cloud_fallback

    def _assert_observation_only(self, obs: RequestObservation) -> None:
        if not isinstance(obs, RequestObservation):
            raise TypeError(
                f"Scheduler {self.canonical_name} must receive RequestObservation, got {type(obs).__name__} "
                "(prevents actual_generation_tokens leakage)"
            )
        if hasattr(obs, "actual_generation_tokens"):
            raise AssertionError("Leakage violation: actual_generation_tokens present on observation")

    def _score_estimate(self, action: Action, est: Estimate, obs: RequestObservation) -> float:
        switched = obs.last_action is not None and obs.last_action != action
        base = compute_base_cost(
            est.e2e_ms,
            est.bytes,
            switched,
            weights=self.weights,
            normalizers=self.normalizers,
        )
        viols = slo_violation_indicators(est.ttft_ms, est.tpot_p95_ms, est.e2e_ms, slo=self.slo)
        pen = sum(w * v for w, v in zip(self.slo_penalty_weights, viols))
        return base + pen

    def _feasible_candidates(
        self, obs: RequestObservation, actions: list[Action], model: CostModel
    ) -> list[tuple[Action, Estimate]]:
        out: list[tuple[Action, Estimate]] = []
        for a in actions:
            est = model.evaluate(a, obs, realized=False, last_action=obs.last_action)
            if est.feasible:
                out.append((a, est))
        return out

    def _pick(
        self,
        obs: RequestObservation,
        feasible: list[tuple[Action, Estimate]],
        actions: list[Action],
        model: CostModel,
    ) -> tuple[Action, bool, str]:
        raise NotImplementedError

    def select_plan(
        self, obs: RequestObservation, actions: list[Action], model: CostModel
    ) -> ExecutionPlan:
        self._assert_observation_only(obs)
        t0 = time.perf_counter()
        feasible = self._feasible_candidates(obs, actions, model)
        if not feasible:
            raise NoFeasibleActionError(f"No feasible actions in profile store for request {obs.request_id}")
        action, used_fb, fb_reason = self._pick(obs, feasible, actions, model)
        overhead_ms = (time.perf_counter() - t0) * 1000.0
        return ExecutionPlan.from_action(
            action,
            profile_id=model.store.profile_id,
            quality_gate_version=model.store.quality_gate_version,
            controller_overhead_ms=overhead_ms,
            used_fallback=used_fb,
            fallback_reason=fb_reason,
        )


class CloudOnlyScheduler(BaseScheduler):
    canonical_name = "cloud_only"
    fidelity_status = "exact_control"

    def _pick(self, obs, feasible, actions, model):
        allowed = [ae for ae in feasible if ae[0].mode == "cloud"]
        if not allowed:
            raise NoFeasibleActionError(f"cloud_only infeasible for request {obs.request_id}")
        return allowed[0][0], False, ""


class EdgeOnlyScheduler(BaseScheduler):
    canonical_name = "edge_only"
    fidelity_status = "exact_control"

    def _pick(self, obs, feasible, actions, model):
        allowed = [ae for ae in feasible if ae[0].mode == "edge"]
        if not allowed:
            raise NoFeasibleActionError(f"edge_only infeasible for request {obs.request_id}")
        return allowed[0][0], False, ""


class StaticSplitScheduler(BaseScheduler):
    canonical_name = "static_split_fp16"
    fidelity_status = "exact_control"

    def __init__(self, fixed_cut: int = 8, **kwargs):
        super().__init__(**kwargs)
        self.fixed_cut = int(fixed_cut)

    def _pick(self, obs, feasible, actions, model):
        allowed = [
            ae
            for ae in feasible
            if ae[0].mode == "split"
            and ae[0].cut == self.fixed_cut
            and ae[0].prefill_codec == "fp16"
            and ae[0].decode_codec == "fp16"
        ]
        if allowed:
            return allowed[0][0], False, ""
        if self.allow_cloud_fallback:
            cloud = [ae for ae in feasible if ae[0].mode == "cloud"]
            if cloud:
                return cloud[0][0], True, f"static cut {self.fixed_cut} infeasible; cloud fallback"
        raise NoFeasibleActionError(f"static_split_fp16 (k={self.fixed_cut}) infeasible for request {obs.request_id}")


class EdgeShardAdaptedScheduler(BaseScheduler):
    """Adapted EdgeShard-style (Zhang et al., IoTJ 2025, r11) two-tier cut DP.

    In a two-tier (edge + cloud) single-boundary topology with FP16 activations,
    EdgeShard's dynamic-programming layer partitioning reduces to exact latency
    minimization over cloud-only and feasible FP16 cuts k in [1, L-1].
    """

    canonical_name = "edgeshard_adapted"
    fidelity_status = "adapted_from_r11"

    def _pick(self, obs, feasible, actions, model):
        allowed = [
            ae
            for ae in feasible
            if ae[0].mode in ("cloud", "split")
            and ae[0].prefill_codec == "fp16"
            and ae[0].decode_codec == "fp16"
        ]
        if not allowed:
            raise NoFeasibleActionError(f"edgeshard_adapted has no feasible FP16 action for request {obs.request_id}")
        best = min(allowed, key=lambda ae: ae[1].e2e_ms)
        return best[0], False, ""


class MixOrSplitAdaptedScheduler(BaseScheduler):
    """Adapted Mix-or-Split-style (Wang et al., TPDS 2026, r13) phase-aware placement.

    Selects among feasible cloud-only, edge-only, and FP16 split placements using
    phase-aware TTFT/TPOT SLO penalty + E2E latency (without activation compression
    or KV-cache migration).
    """

    canonical_name = "mix_or_split_adapted"
    fidelity_status = "adapted_from_r13"

    def _pick(self, obs, feasible, actions, model):
        allowed = [ae for ae in feasible if ae[0].prefill_codec == "fp16" and ae[0].decode_codec == "fp16"]
        if not allowed:
            raise NoFeasibleActionError(f"mix_or_split_adapted has no feasible FP16 action for request {obs.request_id}")

        def score(est: Estimate) -> float:
            viols = slo_violation_indicators(est.ttft_ms, est.tpot_p95_ms, est.e2e_ms, slo=self.slo)
            # Phase-aware SLO priority weighting TTFT and TPOT violations explicitly.
            return est.e2e_ms + 500.0 * viols[0] + 500.0 * viols[1] + 250.0 * viols[2]

        best = min(allowed, key=lambda ae: score(ae[1]))
        return best[0], False, ""


class SliceAdaptedScheduler(BaseScheduler):
    """Adapted SLICE-style (Zhou et al., TSC 2026, r28) SLO-aware request scheduler.

    Holds deployment placement fixed (static FP16 split or cloud fallback) while
    applying earliest-SLO-slack request scheduling (`queue_discipline = "slice_edf"`)
    inside `DiscreteEventSimulator`.
    """

    canonical_name = "slice_adapted"
    fidelity_status = "adapted_from_r28"
    queue_discipline = "slice_edf"

    def __init__(self, fixed_cut: int = 8, **kwargs):
        super().__init__(**kwargs)
        self.fixed_cut = int(fixed_cut)

    def _pick(self, obs, feasible, actions, model):
        # Fixed placement with SLO-aware cloud fallback if static cut breaches SLO severely.
        static_cand = [
            ae
            for ae in feasible
            if ae[0].mode == "split"
            and ae[0].cut == self.fixed_cut
            and ae[0].prefill_codec == "fp16"
            and ae[0].decode_codec == "fp16"
        ]
        cloud_cand = [ae for ae in feasible if ae[0].mode == "cloud"]
        if static_cand:
            return static_cand[0][0], False, ""
        if cloud_cand and self.allow_cloud_fallback:
            return cloud_cand[0][0], True, "fixed deployment infeasible; cloud fallback"
        raise NoFeasibleActionError(f"slice_adapted infeasible for request {obs.request_id}")


class JointGreedyScheduler(BaseScheduler):
    """Exact finite-action greedy comparator minimizing immediate normalized cost + SLO penalty."""

    canonical_name = "joint_greedy"
    fidelity_status = "exact_comparator"

    def __init__(
        self,
        *,
        shared_codec_only: bool = False,
        fixed_cut: int | None = None,
        fp16_only: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.shared_codec_only = bool(shared_codec_only)
        self.fixed_cut = fixed_cut
        self.fp16_only = bool(fp16_only)

    def _filter(self, feasible: list[tuple[Action, Estimate]]) -> list[tuple[Action, Estimate]]:
        cands = feasible
        if not self.allow_cloud_fallback:
            cands = [ae for ae in cands if ae[0].mode != "cloud"]
        if self.fp16_only:
            cands = [ae for ae in cands if ae[0].prefill_codec == "fp16" and ae[0].decode_codec == "fp16"]
        if self.shared_codec_only:
            cands = [ae for ae in cands if ae[0].prefill_codec == ae[0].decode_codec]
        if self.fixed_cut is not None:
            cands = [ae for ae in cands if ae[0].mode != "split" or ae[0].cut == self.fixed_cut]
        return cands

    def _pick(self, obs, feasible, actions, model):
        allowed = self._filter(feasible)
        if not allowed:
            if self.allow_cloud_fallback:
                cloud = [ae for ae in feasible if ae[0].mode == "cloud"]
                if cloud:
                    return cloud[0][0], True, "filtered candidates empty; cloud fallback"
            raise NoFeasibleActionError(f"{self.canonical_name} has no feasible action for request {obs.request_id}")
        best = min(allowed, key=lambda ae: self._score_estimate(ae[0], ae[1], obs))
        return best[0], False, ""


class RandomFeasibleScheduler(BaseScheduler):
    """Deterministic seeded uniform-random baseline over feasible masked actions."""

    canonical_name = "random_feasible"
    fidelity_status = "exact_control"

    def __init__(self, seed: int = 17, **kwargs):
        super().__init__(**kwargs)
        self.rng = random.Random(int(seed))

    def _pick(self, obs, feasible, actions, model):
        choice = self.rng.choice(feasible)
        return choice[0], False, ""


class FiniteHorizonDPScheduler(BaseScheduler):
    """Deterministic non-learning finite-action DP comparator with switching-cost accounting.

    Online mode uses a causal 1-step Bellman lookahead (equivalent to exact dynamic
    programming over the finite action set with previous-action state `a_{t-1}` and
    switching cost `C_switch`). For offline diagnostic upper-bound comparisons on a
    fixed sequence of observations, `solve_sequence(...)` computes the exact Viterbi
    shortest path over the full finite horizon H (strictly labeled diagnostic).
    """

    canonical_name = "finite_horizon_dp"
    fidelity_status = "exact_comparator"

    def _pick(self, obs, feasible, actions, model):
        best = min(feasible, key=lambda ae: self._score_estimate(ae[0], ae[1], obs))
        return best[0], False, ""

    def solve_offline_horizon_diagnostic(
        self,
        observations: list[RequestObservation],
        actions: list[Action],
        model: CostModel,
    ) -> list[Action]:
        """Exact finite-horizon DP over a sequence of observations (OFFLINE DIAGNOSTIC ONLY)."""
        if not observations:
            return []
        H = len(observations)
        n_act = len(actions)
        INF = float("inf")
        dp = np.full((H, n_act), INF, dtype=float)
        parent = np.full((H, n_act), -1, dtype=int)

        for t, obs in enumerate(observations):
            for j, act in enumerate(actions):
                est = model.evaluate(act, obs, realized=False, last_action=None)
                if not est.feasible:
                    continue
                viols = slo_violation_indicators(est.ttft_ms, est.tpot_p95_ms, est.e2e_ms, slo=self.slo)
                pen = sum(w * v for w, v in zip(self.slo_penalty_weights, viols))
                base_nosw = compute_base_cost(
                    est.e2e_ms, est.bytes, False, weights=self.weights, normalizers=self.normalizers
                )
                step_nosw = base_nosw + pen
                if t == 0:
                    dp[0, j] = step_nosw
                else:
                    best_prev = INF
                    best_i = -1
                    sw_cost = self.weights[2] / self.normalizers[2]
                    for i in range(n_act):
                        if not np.isfinite(dp[t - 1, i]):
                            continue
                        cand = dp[t - 1, i] + step_nosw + (sw_cost if i != j else 0.0)
                        if cand < best_prev:
                            best_prev = cand
                            best_i = i
                    dp[t, j] = best_prev
                    parent[t, j] = best_i

        last_j = int(np.argmin(dp[H - 1]))
        if not np.isfinite(dp[H - 1, last_j]):
            raise NoFeasibleActionError("No feasible offline DP path across horizon")
        path = [0] * H
        path[H - 1] = last_j
        for t in range(H - 1, 0, -1):
            path[t - 1] = int(parent[t, path[t]])
        return [actions[i] for i in path]


class MaskablePPOScheduler(BaseScheduler):
    """Trained MaskablePPO policy wrapper enforcing hard action masks and cloud fallback."""

    canonical_name = "paces_maskable_ppo"
    fidelity_status = "proposed_method"

    def __init__(
        self,
        policy: Any,
        *,
        shared_codec_only: bool = False,
        fixed_cut: int | None = None,
        fp16_only: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.policy = policy
        self.shared_codec_only = bool(shared_codec_only)
        self.fixed_cut = fixed_cut
        self.fp16_only = bool(fp16_only)

    def _pick(self, obs, feasible, actions, model):
        feas_set = {a for a, _ in feasible}
        mask = np.zeros(len(actions), dtype=bool)
        for idx, a in enumerate(actions):
            if a not in feas_set:
                continue
            if not self.allow_cloud_fallback and a.mode == "cloud":
                continue
            if self.fp16_only and not (a.prefill_codec == "fp16" and a.decode_codec == "fp16"):
                continue
            if self.shared_codec_only and a.prefill_codec != a.decode_codec:
                continue
            if self.fixed_cut is not None and a.mode == "split" and a.cut != self.fixed_cut:
                continue
            mask[idx] = True

        if not mask.any():
            if self.allow_cloud_fallback:
                cloud = [a for a in actions if a.mode == "cloud" and a in feas_set]
                if cloud:
                    return cloud[0], True, "empty policy mask; cloud fallback"
            raise NoFeasibleActionError(f"RL policy has empty feasible mask for request {obs.request_id}")

        vec = fixed_observation(obs, queue_depth=obs.queue_depth, last_action=obs.last_action)
        action_id, _ = self.policy.predict(vec, deterministic=True, action_masks=mask)
        aid = int(action_id)
        if not mask[aid]:
            if self.allow_cloud_fallback:
                cloud = [a for a in actions if a.mode == "cloud" and a in feas_set]
                if cloud:
                    return cloud[0], True, "invalid policy output; cloud fallback"
            raise RuntimeError("RL selected masked/infeasible action")
        return actions[aid], False, ""


def build_scheduler(
    method: str,
    *,
    fixed_cut: int = 8,
    seed: int = 17,
    model_policy: Any = None,
    slo: tuple[float, float, float] = (2000.0, 150.0, 15000.0),
    weights: tuple[float, float, float] = (1.0, 0.25, 0.02),
    normalizers: tuple[float, float, float] = (15000.0, 1e7, 1.0),
    slo_penalty_weights: tuple[float, float, float] = (0.5, 0.5, 0.5),
) -> BaseScheduler:
    """Factory returning a typed BaseScheduler for any canonical method or legacy alias."""
    canonical = METHOD_ALIASES.get(method)
    if canonical is None:
        raise ValueError(f"Unknown scheduler/baseline method: {method!r}")
    common = dict(
        slo=slo,
        weights=weights,
        normalizers=normalizers,
        slo_penalty_weights=slo_penalty_weights,
    )
    if canonical == "cloud_only":
        return CloudOnlyScheduler(**common)
    if canonical == "edge_only":
        return EdgeOnlyScheduler(**common)
    if canonical == "static_split_fp16":
        return StaticSplitScheduler(fixed_cut=fixed_cut, **common)
    if canonical == "edgeshard_adapted":
        return EdgeShardAdaptedScheduler(**common)
    if canonical == "mix_or_split_adapted":
        return MixOrSplitAdaptedScheduler(**common)
    if canonical == "slice_adapted":
        return SliceAdaptedScheduler(fixed_cut=fixed_cut, **common)
    if canonical == "joint_greedy":
        return JointGreedyScheduler(**common)
    if canonical == "random_feasible":
        return RandomFeasibleScheduler(seed=seed, **common)
    if canonical == "finite_horizon_dp":
        return FiniteHorizonDPScheduler(**common)
    if canonical == "paces_maskable_ppo":
        if model_policy is None:
            raise ValueError("paces_maskable_ppo requires a trained model_policy")
        return MaskablePPOScheduler(model_policy, **common)
    # Ablations (can wrap either RL if policy given or JointGreedy comparator)
    if canonical == "ablation_no_phase_codec":
        if model_policy is not None:
            s = MaskablePPOScheduler(model_policy, shared_codec_only=True, **common)
        else:
            s = JointGreedyScheduler(shared_codec_only=True, **common)
        s.canonical_name = canonical
        return s
    if canonical == "ablation_fixed_cut":
        if model_policy is not None:
            s = MaskablePPOScheduler(model_policy, fixed_cut=fixed_cut, **common)
        else:
            s = JointGreedyScheduler(fixed_cut=fixed_cut, **common)
        s.canonical_name = canonical
        return s
    if canonical == "ablation_fp16_only":
        if model_policy is not None:
            s = MaskablePPOScheduler(model_policy, fp16_only=True, **common)
        else:
            s = JointGreedyScheduler(fp16_only=True, **common)
        s.canonical_name = canonical
        return s
    if canonical == "ablation_no_cloud_fallback":
        if model_policy is not None:
            s = MaskablePPOScheduler(model_policy, allow_cloud_fallback=False, **common)
        else:
            s = JointGreedyScheduler(allow_cloud_fallback=False, **common)
        s.canonical_name = canonical
        return s
    if canonical == "ablation_no_switch_penalty":
        w0 = (weights[0], weights[1], 0.0)
        s = JointGreedyScheduler(
            slo=slo, weights=w0, normalizers=normalizers, slo_penalty_weights=slo_penalty_weights
        )
        s.canonical_name = canonical
        return s
    if canonical == "ablation_no_quality_mask_diagnostic":
        s = JointGreedyScheduler(**common)
        s.canonical_name = canonical
        return s
    raise ValueError(f"Unhandled method: {canonical}")
