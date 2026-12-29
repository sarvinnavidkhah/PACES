"""Finite-horizon constrained MaskablePPO with projected primal-dual updates.

Implements manuscript Section IV-E / Eqs. (23)-(28):
- Base cost: c_t = alpha*(E2E/T0) + beta*(B_tx/B0) + delta*(C_switch/C0)
- Immediate reward: r_t = -c_t - sum_r lambda_r * g_{r,t}
- Projected dual update (TRAINING EPISODES ONLY):
    lambda_r <- max(0, lambda_r + dual_lr * (gbar_r - epsilon_r))
- Memory and validation-quality infeasibility handled via hard action masks.
- Validation checkpoint selection freezes policy and dual variables before held-out test.

NOTE: Finite-horizon CMDP existence (Theorem 2) is NOT a convergence proof for neural PPO.
Always report multi-seed variance and compare against non-learning `joint_greedy` and DP.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

from .actions import Action
from .cost import CostModel, compute_base_cost, slo_violation_indicators
from .profiles import ProfileStore, Request, fixed_observation
from .util import seed_all, write_json

# gymnasium is optional: non-RL tools and PrimalDualController unit tests work without it.
try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    gym = None
    spaces = None


@dataclass
class DualUpdateRecord:
    episode: int
    gbar_ttft: float
    gbar_tpot: float
    gbar_e2e: float
    lambda_before: list[float]
    lambda_after: list[float]
    episode_mean_base_cost: float
    episode_mean_reward: float


class PrimalDualController:
    """Projected Lagrangian dual multiplier controller (manuscript Eq. 28).

    Enforces strict separation between training updates and frozen validation/test evaluation.
    """

    def __init__(
        self,
        initial_duals: tuple[float, float, float] = (0.5, 0.5, 0.5),
        budgets: tuple[float, float, float] = (0.05, 0.05, 0.05),
        dual_lr: float = 0.01,
        *,
        max_dual: float = 100.0,
        frozen: bool = False,
    ):
        if any(d < 0 for d in initial_duals):
            raise ValueError("Initial dual multipliers must be >= 0")
        if any(not 0.0 <= b <= 1.0 for b in budgets):
            raise ValueError("Constraint budgets epsilon_r must be in [0, 1]")
        if dual_lr < 0:
            raise ValueError("dual_lr must be >= 0")
        self.lambdas = np.asarray(initial_duals, dtype=float).copy()
        self.budgets = np.asarray(budgets, dtype=float).copy()
        self.dual_lr = float(dual_lr)
        self.max_dual = float(max_dual)
        self.frozen = bool(frozen)
        self.episode_count = 0
        self.history: list[DualUpdateRecord] = []

    def freeze(self) -> None:
        self.frozen = True

    def update(
        self,
        episode_avg_violations: np.ndarray | tuple[float, float, float] | list[float],
        *,
        episode_mean_base_cost: float = 0.0,
        episode_mean_reward: float = 0.0,
    ) -> np.ndarray:
        """Apply projected gradient ascent on dual variables (training episodes ONLY)."""
        if self.frozen:
            raise RuntimeError("Dual variables are frozen; updates are forbidden during validation/test")
        gbar = np.asarray(episode_avg_violations, dtype=float)
        if gbar.shape != (3,):
            raise ValueError(f"Expected 3 violation rates (TTFT, TPOT, E2E), got shape {gbar.shape}")
        before = self.lambdas.copy()
        updated = np.clip(before + self.dual_lr * (gbar - self.budgets), 0.0, self.max_dual)
        self.lambdas = updated
        self.episode_count += 1
        self.history.append(
            DualUpdateRecord(
                episode=self.episode_count,
                gbar_ttft=float(gbar[0]),
                gbar_tpot=float(gbar[1]),
                gbar_e2e=float(gbar[2]),
                lambda_before=before.tolist(),
                lambda_after=updated.tolist(),
                episode_mean_base_cost=float(episode_mean_base_cost),
                episode_mean_reward=float(episode_mean_reward),
            )
        )
        return self.lambdas.copy()

    def save_trace(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            for rec in self.history:
                f.write(json.dumps(asdict(rec), sort_keys=True) + "\n")


class PacesEnv(gym.Env if gym is not None else object):
    """Finite-horizon PACES CMDP environment with hard action masks and live queue tracking."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        store: ProfileStore,
        traces: list[Request],
        seed: int = 17,
        slo: tuple[float, float, float] = (2000.0, 150.0, 15000.0),
        weights: tuple[float, float, float] = (1.0, 0.25, 0.02),
        normalizers: tuple[float, float, float] = (15000.0, 1e7, 1.0),
        dual: tuple[float, float, float] = (0.5, 0.5, 0.5),
        *,
        budgets: tuple[float, float, float] = (0.05, 0.05, 0.05),
        dual_lr: float = 0.01,
        use_dual_updates: bool = True,
        training_mode: bool = True,
        shared_codec_only: bool = False,
        fixed_cut: int | None = None,
        fp16_only: bool = False,
        allow_cloud_fallback: bool = True,
        enforce_quality: bool = True,
        enforce_memory: bool = True,
        account_cloud_input: bool = False,
        simulate_queues: bool = True,
    ):
        if gym is None:
            raise ImportError("pip install -e '.[rl]'")
        if not traces:
            raise ValueError("empty trace")
        self.store = store
        self.traces = sorted(traces, key=lambda r: (r.arrival_time_ms, r.request_id))
        self.seed = int(seed)
        self.actions = store.actions()
        self.model = CostModel(
            store,
            seed=seed,
            account_cloud_input=account_cloud_input,
            enforce_quality=enforce_quality,
            enforce_memory=enforce_memory,
        )
        self.slo = tuple(float(x) for x in slo)
        self.weights = tuple(float(x) for x in weights)
        self.normalizers = tuple(float(x) for x in normalizers)
        self.use_dual_updates = bool(use_dual_updates)
        self.training_mode = bool(training_mode)
        self.dual_controller = PrimalDualController(
            initial_duals=dual,
            budgets=budgets,
            dual_lr=dual_lr,
            frozen=(not training_mode),
        )
        self.shared_codec_only = bool(shared_codec_only)
        self.fixed_cut = fixed_cut
        self.fp16_only = bool(fp16_only)
        self.allow_cloud_fallback = bool(allow_cloud_fallback)
        self.enforce_quality = bool(enforce_quality)
        self.enforce_memory = bool(enforce_memory)
        self.simulate_queues = bool(simulate_queues)

        self.action_space = spaces.Discrete(len(self.actions))
        self.observation_space = spaces.Box(low=0.0, high=5.0, shape=(10,), dtype=np.float32)

        self.idx = 0
        self.last: Action | None = None
        self._edge_free_at = 0.0
        self._cloud_free_at = 0.0
        self._in_flight_completions: list[float] = []
        self._ep_violations: list[tuple[float, float, float]] = []
        self._ep_costs: list[float] = []
        self._ep_rewards: list[float] = []

    @property
    def dual(self) -> np.ndarray:
        return self.dual_controller.lambdas

    def _current_queue_depth(self, t_arr: float) -> float:
        if not self.simulate_queues:
            return 0.0
        self._in_flight_completions = [c for c in self._in_flight_completions if c > t_arr]
        return float(len(self._in_flight_completions))

    def _obs_for_index(self, idx: int) -> np.ndarray:
        req = self.traces[min(idx, len(self.traces) - 1)]
        q_depth = self._current_queue_depth(req.arrival_time_ms)
        obs = req.to_observation(queue_depth=q_depth, last_action=self.last)
        return fixed_observation(obs, queue_depth=q_depth, last_action=self.last)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.model.seed = int(seed)
        self.idx = 0
        self.last = None
        self._edge_free_at = 0.0
        self._cloud_free_at = 0.0
        self._in_flight_completions = []
        self._ep_violations = []
        self._ep_costs = []
        self._ep_rewards = []
        return self._obs_for_index(0), {}

    def action_masks(self) -> np.ndarray:
        req = self.traces[min(self.idx, len(self.traces) - 1)]
        base_mask = self.store.feasible_mask(
            self.actions,
            req.prompt_tokens,
            req.predicted_generation_tokens,
            req.edge_free_mb,
            req.cloud_free_mb,
            enforce_quality=self.enforce_quality,
            enforce_memory=self.enforce_memory,
        )
        mask = np.asarray(base_mask, dtype=bool)
        for i, a in enumerate(self.actions):
            if not mask[i]:
                continue
            if not self.allow_cloud_fallback and a.mode == "cloud":
                mask[i] = False
            if self.fp16_only and not (a.prefill_codec == "fp16" and a.decode_codec == "fp16"):
                mask[i] = False
            if self.shared_codec_only and a.prefill_codec != a.decode_codec:
                mask[i] = False
            if self.fixed_cut is not None and a.mode == "split" and a.cut != self.fixed_cut:
                mask[i] = False
        # Preserve cloud fallback if ablations leave mask empty and fallback is permitted.
        if not mask.any() and self.allow_cloud_fallback:
            for i, a in enumerate(self.actions):
                if a.mode == "cloud" and base_mask[i]:
                    mask[i] = True
                    break
        return mask

    def step(self, action_id):
        req = self.traces[self.idx]
        aid = int(action_id)
        mask = self.action_masks()
        if not mask[aid]:
            raise ValueError(f"masked action {aid} ({self.actions[aid].label()}) cannot be executed")
        action = self.actions[aid]

        t_arr = float(req.arrival_time_ms)
        q_delay_ms = 0.0
        if self.simulate_queues:
            if action.mode == "cloud":
                q_delay_ms = max(0.0, self._cloud_free_at - t_arr)
            elif action.mode == "edge":
                q_delay_ms = max(0.0, self._edge_free_at - t_arr)
            else:
                q_delay_ms = max(0.0, self._edge_free_at - t_arr)

        # Scoring uses actual_generation_tokens; never exposed to observation or mask.
        e = self.model.evaluate(action, req, realized=True, last_action=self.last, queue_delay_ms=q_delay_ms)
        if not e.feasible:
            raise RuntimeError(f"Realized bucket infeasible for action {action.label()} on req {req.request_id}: {e.reason}")

        if self.simulate_queues:
            t_end = t_arr + e.e2e_ms
            if action.mode == "cloud":
                self._cloud_free_at = max(self._cloud_free_at, t_end)
            elif action.mode == "edge":
                self._edge_free_at = max(self._edge_free_at, t_end)
            else:
                self._edge_free_at = max(self._edge_free_at, t_arr + e.ttft_ms)
                self._cloud_free_at = max(self._cloud_free_at, t_end)
            self._in_flight_completions.append(t_end)

        switched = self.last is not None and self.last != action
        cost = compute_base_cost(e.e2e_ms, e.bytes, switched, weights=self.weights, normalizers=self.normalizers)
        viols = slo_violation_indicators(e.ttft_ms, e.tpot_p95_ms, e.e2e_ms, slo=self.slo)
        reward = -cost - float(np.dot(self.dual_controller.lambdas, np.asarray(viols, dtype=float)))

        self._ep_violations.append(viols)
        self._ep_costs.append(cost)
        self._ep_rewards.append(reward)

        self.last = action
        self.idx += 1
        done = self.idx == len(self.traces)

        dual_updated = False
        if done and self.training_mode and self.use_dual_updates:
            gbar = np.mean(np.asarray(self._ep_violations, dtype=float), axis=0)
            self.dual_controller.update(
                gbar,
                episode_mean_base_cost=float(np.mean(self._ep_costs)),
                episode_mean_reward=float(np.mean(self._ep_rewards)),
            )
            dual_updated = True

        obs = self._obs_for_index(self.idx if not done else self.idx - 1)
        info = {
            "violations": list(viols),
            "action": action.label(),
            "cost": float(cost),
            "e2e_ms": float(e.e2e_ms),
            "ttft_ms": float(e.ttft_ms),
            "tpot_ms": e.tpot_ms,
            "bytes": int(e.bytes),
            "lambdas": self.dual_controller.lambdas.tolist(),
            "dual_updated": dual_updated,
            "metric_provenance": e.provenance,
        }
        return obs, float(reward), bool(done), False, info


def evaluate_policy_on_validation(
    policy: Any,
    store: ProfileStore,
    val_trace: list[Request],
    *,
    seed: int = 17,
    slo: tuple[float, float, float] = (2000.0, 150.0, 15000.0),
    weights: tuple[float, float, float] = (1.0, 0.25, 0.02),
    normalizers: tuple[float, float, float] = (15000.0, 1e7, 1.0),
    lambdas: tuple[float, float, float] = (0.5, 0.5, 0.5),
    env_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate a deterministic masked policy on validation trace with frozen duals."""
    kwargs = dict(env_kwargs or {})
    kwargs.update({"training_mode": False, "use_dual_updates": False})
    env = PacesEnv(
        store,
        val_trace,
        seed=seed,
        slo=slo,
        weights=weights,
        normalizers=normalizers,
        dual=lambdas,
        **kwargs,
    )
    obs, _ = env.reset(seed=seed)
    done = False
    costs: list[float] = []
    viols_list: list[list[float]] = []
    slo_ok = 0
    while not done:
        mask = env.action_masks()
        aid, _ = policy.predict(obs, deterministic=True, action_masks=mask)
        obs, _r, done, _trunc, info = env.step(int(aid))
        costs.append(float(info["cost"]))
        viols_list.append(info["violations"])
        if sum(info["violations"]) == 0.0:
            slo_ok += 1
    gbar = np.mean(np.asarray(viols_list, dtype=float), axis=0) if viols_list else np.zeros(3)
    mean_cost = float(np.mean(costs)) if costs else float("inf")
    lagrangian_score = mean_cost + float(np.dot(np.asarray(lambdas, dtype=float), gbar))
    return {
        "val_requests": len(costs),
        "val_mean_base_cost": mean_cost,
        "val_slo_attainment": float(slo_ok / max(1, len(costs))),
        "val_gbar_ttft": float(gbar[0]),
        "val_gbar_tpot": float(gbar[1]),
        "val_gbar_e2e": float(gbar[2]),
        "val_lagrangian_score": float(lagrangian_score),
    }


def train(
    store: ProfileStore,
    trace: list[Request],
    out: str | Path,
    seed: int = 17,
    timesteps: int = 10000,
    *,
    validation_trace: list[Request] | None = None,
    slo: tuple[float, float, float] = (2000.0, 150.0, 15000.0),
    weights: tuple[float, float, float] = (1.0, 0.25, 0.02),
    normalizers: tuple[float, float, float] = (15000.0, 1e7, 1.0),
    budgets: tuple[float, float, float] = (0.05, 0.05, 0.05),
    dual_lr: float = 0.01,
    initial_duals: tuple[float, float, float] = (0.5, 0.5, 0.5),
    use_dual_updates: bool = True,
    learning_rate: float = 3e-4,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
    clip_range: float = 0.2,
    ent_coef: float = 0.01,
    n_steps: int = 128,
    batch_size: int = 64,
    eval_freq: int = 2048,
    env_kwargs: dict[str, Any] | None = None,
):
    """Train MaskablePPO with projected primal-dual updates and validation checkpoint freezing."""
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.callbacks import BaseCallback

    seed_all(seed)
    extra = dict(env_kwargs or {})
    env = PacesEnv(
        store,
        trace,
        seed=seed,
        slo=slo,
        weights=weights,
        normalizers=normalizers,
        dual=initial_duals,
        budgets=budgets,
        dual_lr=dual_lr,
        use_dual_updates=use_dual_updates,
        training_mode=True,
        **extra,
    )

    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    val_history: list[dict[str, Any]] = []
    best_state = {"score": float("inf"), "step": 0, "metrics": None}

    class _ValidationFreezeCallback(BaseCallback):
        def __init__(self):
            super().__init__()

        def _on_step(self) -> bool:
            if validation_trace is None:
                return True
            if self.num_timesteps > 0 and self.num_timesteps % max(1, eval_freq) == 0:
                res = evaluate_policy_on_validation(
                    self.model,
                    store,
                    validation_trace,
                    seed=seed,
                    slo=slo,
                    weights=weights,
                    normalizers=normalizers,
                    lambdas=tuple(env.dual_controller.lambdas.tolist()),
                    env_kwargs=extra,
                )
                res["timestep"] = int(self.num_timesteps)
                res["lambdas"] = env.dual_controller.lambdas.tolist()
                val_history.append(res)
                if res["val_lagrangian_score"] < best_state["score"]:
                    best_state["score"] = res["val_lagrangian_score"]
                    best_state["step"] = int(self.num_timesteps)
                    best_state["metrics"] = res
                    self.model.save(str(out_path))
            return True

    effective_n_steps = max(2, min(int(n_steps), max(2, int(timesteps))))
    effective_batch = max(2, min(int(batch_size), effective_n_steps))

    model = MaskablePPO(
        "MlpPolicy",
        env,
        learning_rate=learning_rate,
        gamma=gamma,
        gae_lambda=gae_lambda,
        clip_range=clip_range,
        ent_coef=ent_coef,
        n_steps=effective_n_steps,
        batch_size=effective_batch,
        seed=seed,
        verbose=0,
    )
    model.learn(total_timesteps=int(timesteps), callback=_ValidationFreezeCallback())

    # Freeze dual variables after training completes.
    env.dual_controller.freeze()

    # If no validation checkpoint was saved yet (or no validation trace given), evaluate/save final.
    if validation_trace is not None:
        final_val = evaluate_policy_on_validation(
            model,
            store,
            validation_trace,
            seed=seed,
            slo=slo,
            weights=weights,
            normalizers=normalizers,
            lambdas=tuple(env.dual_controller.lambdas.tolist()),
            env_kwargs=extra,
        )
        final_val["timestep"] = int(timesteps)
        final_val["lambdas"] = env.dual_controller.lambdas.tolist()
        val_history.append(final_val)
        if best_state["metrics"] is None or final_val["val_lagrangian_score"] < best_state["score"]:
            best_state["score"] = final_val["val_lagrangian_score"]
            best_state["step"] = int(timesteps)
            best_state["metrics"] = final_val
            model.save(str(out_path))
    else:
        model.save(str(out_path))

    dual_trace_path = out_path.with_suffix(".dual_trace.jsonl")
    env.dual_controller.save_trace(dual_trace_path)
    val_hist_path = out_path.with_suffix(".validation.json")
    write_json(val_hist_path, {"validation_history": val_history, "selected_checkpoint": best_state})

    write_json(
        out_path.with_suffix(".manifest.json"),
        {
            "schema_version": "paces.rl-checkpoint.v1",
            "seed": seed,
            "timesteps": int(timesteps),
            "use_dual_updates": use_dual_updates,
            "dual_lr": dual_lr,
            "budgets": list(budgets),
            "final_frozen_lambdas": env.dual_controller.lambdas.tolist(),
            "episodes_completed": env.dual_controller.episode_count,
            "selected_step": best_state["step"],
            "selected_validation_metrics": best_state["metrics"],
            "dual_trace_file": dual_trace_path.name,
            "validation_history_file": val_hist_path.name,
            "profile_provenance": store.provenance,
            "training_trace_size": len(trace),
            "validation_trace_size": len(validation_trace) if validation_trace is not None else 0,
            "theoretical_caveat": "Finite-horizon CMDP existence does not prove neural PPO global convergence.",
            "status": "FROZEN_ON_VALIDATION_READY_FOR_HELDOUT_TEST"
            if validation_trace is not None
            else "TRAINED_ONLY_NO_VALIDATION_SELECTION",
        },
    )
    return model


def train_multi_seed(
    store: ProfileStore,
    train_trace: list[Request],
    out_dir: str | Path,
    seeds: tuple[int, ...] = (17, 29, 43),
    timesteps: int = 10000,
    validation_trace: list[Request] | None = None,
    **kwargs,
) -> list[Path]:
    """Train and freeze independent MaskablePPO checkpoints across multiple seeds."""
    base = Path(out_dir)
    base.mkdir(parents=True, exist_ok=True)
    checkpoints: list[Path] = []
    for s in seeds:
        ckpt = base / f"paces_seed{int(s)}.zip"
        train(
            store,
            train_trace,
            ckpt,
            seed=int(s),
            timesteps=timesteps,
            validation_trace=validation_trace,
            **kwargs,
        )
        checkpoints.append(ckpt)
    return checkpoints
