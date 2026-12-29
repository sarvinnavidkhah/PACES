import pathlib
import numpy as np
import pytest

from paces.profiles import ProfileStore, make_trace
from paces.rl import PacesEnv, PrimalDualController, train

TOY = pathlib.Path(__file__).resolve().parents[1] / "configs" / "toy_PROFILE_NOT_RESULTS.json"


def test_primal_dual_controller_projected_update_and_freeze(tmp_path):
    ctrl = PrimalDualController(initial_duals=(0.5, 0.1, 0.0), budgets=(0.05, 0.05, 0.05), dual_lr=0.1)
    # Episode violation rates: TTFT=0.25 (>0.05 -> increase), TPOT=0.0 (<0.05 -> decrease), E2E=0.0 (clamped at 0)
    lam = ctrl.update((0.25, 0.0, 0.0), episode_mean_base_cost=0.4, episode_mean_reward=-0.5)
    assert lam[0] == pytest.approx(0.5 + 0.1 * (0.25 - 0.05))
    assert lam[1] == pytest.approx(0.1 + 0.1 * (0.0 - 0.05))
    assert lam[2] == pytest.approx(0.0)
    assert ctrl.episode_count == 1

    trace_path = tmp_path / "dual_trace.jsonl"
    ctrl.save_trace(trace_path)
    assert trace_path.is_file() and "gbar_ttft" in trace_path.read_text(encoding="utf-8")

    # Freezing MUST refuse any subsequent update (validation/test leakage guard)
    ctrl.freeze()
    with pytest.raises(RuntimeError, match="frozen"):
        ctrl.update((0.5, 0.5, 0.5))


def test_rl_env_mask_queue_and_dual_update():
    pytest.importorskip("gymnasium")
    store = ProfileStore(TOY, allow_synthetic=True)
    trace = make_trace(n=4, seed=17, arrival_rate_rps=5.0)
    env = PacesEnv(store, trace, dual=(0.5, 0.5, 0.5), budgets=(0.05, 0.05, 0.05), dual_lr=0.1, training_mode=True)
    obs, _ = env.reset(seed=17)
    assert obs.shape == (10,)
    masks = env.action_masks()
    assert masks.any() and not masks.all()

    # Executing a masked-out action MUST raise ValueError
    masked_idx = next(i for i, v in enumerate(masks) if not v)
    with pytest.raises(ValueError, match="masked"):
        env.step(masked_idx)

    # Run full episode with feasible actions; dual update must trigger ONLY on episode end
    done = False
    steps = 0
    while not done:
        m = env.action_masks()
        aid = next(i for i, v in enumerate(m) if v)
        obs, reward, done, truncated, info = env.step(aid)
        steps += 1
        assert obs.shape == (10,) and isinstance(reward, float) and not truncated
        if not done:
            assert info["dual_updated"] is False
        else:
            assert info["dual_updated"] is True
    assert steps == 4
    assert env.dual_controller.episode_count == 1

    # Validation mode (`training_mode=False`) MUST NOT update dual multipliers
    val_env = PacesEnv(store, trace, dual=(0.5, 0.5, 0.5), training_mode=False)
    val_env.reset(seed=17)
    done = False
    while not done:
        m = val_env.action_masks()
        aid = next(i for i, v in enumerate(m) if v)
        _, _, done, _, info = val_env.step(aid)
        assert info["dual_updated"] is False
    assert np.allclose(val_env.dual, [0.5, 0.5, 0.5])


def test_maskable_ppo_train_and_validation_freeze(tmp_path):
    pytest.importorskip("gymnasium")
    pytest.importorskip("sb3_contrib")
    store = ProfileStore(TOY, allow_synthetic=True)
    tr = make_trace(n=6, seed=17)
    val = make_trace(n=4, seed=29)
    ckpt = tmp_path / "paces_seed17.zip"
    train(store, tr, ckpt, seed=17, timesteps=32, validation_trace=val, n_steps=8, batch_size=4, eval_freq=16)
    assert ckpt.is_file()
    assert ckpt.with_suffix(".manifest.json").is_file()
    assert ckpt.with_suffix(".dual_trace.jsonl").is_file()
    assert ckpt.with_suffix(".validation.json").is_file()
