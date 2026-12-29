import csv
from pathlib import Path
import pytest

from paces.actions import Action
from paces.baselines import (
    FiniteHorizonDPScheduler,
    NoFeasibleActionError,
    build_scheduler,
)
from paces.cost import CostModel
from paces.profiles import ProfileStore, Request

ROOT = Path(__file__).resolve().parents[1]
TOY = ROOT / "configs" / "toy_PROFILE_NOT_RESULTS.json"
FIDELITY_CSV = ROOT / "configs" / "baseline_fidelity.csv"


def test_observation_isolation_rejects_raw_request():
    store = ProfileStore(TOY, allow_synthetic=True)
    cost = CostModel(store)
    req = Request(0, 128, 32, 128, 50.0, 20.0)
    sched = build_scheduler("joint_greedy")
    # Passing raw Request directly MUST raise TypeError to prevent actual_generation_tokens leakage
    with pytest.raises(TypeError, match="RequestObservation"):
        sched.select_plan(req, store.actions(), cost)


def test_cloud_and_edge_controls():
    store = ProfileStore(TOY, allow_synthetic=True)
    cost = CostModel(store)
    obs = Request(0, 128, 32, 32, 50.0, 20.0).to_observation()
    p_cloud = build_scheduler("cloud_only").select_plan(obs, store.actions(), cost)
    p_edge = build_scheduler("edge_only").select_plan(obs, store.actions(), cost)
    assert p_cloud.mode == "cloud" and p_cloud.controller_overhead_ms >= 0.0
    assert p_edge.mode == "edge"

    tight_obs = Request(1, 128, 32, 32, 50.0, 20.0, edge_free_mb=100.0).to_observation()
    with pytest.raises(NoFeasibleActionError):
        build_scheduler("edge_only").select_plan(tight_obs, store.actions(), cost)


def test_static_split_and_fallback():
    store = ProfileStore(TOY, allow_synthetic=True)
    cost = CostModel(store)
    obs = Request(0, 128, 32, 32, 50.0, 20.0).to_observation()
    plan = build_scheduler("static_split_fp16", fixed_cut=8).select_plan(obs, store.actions(), cost)
    assert plan.mode == "split" and plan.cut == 8 and plan.prefill_codec == "fp16" and not plan.used_fallback

    # When edge memory blocks static cut 8 (needs 2500 MB), cloud fallback activates cleanly
    tight = Request(1, 128, 32, 32, 50.0, 20.0, edge_free_mb=500.0).to_observation()
    fb_plan = build_scheduler("static_split_fp16", fixed_cut=8).select_plan(tight, store.actions(), cost)
    assert fb_plan.mode == "cloud" and fb_plan.used_fallback


def test_adapted_literature_baselines():
    store = ProfileStore(TOY, allow_synthetic=True)
    cost = CostModel(store)
    obs = Request(0, 128, 32, 32, 50.0, 20.0).to_observation()

    es = build_scheduler("edgeshard_adapted")
    ms = build_scheduler("mix_or_split_adapted")
    sl = build_scheduler("slice_adapted", fixed_cut=8)
    assert "adapted" in es.fidelity_status
    assert "adapted" in ms.fidelity_status
    assert "adapted" in sl.fidelity_status

    for sched in (es, ms, sl):
        plan = sched.select_plan(obs, store.actions(), cost)
        assert plan.prefill_codec == "fp16" and plan.decode_codec == "fp16"


def test_joint_greedy_and_dp():
    store = ProfileStore(TOY, allow_synthetic=True)
    cost = CostModel(store)
    obs_list = [
        Request(0, 128, 32, 32, 100.0, 10.0).to_observation(),
        Request(1, 128, 32, 32, 5.0, 100.0).to_observation(),
        Request(2, 128, 32, 32, 50.0, 20.0).to_observation(),
    ]
    jg = build_scheduler("joint_greedy")
    for obs in obs_list:
        plan = jg.select_plan(obs, store.actions(), cost)
        # int4/int4 has valid_quality=False in TOY so must NEVER be selected
        assert not (plan.prefill_codec == "int4" and plan.decode_codec == "int4")

    dp = FiniteHorizonDPScheduler()
    path = dp.solve_offline_horizon_diagnostic(obs_list, store.actions(), cost)
    assert len(path) == 3
    assert all(isinstance(a, Action) for a in path)


def test_random_feasible_respects_mask():
    store = ProfileStore(TOY, allow_synthetic=True)
    cost = CostModel(store)
    obs = Request(0, 128, 32, 32, 50.0, 20.0).to_observation()
    r1 = build_scheduler("random_feasible", seed=17)
    r2 = build_scheduler("random_feasible", seed=17)
    for _ in range(15):
        p1 = r1.select_plan(obs, store.actions(), cost)
        p2 = r2.select_plan(obs, store.actions(), cost)
        assert p1.to_action() == p2.to_action()
        assert not (p1.prefill_codec == "int4" and p1.decode_codec == "int4")


def test_ablation_variants():
    store = ProfileStore(TOY, allow_synthetic=True)
    cost = CostModel(store)
    obs = Request(0, 128, 32, 32, 50.0, 20.0).to_observation()
    for name in (
        "ablation_no_phase_codec",
        "ablation_fixed_cut",
        "ablation_fp16_only",
        "ablation_no_cloud_fallback",
        "ablation_no_switch_penalty",
    ):
        plan = build_scheduler(name, fixed_cut=8).select_plan(obs, store.actions(), cost)
        if name == "ablation_fp16_only":
            assert plan.prefill_codec == "fp16" and plan.decode_codec == "fp16"
        if name == "ablation_no_cloud_fallback":
            assert plan.mode != "cloud"
        if name == "ablation_no_phase_codec":
            assert plan.prefill_codec == plan.decode_codec


def test_baseline_fidelity_csv_integrity():
    assert FIDELITY_CSV.is_file()
    rows = list(csv.DictReader(FIDELITY_CSV.open("r", encoding="utf-8")))
    ids = {r["baseline_id"] for r in rows}
    required = {
        "cloud_only",
        "edge_only",
        "static_split_fp16",
        "edgeshard_adapted",
        "mix_or_split_adapted",
        "slice_adapted",
        "joint_greedy",
        "random_feasible",
        "paces_maskable_ppo",
    }
    assert required.issubset(ids)
    # Adapted literature methods must NEVER be falsely labeled exact_reproduction
    for r in rows:
        if r["baseline_id"] in ("edgeshard_adapted", "mix_or_split_adapted", "slice_adapted"):
            assert "adapted" in r["fidelity_status"].lower()
            assert r["doi"].startswith("10.")
