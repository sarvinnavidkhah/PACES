from pathlib import Path
import pytest

from paces.profiles import ProfileStore, Request, load_public_trace_csv
from paces.simulator import DiscreteEventSimulator, generate_bursty_trace, generate_poisson_trace

TOY = Path(__file__).resolve().parents[1] / "configs" / "toy_PROFILE_NOT_RESULTS.json"


def test_analytical_two_request_cloud_queue():
    """Verify exact closed-form FCFS waiting time, TTFT, E2E, and goodput."""
    store = ProfileStore(TOY, allow_synthetic=True)
    # Cloud row in TOY: ttft_compute_ms=42.0, decode=25.0, G=32 => S = 42 + 31*25 = 817.0 ms
    r0 = Request(0, 128, 32, 32, 100.0, 10.0, arrival_time_ms=0.0)
    r1 = Request(1, 128, 32, 32, 100.0, 10.0, arrival_time_ms=10.0)

    sim = DiscreteEventSimulator(store, network_seed=17)
    df, summary = sim.run([r0, r1], "cloud_only")

    assert len(df) == 2
    assert list(df["status"]) == ["completed", "completed"]
    # Request 0: zero queue, TTFT=42, E2E=817, completion=817
    assert df.loc[0, "cloud_queue_ms"] == pytest.approx(0.0)
    assert df.loc[0, "ttft_ms"] == pytest.approx(42.0)
    assert df.loc[0, "e2e_ms"] == pytest.approx(817.0)
    assert df.loc[0, "completion_time_ms"] == pytest.approx(817.0)
    assert df.loc[0, "queue_depth_at_admission"] == 0

    # Request 1 arrives at t=10 while Request 0 occupies cloud until t=817 -> wait = 807.0 ms
    assert df.loc[1, "queue_depth_at_admission"] == 1
    assert df.loc[1, "cloud_queue_ms"] == pytest.approx(807.0)
    assert df.loc[1, "ttft_ms"] == pytest.approx(807.0 + 42.0)
    assert df.loc[1, "e2e_ms"] == pytest.approx(807.0 + 817.0)
    assert df.loc[1, "completion_time_ms"] == pytest.approx(1634.0)

    # Goodput over observation window T_w = 1.634 s (both meet default SLOs 2000/150/15000)
    assert summary["goodput_rps"] == pytest.approx(2.0 / 1.634, rel=1e-6)
    assert summary["slo_attainment"] == pytest.approx(1.0)


def test_g_equals_1_tpot_is_na():
    """For G=1, TPOT must be None (N/A), never 0.0."""
    prof = {
        "provenance": "SYNTHETIC_TOY_NOT_FOR_PAPER",
        "model_id": "TOY",
        "hidden_size": 64,
        "model_layers": 4,
        "cloud_mem_mb": 10000.0,
        "edge_mem_mb": 10000.0,
        "rows": [
            {
                "mode": "cloud",
                "cut": 0,
                "prefill_codec": "fp16",
                "decode_codec": "fp16",
                "prompt_tokens": 128,
                "generated_tokens": 1,
                "ttft_compute_ms": 20.0,
                "decode_compute_ms_per_token": None,
                "prefill_payload_bytes": 0,
                "decode_payload_bytes_per_token": 0,
                "edge_used_mb": 0.0,
                "cloud_used_mb": 1000.0,
                "valid_quality": True,
                "measured": False,
            }
        ],
    }
    store = ProfileStore(prof, allow_synthetic=True)
    req = Request(0, 128, 1, 1, 50.0, 10.0, arrival_time_ms=0.0)
    sim = DiscreteEventSimulator(store)
    df, summary = sim.run([req], "cloud_only")
    assert df.loc[0, "tpot_ms"] is None or df["tpot_ms"].isna().iloc[0]
    assert df.loc[0, "tpot_p95_ms"] is None or df["tpot_p95_ms"].isna().iloc[0]
    assert df.loc[0, "e2e_ms"] == pytest.approx(20.0)
    assert summary["p95_tpot_ms"] is None


def test_infeasible_and_missing_profile_requests_are_logged_not_dropped():
    store = ProfileStore(TOY, allow_synthetic=True)
    # r0 infeasible on edge_only (edge_free_mb=100 < 8000); r1 has missing actual bucket G=128
    r0 = Request(0, 128, 32, 32, 50.0, 10.0, edge_free_mb=100.0, arrival_time_ms=0.0)
    r1 = Request(1, 128, 32, 128, 50.0, 10.0, arrival_time_ms=500.0)

    sim = DiscreteEventSimulator(store)
    df_edge, sum_edge = sim.run([r0], "edge_only")
    assert len(df_edge) == 1
    assert df_edge.loc[0, "status"] == "infeasible"
    assert sum_edge["requests_failed"] == 1
    assert sum_edge["failure_rate"] == pytest.approx(1.0)

    df_miss, sum_miss = sim.run([r1], "cloud_only")
    assert len(df_miss) == 1
    assert df_miss.loc[0, "status"] == "missing_profile"
    assert sum_miss["requests_failed"] == 1


def test_slice_edf_reorders_urgent_request():
    store = ProfileStore(TOY, allow_synthetic=True)
    # r0 arrives at 0 and keeps servers busy until ~817ms; r1 (longer prompt/pred) and r2 (shorter/urgent) wait in queue
    r0 = Request(0, 128, 32, 32, 100.0, 10.0, arrival_time_ms=0.0)
    r1 = Request(1, 128, 32, 32, 100.0, 10.0, arrival_time_ms=50.0)
    r2 = Request(2, 128, 32, 32, 100.0, 10.0, arrival_time_ms=20.0)
    sim = DiscreteEventSimulator(store)
    df, _ = sim.run([r0, r1, r2], "slice_adapted")
    # r2 arrived earlier than r1 so its deadline slack is strictly tighter -> scheduled before r1
    order = list(df["request_id"])
    assert order.index(2) < order.index(1)


def test_poisson_bursty_and_public_trace_loaders(tmp_path):
    p_tr = generate_poisson_trace([(128, 32)], n_requests=10, arrival_rate_rps=2.0, seed=17)
    b_tr = generate_bursty_trace([(128, 32)], n_requests=10, seed=29)
    assert len(p_tr) == 10 and len(b_tr) == 10
    assert all(p_tr[i].arrival_time_ms <= p_tr[i + 1].arrival_time_ms for i in range(9))

    # Mock BurstGPT-style CSV
    csv_p = tmp_path / "burstgpt_sample.csv"
    csv_p.write_text(
        "Timestamp,Request tokens,Response tokens\n0.0,120,30\n0.5,500,125\n1.2,130,35\n",
        encoding="utf-8",
    )
    pub = load_public_trace_csv(csv_p, prompt_buckets=(128, 512), generation_buckets=(32, 128))
    assert len(pub) == 3
    assert all(r.provenance == "PUBLIC_TRACE" for r in pub)
    # Request 1 cannot see its own actual=128; causal predictor uses history [32] -> predicts 32!
    assert pub[1].actual_generation_tokens == 128
    assert pub[1].predicted_generation_tokens == 32
