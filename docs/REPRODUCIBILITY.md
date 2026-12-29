# Reproducing the reported profile-driven evaluation

## Scope

The manuscript's controlled numerical comparison evaluates 36 deterministic combinations of bandwidth, RTT, and cloud admission delay under five policies:

1. Cloud-only
2. Edge-only
3. Static FP16 split
4. Static INT8 split
5. Restricted greedy

The workload uses a fixed cut of `k = 8`, a 128-token prompt, and 32 generated tokens. All numerical inputs are stored in `configs/paper_profile_grid.json`.

This experiment is profile-driven. It evaluates the equations and configured profiles reported in the paper; it does not execute Qwen weights, collect hardware timings, or emulate a physical WAN.

## Run

From the repository root:

```bash
python scripts/reproduce_profile_grid.py
```

Optional arguments:

```bash
python scripts/reproduce_profile_grid.py \
  --config configs/paper_profile_grid.json \
  --out-dir results/profile_grid
```

## Outputs

- `scenario_results.csv`: one row for each scenario and policy (180 rows total).
- `summary.json`: nearest-rank p95 values, mean E2E latency, mean boundary payload, SLO attainment, violation counts, and restricted-greedy action counts.
- `run_metadata.json`: configuration hash and explicit provenance information.

## Accounting

For split execution, with bandwidth `W` in Mbps, RTT `R` in ms, prefill payload `b_p`, decode payload `b_d`, and 4-byte return token accounting:

```text
TTFT = Q/4 + C_p + R + 0.008 (b_p + 4) / W
TPOT = C_d + R + 0.008 (b_d + 4) / W
E2E  = TTFT + 31 TPOT
B_tx = b_p + 31 b_d + 128
```

Cloud-only adds the full cloud admission delay to prefill and has no internal boundary traffic. Edge-only has no cloud admission delay or internal boundary traffic. The restricted-greedy policy minimizes:

```text
E2E / 15000 + 0.25 B_tx / 10000000
```

over cloud-only, edge-only, FP16 split, and INT8 split actions. INT4 is excluded in this controlled comparison.

The SLO thresholds are 2000 ms TTFT, 150 ms TPOT, and 15000 ms E2E. A request satisfies the joint SLO only when all three thresholds are met.

## Numerical checks

The test suite checks the manuscript's reported rounded values, including:

- Cloud-only: 3042 ms TTFT p95, 25.0 ms TPOT p95, 3817 ms E2E p95, 66.7% SLO.
- Edge-only: 180 ms TTFT p95, 170.0 ms TPOT p95, 5450 ms E2E p95, 0% SLO.
- Static FP16 split: 1464 ms TTFT p95, 135.1 ms TPOT p95, 5213 ms E2E p95, 492.6 kB/request, 100% SLO.
- Static INT8 split: 1172 ms TTFT p95, 135.7 ms TPOT p95, 5126 ms E2E p95, 261.8 kB/request, 100% SLO.
- Restricted greedy: 3042 ms TTFT p95, 73.7 ms TPOT p95, 3817 ms E2E p95, 72.7 kB/request, 88.9% SLO.

Small differences in the displayed manuscript values are due to rounding. The generated CSV and JSON retain full floating-point precision.
