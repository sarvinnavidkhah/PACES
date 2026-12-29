# PACES Experimental Protocol

This protocol describes the optional model-based experiments that extend the deterministic profile-driven evaluation reported in the manuscript. Complete the stages in order and preserve the evidence and provenance requirements below.

## 1. Research questions

- RQ1: Under which edge/cloud compute and link conditions does splitting outperform cloud-only and edge-only execution?
- RQ2: How do FP16, INT8 and INT4 boundary representations trade payload size and codec overhead against output quality and latency?
- RQ3: Does phase-specific prefill/decode compression outperform a single fixed codec?
- RQ4: Does adaptive scheduling improve latency/communication/SLO trade-offs over static and non-learning policies?
- RQ5: Under which conditions does PPO add value beyond exact finite-action greedy selection?

## 2. Models and platform

- Smoke model: `Qwen/Qwen2.5-0.5B-Instruct`.
- Primary model candidate: `Qwen/Qwen2.5-1.5B-Instruct`.
- Freeze immutable model and tokenizer commit hashes before final runs.
- Kaggle GPU is a single host. CPU prefix + GPU suffix is a heterogeneous-device execution experiment with emulated network, not a physical edge/cloud testbed.
- Record actual GPU SKU, CPU, RAM, PyTorch, CUDA, driver, Transformers and Python.

## 3. Factors and candidate levels

| Factor | Pilot | Main study candidates |
|---|---|---|
| Split cut | one safe cut, e.g. 4 | 4, 8, 12, 16, 20, 24, filtered by layer count/memory |
| Prefill codec | FP16 | FP16, INT8, INT4 |
| Decode codec | FP16 | FP16, INT8, INT4 |
| Bandwidth | 50 Mbps | 5, 20, 50, 100 Mbps |
| RTT | 40 ms | 10, 40, 100 ms |
| Jitter | 0 ms | 0, 5 ms |
| Prompt tokens | 128 | 128, 512, 2048 if feasible |
| Output tokens | 8 | 32, 128 if feasible |
| Seed | 17 | 17, 29, 43 (plus more if budget allows) |
| Load | one request | calibrated arrival/load levels only after queue simulator passes |

This is a staged design, not a requirement to run the full Cartesian product. Pre-register which cells are run and report omissions. Never silently drop difficult cells.

## 4. Execution stages

### Stage A — environment and correctness
- Capture environment fingerprint.
- Run CPU tests.
- Run tiny random Qwen integration.
- Run pretrained 0.5B cloud-only.
- Run same-GPU split with FP16 and deterministic token identity.
- Run CPU-prefix/GPU-suffix split and inspect KV cache, tensor shapes and serialized bytes.

### Stage B — profiling
- Warm up separately from timed runs.
- Profile cloud, edge and candidate cuts.
- Measure prefill and decode separately.
- Record raw timing samples, not only averages.
- Use explicit GPU synchronization.
- Measure codec and staging overhead.
- Save per-layer and whole-request profiles.

### Stage C — quality calibration
- Freeze disjoint calibration/validation/test sample manifests.
- Compare each codec and phase on identical token sequences.
- Use validation only to create the quality mask.
- Freeze gate version and thresholds before test.

### Stage D — baselines and scheduling
- Implement all self-contained controls.
- Audit literature baseline fidelity.
- Implement joint greedy before PPO.
- Add discrete-event queue model if load/queue/goodput claims remain.
- Implement projected-dual PPO after environment and masks are stable.

### Stage E — held-out evaluation
- Freeze code, config, model revision, split manifest and checkpoint.
- Run paired methods on same held-out request IDs.
- Record failures and timeouts.
- Run at least three seeds where feasible.
- Do not use held-out results to tune anything.

## 5. Metrics

### Primary
- TTFT (ms): request admission through first generated token, clearly define included link transaction.
- TPOT (ms/token): mean or distribution over the `G-1` post-first-token decode intervals; N/A if `G=1`.
- E2E latency (ms): TTFT plus all remaining decode intervals, with disjoint components.
- Total transmitted bytes: actual serialized activation plus return/framing payloads.
- SLO violation rates for TTFT, TPOT and E2E.
- Request failure/OOM/infeasibility rate.

### Secondary
- Codec encode/decode time.
- Compression ratio based on full serialized byte count.
- CPU RSS, GPU peak allocated/reserved memory.
- Action/cut/codec distribution.
- Scheduler decision overhead.
- Profile prediction error.
- Benchmark quality: continuation NLL and task accuracy with protocol/sample counts.

### Do not report without additional instrumentation
- Energy in joules or energy per token without calibrated power measurement.
- Physical WAN performance from emulator.
- Multi-user throughput/goodput from sequential single-request evaluation.
- Tail latency from too few samples.

## 6. Statistics

- Use paired comparisons by request ID and seed.
- Report mean, median, p95 and p99 where sample count supports it.
- Compute paired bootstrap 95% confidence intervals for differences/ratios.
- Use an appropriate paired significance test as secondary evidence; correct for multiple comparisons.
- Report exact `n`, seed count, exclusions, missing cells and failed requests.
- Preserve raw records and the bootstrap RNG seed.

## 7. Ablations

Minimum:
1. Full PACES.
2. No adaptive placement (fixed cut).
3. No phase-specific codec (same codec in prefill/decode).
4. No compression (FP16 only).
5. No RL (joint greedy).
6. No quality mask (diagnostic only; not a deployable method).
7. No configuration-churn penalty.
8. No dual updates (fixed penalty), clearly distinguished from full constrained method.

## 8. Output artifacts

Every experiment must produce:
- config snapshot;
- run manifest;
- raw per-request file;
- summary JSON;
- failures JSONL;
- environment fingerprint;
- model/tokenizer revision manifest;
- source/config hashes;
- statistical report;
- figure/table source data.

All figures and LaTeX table values must be generated from these files.
