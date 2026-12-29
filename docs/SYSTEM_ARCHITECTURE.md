# PACES System Architecture and Module Contracts

## 1. Logical architecture

```text
Request / Workload Trace
        |
        v
Telemetry Normalizer ----> Model/Hardware Profile Store
        |                              |
        v                              v
Feasibility Filter <--------- Quality + Memory Gates
        |
        v
Scheduler / Policy
  | Cloud | Edge | Static | Adapted Baselines | Joint Greedy | PPO |
        |
        v
Execution Plan
  | placement | cut | prefill codec | decode codec |
        |
        v
Qwen Split Inference Runtime
  | Edge prefix | Boundary serializer | Cloud suffix |
  | Prefill | KV cache | Decode loop |
        |
        v
Measurements + Network Emulator
        |
        v
Raw Request Records --> Statistical Analysis --> LaTeX Tables/Figures
```

The architecture separates model execution, network emulation, policy selection and result analysis. A scheduler must not execute model internals directly; it returns a validated `ExecutionPlan`.

## 2. Required module responsibilities

| Module | Responsibility | Must not do |
|---|---|---|
| `qwen_split.py` | Load Qwen, split decoder blocks, prefill/decode, preserve KV cache | Hide network delay inside wall-clock measurements |
| `codecs.py` | Serialize/deserialize boundary tensors and report exact bytes | Report theoretical bit-rate as actual bytes |
| `network.py` | Emulate link latency/throughput/jitter/queue | Claim physical WAN measurements |
| `profiling.py` | Measure layer/phase execution, codec and memory | Mix synthetic and measured profile provenance |
| `profiles.py` | Store immutable measurements and workload traces | Interpolate missing cells silently |
| `actions.py` | Enumerate valid action configurations | Expose invalid actions to policy |
| `cost.py` | Evaluate cost and non-RL baselines | Read future/hidden request fields |
| `rl.py` | Environment, masks, policy training and dual variables | Tune on held-out test |
| `quality.py` | Quality constraints and gate logic | Use test data to construct validation masks |
| `evaluate.py` | Per-request outcomes and summaries | Discard failed requests |
| `scripts/` | Data preparation, quality evaluation, statistics, exports | Manually edit result values |

## 3. Core interfaces (target contracts)

Use dataclasses or typed Pydantic models. Exact implementation may differ, but semantics must remain stable.

### `RequestObservation`
Only fields observable at decision time:
- request ID;
- arrival time and current queue summary;
- prompt token count;
- predicted generation length;
- bandwidth, RTT, jitter and loss estimates;
- free edge/cloud memory;
- current resource utilization;
- previous action/configuration.

Must not include actual generation length, future link state, answer labels, test metrics or future arrivals.

### `ExecutionPlan`
- `mode`: `cloud`, `edge`, or `split`;
- `cut`: integer only for split;
- `prefill_codec`: `fp16`, `int8`, `int4`;
- `decode_codec`: `fp16`, `int8`, `int4`;
- `fallback`: explicit fallback identifier;
- `profile_id`;
- `quality_gate_version`.

### `EncodedActivation`
- `payload: bytes`;
- `shape`;
- `source_dtype`;
- `codec`;
- `scale_metadata`;
- `payload_nbytes`;
- `encode_ms`;
- checksum / schema version.

`payload_nbytes` must equal `len(payload)` or an exactly documented transport-framing count. Unit tests must assert this.

### `LatencyBreakdown`
All components in milliseconds, non-negative and disjoint:
- admission;
- queue;
- edge compute;
- cloud compute;
- codec encode;
- codec decode;
- staging;
- link propagation;
- link serialization;
- sampling;
- reconfiguration.

The aggregator must identify which fields are measured and which are emulated. Do not sum overlapping wall-clock intervals.

### `ProfileKey`
Must include model repo, immutable revision, tokenizer revision, model dtype, activation codecs, hardware fingerprint, software stack, prompt bucket, generation bucket, cut and measurement version.

## 4. Qwen execution contract

- Read `num_hidden_layers`, hidden size, attention heads, KV heads and rope configuration from model config.
- Do not hard-code 28 layers or assume model family internals without checking the loaded architecture.
- Prefix layers `[0,k)` execute on edge; suffix layers `[k,L)` execute on cloud.
- The hidden state at the boundary is serialized once per boundary transaction.
- The KV cache for each block remains on the device where that block executes.
- For decode, the newest token is processed through prefix KV, boundary hidden state crosses to suffix, suffix KV advances, and logits are sampled.
- Cache positions, attention masks, RoPE positions and `past_key_values` length must advance consistently.
- Force deterministic decoding in correctness tests (greedy, no sampling, fixed max token count).
- Same-device split equivalence is a blocking test before heterogeneous CPU/GPU measurements.
- Use explicit `torch.cuda.synchronize()` around GPU timing boundaries.
- Measure CPU wall time with `time.perf_counter_ns()` or equivalent.
- Report model loading time separately from request latency.

## 5. Network boundary contract

The emulator operates at the application transaction level. For payload `B` bytes, bandwidth `W` bits/s, RTT `R` ms:
`T = R + 1000 * 8*B/W + jitter + queue_delay` if `W` is bits/s and time is seconds; implementation must use one consistent unit conversion.

The code must not accidentally use Mbps as bps. Add unit tests for known cases. If activation and return payload both cross, include both. If the response is only an acknowledgement or token ID, count the actual serialized return bytes, not the hidden state twice.

## 6. Profiler and profile calibration

A complete profiler measures:
- per-layer prefill time;
- per-layer decode time across context-length buckets;
- boundary activation shape and bytes;
- CPU/GPU staging;
- codec encode/decode;
- peak allocated/reserved GPU memory;
- process RSS;
- model weight placement and memory headroom.

Build predicted prefix/suffix time by summing per-layer profiles plus non-layer overhead. Validate predictions against separately measured complete split requests. Report absolute error, relative error and confidence intervals on held-out prompt lengths/cuts. Do not use the same samples to fit and report calibration accuracy.

## 7. Workload and queue simulator

If retaining claims about offered load, queueing, scheduling or goodput, implement discrete-event simulation:
- arrival process with explicit timestamp units;
- per-device compute queues;
- service times from measured profiles;
- network transaction events;
- per-request TTFT and completion;
- token-level scheduling if TPOT fairness is claimed;
- queue discipline (FCFS or explicitly proposed policy);
- batching policy if any;
- dropped/expired requests;
- simulated clock and random streams.

Validate on deterministic toy cases with analytically known completion times. If not implemented, remove load-aware/goodput claims from the paper and restrict conclusions to single-request profile-driven outcomes.

## 8. Reproducibility and dependency isolation

Pin the Transformers interface used by `qwen_split.py`; do not casually upgrade it. Record actual Kaggle PyTorch/CUDA versions. Use a compatibility layer only with tests for each supported version. Keep optional RL dependencies isolated from CPU-only tests.
