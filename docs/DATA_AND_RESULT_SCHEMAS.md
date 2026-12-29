# PACES Data and Result Schemas

All schemas are versioned. Add `schema_version` to every JSON root and preserve raw files. Prefer JSONL/Parquet for request-level data and CSV for reviewable summaries.

## 1. Workload request trace (`paces.request-trace.v1`)

| Field | Type | Visible to policy? | Description |
|---|---|---:|---|
| `request_id` | string | yes | Stable unique ID |
| `arrival_time_ms` | float | yes at/after arrival | Simulated or monotonic arrival time; declare clock |
| `prompt_tokens` | int | yes | Tokenized input length |
| `predicted_generation_tokens` | int | yes | Estimate available before scheduling |
| `actual_generation_tokens` | int | no | Evaluator-only realized length |
| `bandwidth_mbps` | float | yes | Current estimated bandwidth |
| `rtt_ms` | float | yes | Current RTT estimate |
| `jitter_ms` | float | yes | Link jitter estimate |
| `loss_probability` | float | yes | If modeled |
| `offered_load` | float | yes | Defined load measure |
| `edge_free_mb` | float | yes | Current available memory |
| `cloud_free_mb` | float | yes | Current available memory |
| `trace_seed` | int | metadata | RNG seed |
| `split` | enum | metadata | train / validation / test |
| `provenance` | enum | metadata | synthetic, public trace, measured |
| `source_record_id` | string/null | metadata | Original dataset row ID |

**Leakage rule:** the scheduler receives a constructed observation object, never the full trace row. A test must assert `actual_generation_tokens` is absent from the policy observation.

## 2. Profile record (`paces.profile.v1`)

Required metadata:
- `profile_id`, `schema_version`, `provenance`;
- model repository, immutable model commit SHA, tokenizer revision;
- architecture config hash, number of layers, dtype;
- GPU model, CPU model, RAM, driver, CUDA, PyTorch, Transformers;
- source commit hash and config hash;
- measurement timestamp, warm-up count, measured repeat count;
- prompt length, generated length, cut, prefill codec, decode codec;
- memory estimates and feasibility;
- raw timing samples for each component;
- actual payload byte counts and codec metadata;
- profile calibration version.

No profile is considered comparable if model revision, tokenizer, hardware stratum or model-weight dtype differs without an explicit stratified analysis.

## 3. Request result (`paces.request-result.v1`)

One row per request and method:
- identity: `request_id`, `method`, `seed`, `run_id`;
- action: `mode`, `cut`, `prefill_codec`, `decode_codec`;
- request: prompt tokens, predicted output tokens, actual output tokens (kept evaluator-side);
- timing: TTFT, TPOT samples, E2E and component breakdown;
- communication: activation bytes, return bytes, total transmitted bytes, transaction count;
- quality: `quality_gate_version`, `valid_quality`, benchmark outcome if applicable;
- constraints: memory feasible, TTFT/TPOT/E2E violation flags;
- resource: peak CPU RSS, GPU allocated/reserved memory;
- provenance: measured, emulated, profile-driven, synthetic;
- `model_revision`, `config_hash`, `source_hash`.

## 4. Experiment manifest (`paces.run-manifest.v1`)

- run ID and UTC timestamp;
- git commit or source ZIP SHA-256;
- YAML config SHA-256;
- model ID, immutable revision, tokenizer revision;
- Kaggle notebook version and environment fingerprint;
- dataset versions and split manifest hashes;
- seeds and exact commands;
- planned cells, completed cells and failed cells;
- provenance labels and exclusions;
- output file hashes.

## 5. File layout

```text
artifacts/
  manifests/
    run_manifest.json
    model_manifest.json
    split_manifest.json
  environment/
    environment.json
  profiles/
    profile_*.json
  quality/
    calibration.json
    validation.json
    frozen_quality_gate.json
    heldout_test.json
  traces/
    train.jsonl
    validation.jsonl
    test.jsonl
  runs/
    run_id/
      requests.parquet
      summary.json
      failures.jsonl
      stdout.log
      config.yaml
      manifest.json
  checkpoints/
    paces_seed17.zip
  analysis/
    paired_statistics.csv
    tables/
    figures/
```

## 6. Provenance vocabulary

- `SYNTHETIC_TOY_NOT_FOR_PAPER`: software tests only.
- `MEASURED_KAGGLE_CPU_GPU_WITHOUT_EMULATED_LINK`: local device execution measurement on one Kaggle host.
- `APPLICATION_LEVEL_EMULATION`: network, queue or link values produced by emulator.
- `PROFILE_DRIVEN_EMULATED_OUTCOME_NOT_PHYSICAL_REQUEST`: estimated request outcome based on profiles and emulator.
- `PUBLIC_TRACE`: workload records from an identified public dataset.
- `PHYSICAL_TESTBED_MEASURED`: only if actual multi-host devices and network are used and independently documented.

Never merge these provenance categories into one unqualified “measured” label.
