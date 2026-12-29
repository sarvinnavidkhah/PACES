# Known limitations and evidence boundaries

## Reported numerical evaluation

The five-policy comparison in the manuscript is a deterministic, profile-driven 36-scenario calculation. The repository reproduces it from the manuscript's declared compute profiles, serialized payload sizes, network grid, admission delays, and SLO thresholds. These values must not be described as measurements from a live pretrained model.

## Model-based execution

The repository includes Qwen2.5 split-inference, profiling, codec, quality-evaluation, and experiment-orchestration components. The existence of these components does not establish that the full pretrained-model experiment matrix has been run. Before reporting such results, execute and archive the relevant correctness gates, model revisions, hardware fingerprints, quality splits, raw measurements, and held-out evaluation.

## Network and deployment

The network model is application-level emulation. A single-host CPU/GPU experiment is not a physical multi-host edge--cloud or WAN testbed. Physical deployment claims require a real multi-host testbed and independently recorded measurements.

## Baselines

The literature-inspired EdgeShard, Mix-or-Split, SLICE, and DRL-compression comparators are adaptations to the available single-host, two-tier action space. They must not be described as author-faithful reproductions unless the original algorithms and assumptions are independently reproduced and verified.

## Reinforcement learning

The finite-horizon CMDP existence result is not a convergence guarantee for neural MaskablePPO. Any PPO performance claim requires training records, frozen validation-selected checkpoints, multiple seeds, and paired held-out evaluation. The 36-scenario profile-grid results are not trained-PPO results.

## Energy and throughput

Do not claim energy savings without calibrated power telemetry. Do not claim multi-user serving throughput or goodput from sequential single-request measurements.
