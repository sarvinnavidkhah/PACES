# PACES

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25745256.svg)](https://doi.org/10.5281/zenodo.25745256)

**PACES — Phase-Aware Compression and Execution Scheduling** is a research framework for collaborative large-language-model inference across heterogeneous edge and cloud resources.

This repository accompanies the manuscript:

> *Communication-Efficient and Resource-Aware Collaborative Large Language Model Inference across Heterogeneous Edge--Cloud Systems*

## Repository scope

The repository contains:

- a request-level execution and scheduling model for cloud-only, edge-only, and contiguous edge--cloud split execution;
- phase-specific FP16, INT8, and INT4 activation codecs with serialized-byte accounting;
- network emulation, resource profiles, feasibility and quality gates;
- Qwen2.5 split-inference and profiling components;
- baseline schedulers, a finite-horizon comparator, and constrained MaskablePPO components;
- experiment orchestration, statistical analysis, tests, and manuscript-output utilities;
- a dedicated reproduction program for the deterministic 36-scenario profile-driven comparison reported in the paper.

**Important distinction:** the five-policy, 36-scenario comparison reported in the paper is a deterministic calculation from the declared compute, payload, network, and admission-delay profiles. It is not a measurement of a live pretrained model and is not a physical edge--cloud WAN experiment. The optional Qwen profiling, quality-evaluation, and policy-training pipeline is separate from that reported profile-driven result.

## Quick start

Python 3.10–3.13 is supported.

```bash
python -m pip install -e ".[test]"
python -m pytest -q
```

To regenerate the paper's deterministic profile-driven results:

```bash
python scripts/reproduce_profile_grid.py
```

The command writes:

- `results/profile_grid/scenario_results.csv` — all 36 scenarios × five policies;
- `results/profile_grid/summary.json` — nearest-rank p95 latency, mean payload, SLO attainment, violations, and action counts;
- `results/profile_grid/run_metadata.json` — configuration hash and provenance statement.

The scenario parameters and model are declared in `configs/paper_profile_grid.json`. No network access or pretrained model download is required for this reproduction.

## Optional model-based experiments

Install the model and reinforcement-learning extras as needed:

```bash
python -m pip install -e ".[llm,rl]"
```

The Qwen2.5 runtime, profiling, quality evaluation, and experiment pipeline can be run through the `paces` CLI or the scripts under `scripts/`. For a Kaggle GPU workflow, see [`docs/KAGGLE_RUNBOOK.md`](docs/KAGGLE_RUNBOOK.md).

Before running model-based experiments, freeze immutable model and tokenizer revisions, record the hardware/software fingerprint, complete the correctness gates, and use disjoint calibration, validation, and held-out test data. The default model revision `main` in the example configuration is a placeholder and must be replaced with a resolved commit for a final experiment.

## Main package layout

```text
.
├── configs/
│   ├── paper_profile_grid.json
│   ├── kaggle.yaml
│   ├── baseline_fidelity.csv
│   └── research_decisions.json
├── docs/
├── notebooks/
├── results/
│   └── profile_grid/
├── scripts/
├── src/paces/
└── tests/
```

## Reproducibility and interpretation

- The paper's controlled comparison uses one cut (`k = 8`), prompt length `P = 128`, and generated length `G = 32`.
- The network grid spans 5, 20, 50, and 100 Mbps; RTT values of 10, 40, and 100 ms; and cloud admission delays of 0, 1000, and 3000 ms.
- The restricted-greedy comparator evaluates cloud-only, edge-only, FP16 split, and INT8 split actions. INT4 is excluded by the configured quality mask.
- The exact serialized payload sizes, compute profiles, SLO thresholds, and cost weights are stored in `configs/paper_profile_grid.json`.
- Literature-inspired baselines are explicitly marked as adaptations where they do not reproduce the original multi-node systems.

See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md), [`docs/KNOWN_LIMITATIONS.md`](docs/KNOWN_LIMITATIONS.md), and [`configs/baseline_fidelity.csv`](configs/baseline_fidelity.csv) before interpreting results.

## Citation

Cite [PACES v1.0.0](https://doi.org/10.5281/zenodo.25745256) for this release. The [concept DOI](https://doi.org/10.5281/zenodo.25745255) covers all versions of the [GitHub repository](https://github.com/sarvinnavidkhah/PACES).

See [CITATION.cff](CITATION.cff) for the software citation. Sarvin Navidkhah wrote the implementation.

## License

The software is distributed under the [MIT License](LICENSE).
