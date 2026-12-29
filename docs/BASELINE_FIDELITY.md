# PACES Baseline Definitions and Fidelity Rules

## 1. Required comparison set

All methods must use the same model revision, tokenizer, prompt set, request trace, resource profiles, quality gate, memory constraints and evaluation seeds unless a baseline's published method explicitly requires a different setup. Any deviation must be reported.

| Baseline ID | Definition | Status expectation |
|---|---|---|
| `cloud_only` | Entire decoder on cloud GPU; no intermediate activation boundary | Exact self-contained control |
| `edge_only` | Entire decoder on edge CPU; infeasible if memory/time limit violated | Exact self-contained control |
| `static_split_fp16` | Fixed cut with FP16 boundary activation in prefill and decode | Exact self-contained control |
| `edgeshard_adapted` | Two-tier cut enumeration/placement inspired by EdgeShard | Adaptation unless full original algorithm reproduced |
| `mix_or_split_adapted` | Phase-aware placement heuristic inspired by Mix-or-Split | Adaptation unless full original algorithm reproduced |
| `joint_greedy` | Enumerate all feasible cut × prefill codec × decode codec actions and choose lowest immediate predicted cost | Exact implementation of the defined greedy comparator |
| `random_feasible` | Uniform/random feasible action; optional sanity baseline | Exact comparator |
| `paces_maskable_ppo` | Masked policy with finite-horizon primal-dual constraints | Proposed method |

## 2. Literature baseline implementation protocol

For each named published baseline:
1. Obtain and read the primary paper, including algorithm and appendix.
2. Record source URL/DOI, version/date and exact algorithm steps.
3. Record assumptions: hardware, network topology, model type, placement granularity, communication pattern, optimization objective, quality constraints and scheduling horizon.
4. Search for official source code. If available, record commit and modifications.
5. If reimplementation is impossible, implement a clearly named adaptation and list every difference.
6. Do not claim superiority over the original method if comparing against an adaptation.
7. Ensure each method sees the same telemetry and profile information unless information asymmetry is part of the baseline design.

## 3. Required fidelity table

Create `baseline_fidelity.csv` with:
- baseline ID;
- citation key and DOI;
- paper algorithm components;
- components implemented;
- components omitted;
- assumptions changed;
- source-code URL/commit;
- validation tests;
- exact/adapted status;
- known limitations.

## 4. Fairness controls

- Identical request IDs and paired traces for every method.
- Same measured profile store and hardware stratum.
- Same quality mask and memory constraints.
- Same number of policy observations and same telemetry availability.
- Baselines cannot see actual output length if PACES cannot.
- Same cloud fallback availability.
- Equal model initialization/checkpoint.
- No baseline gets an oracle action based on test outcome.
- Report infeasible-request rate and failure handling.
- Report runtime/overhead of the controller itself.

## 5. Do not overstate

The existing `edgeshard_style` and `mix_or_split_style` are explicitly style-based adaptations. They are not author-faithful reproductions. The current starter does not implement original SLICE or Galaxy+ systems. Do not rename an adaptation to the original paper's method. If a full method requires multi-node GPU hardware unavailable on Kaggle, either implement a justified profile-level abstraction and label it, or remove it from the principal claim.
