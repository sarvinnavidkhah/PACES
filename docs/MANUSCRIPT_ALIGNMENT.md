# Code-to-manuscript alignment

The implementation and manuscript must remain consistent. The repository separates the reported deterministic profile-driven comparison from the optional model-based research pipeline.

| Manuscript element | Repository location | Evidence boundary |
|---|---|---|
| Five-policy, 36-scenario controlled comparison | `configs/paper_profile_grid.json`, `src/paces/paper_grid.py`, `scripts/reproduce_profile_grid.py` | Deterministic profile-driven calculation; not live model measurements |
| Cloud-only and edge-only controls | `src/paces/baselines.py` and profile-grid reproduction module | Profile and resource assumptions must be stated |
| Static split and phase-specific codecs | `src/paces/actions.py`, `src/paces/codecs.py`, `src/paces/qwen_split.py` | Real model execution requires model/runtime correctness gates |
| Exact serialized activation bytes | `src/paces/codecs.py` | Count actual serialized payload bytes, not nominal bit width |
| Network latency and link accounting | `src/paces/network.py` | Application-level emulation, not physical WAN measurement |
| Feasibility and quality masks | `src/paces/profiles.py`, `src/paces/quality.py` | Quality eligibility must be frozen from validation data |
| Restricted-greedy comparator in reported table | `src/paces/paper_grid.py` | Fixed action set and objective in `configs/paper_profile_grid.json` |
| Joint greedy and literature-inspired baselines | `src/paces/baselines.py` | Literature comparators marked as adaptations where appropriate |
| MaskablePPO and primal-dual updates | `src/paces/rl.py` | No convergence guarantee; empirical claims require actual training and held-out runs |
| Queue simulation and goodput | `src/paces/simulator.py` | Simulated queue outcomes must be labelled as such |
| Statistical summaries | `src/paces/stats.py`, `src/paces/evaluate.py` | Preserve paired request IDs, seeds, sample counts, and confidence intervals |

## Reported result scope

The paper's controlled comparison fixes `k = 8`, `P = 128`, and `G = 32`. It sweeps four bandwidth values, three RTT values, and three cloud admission delays, producing 36 scenarios. The five reported policies are Cloud-only, Edge-only, Static FP16, Static INT8, and Restricted greedy.

The `Restricted greedy` comparator is specific to this controlled profile. It evaluates cloud-only, edge-only, FP16 split, and INT8 split actions with the objective and normalization constants declared in `configs/paper_profile_grid.json`. It is not interchangeable with the general `joint_greedy` scheduler used by the broader experiment orchestrator.

## Wording controls

Use:
- "deterministic profile-driven evaluation" for the 36-scenario calculation;
- "application-level network emulation" for the configured link model;
- "single-host heterogeneous CPU/GPU execution" for one-machine model experiments;
- "adapted baseline" for literature-inspired implementations that change the original assumptions.

Do not use:
- "physical WAN experiment" for emulated link results;
- "pretrained-model measurement" for the deterministic profile-grid calculation;
- "energy saving" without calibrated power measurements;
- "author-faithful reproduction" for adapted baselines;
- "PPO convergence guarantee" based on a finite-horizon CMDP existence theorem.
