# Mathematical and implementation contract

This document records the principal implementation invariants used by the PACES runtime and the deterministic profile-grid reproduction.

| Mathematical object | Code location | Invariant |
|---|---|---|
| Decoder block count `L` | `QwenSplitRunner.num_layers` in `src/paces/qwen_split.py` | Read from the loaded model configuration; do not hard-code the layer count |
| Contiguous cut `k` | `Action.cut`, `QwenSplitRunner.cut` | Edge owns `[0,k)`, cloud owns `[k,L)`, with `1 <= k < L` |
| Phase codecs `q_p`, `q_d` | `prefill_codec`, `decode_codec` | Prefill and decode codec choices are independent |
| Serialized activation bytes | `EncodedPayload.nbytes` in `src/paces/codecs.py` | The reported byte count equals the actual serialized payload length |
| Link delay | `LinkEmulator` in `src/paces/network.py` | Consistent Mbps-to-millisecond conversion; link emulation is separate from physical measurements |
| Output transactions | `QwenSplitRunner` in `src/paces/qwen_split.py` | One prefill transaction and `G-1` decode transactions |
| Quality and memory feasibility | `ProfileStore.feasible_mask`, `src/paces/quality.py` | Quality eligibility is derived from validation data; infeasible actions are masked |
| Base cost and SLO indicators | `src/paces/cost.py` | Latency, bytes, switching cost, and SLO indicators use declared units and non-overlapping components |
| Primal-dual updates | `PrimalDualController` in `src/paces/rl.py` | Dual updates occur during training; validation/test evaluation uses frozen values |
| Discrete-event simulation | `src/paces/simulator.py` | Queueing and goodput outputs are simulated, not physical multi-user measurements |
| Reported 36-scenario grid | `src/paces/paper_grid.py` | Reproduces the manuscript's five deterministic policies and 36 profile combinations |

## Scope of the controlled profile grid

The paper's reported five-policy table is produced by `src/paces/paper_grid.py` from `configs/paper_profile_grid.json`. It uses a fixed cut, prompt/output lengths, configured compute profiles, serialized payload sizes, and application-level link equations. It does not invoke `QwenSplitRunner`, download model weights, or train MaskablePPO.

## Empirical validation still required

Before reporting additional model-based or learned-policy results, run the pretrained-model correctness gates, record immutable model/tokenizer revisions, measure CPU/GPU profiles, freeze quality masks on validation data, train policies on training traces only, and evaluate frozen policies on held-out traces. Report the exact hardware, sample counts, seeds, failures, and provenance.
