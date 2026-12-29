# Kaggle GPU workflow

The deterministic 36-scenario profile-grid reproduction does not require Kaggle. Use the Kaggle GPU workflow only for optional pretrained-model execution, profiling, quality evaluation, and policy training.

## 1. Prepare the environment

1. Create a Kaggle Notebook and enable a GPU accelerator.
2. Enable internet access if model weights and datasets will be downloaded.
3. Upload or attach the repository as a Kaggle Dataset.
4. Extract or copy the repository to `/kaggle/working/paces`.

## 2. Install dependencies

Preserve the CUDA-enabled PyTorch build provided by the runtime. Install the package and only the additional dependencies needed for the planned stages:

```bash
python -m pip install -e ".[test,llm,rl]"
```

If Kaggle's preinstalled PyTorch build is incompatible with the installed package set, resolve that environment issue explicitly and record the final PyTorch/CUDA versions. Do not silently replace the GPU build.

## 3. Run correctness checks

```bash
python -m pytest -q
paces doctor --out artifacts/environment.json
paces smoke-llm --model Qwen/Qwen2.5-0.5B-Instruct --mode cloud
```

Proceed to split-inference checks only after the cloud smoke test passes. Run the split-equivalence and codec/network accounting tests before collecting performance measurements.

## 4. Profile, evaluate quality, and train

Use the CLI help and the experiment protocol to choose the required model, cuts, codecs, prompt lengths, output lengths, and repeat counts. Freeze model/tokenizer revisions and the calibration/validation/test manifest before running the final evaluation.

The main entry points are:

- `paces profile-llm`
- `scripts/quality_eval.py`
- `scripts/apply_quality_gate.py`
- `paces train-rl`
- `scripts/run_experiments.py`
- `scripts/export_manuscript_artifacts.py`

Every reported model-based result must be accompanied by raw outputs, environment fingerprints, source/configuration hashes, and the relevant model and dataset revisions.

## 5. Evidence boundaries

A Kaggle Notebook uses one host. CPU/GPU placement and application-level link emulation do not constitute a physical multi-host edge--cloud WAN testbed. Do not report energy, multi-user goodput, or author-faithful literature reproduction without the additional measurements and validation described in the manuscript.
