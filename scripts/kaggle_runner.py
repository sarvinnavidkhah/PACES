#!/usr/bin/env python3
"""Resumable Kaggle stage runner for optional model-based PACES experiments.

Executes PACES Kaggle stages in order without overwriting Kaggle's GPU PyTorch:
  --stage gate       : environment doctor, CPU tests, GPU tiny-Qwen + pretrained 0.5B split equivalence
  --stage profile    : staged whole-request profiling (0.5B pilot or 1.5B primary)
  --stage quality    : frozen SplitManifest + validation quality evaluation + quality gate
  --stage rl         : profile-aligned traces + multi-seed primal-dual MaskablePPO training
  --stage suite      : resumable E4/E5/E6/E7/E8 experiment matrix
  --stage export     : guarded LaTeX tables/figures + hashed OUTPUT_MANIFEST.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def _run(cmd: list[str], *, env: dict[str, str] | None = None) -> None:
    print(">>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, env=env, check=True)


def write_output_manifest(out_dir: Path) -> Path:
    files = []
    for f in sorted(out_dir.rglob("*")):
        if f.is_file() and f.name != "OUTPUT_MANIFEST.json":
            h = hashlib.sha256()
            with f.open("rb") as fp:
                for chunk in iter(lambda: fp.read(1 << 20), b""):
                    h.update(chunk)
            files.append(
                {
                    "name": str(f.relative_to(out_dir)).replace(os.sep, "/"),
                    "sha256": h.hexdigest(),
                    "size_bytes": f.stat().st_size,
                }
            )
    mf = out_dir / "OUTPUT_MANIFEST.json"
    mf.write_text(
        json.dumps(
            {
                "schema_version": "paces.output-manifest.v1",
                "file_count": len(files),
                "files": files,
                "warning": "Verify provenance before manuscript insertion; emulated link is not physical WAN.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return mf


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--stage",
        required=True,
        choices=["gate", "profile", "quality", "rl", "suite", "export"],
    )
    ap.add_argument("--out-dir", default="/kaggle/working/paces_outputs")
    ap.add_argument("--config", default="configs/kaggle.yaml")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--cuts", default="4")
    ap.add_argument("--codecs", default="fp16,int8")
    ap.add_argument("--prompt-lengths", default="128")
    ap.add_argument("--generated-lengths", default="8")
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--profile", help="Path to measured quality-gated profile JSON")
    ap.add_argument("--timesteps", type=int, default=10000)
    ap.add_argument("--seeds", default="17,29,43")
    args = ap.parse_args(argv)

    py = sys.executable
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if args.stage == "gate":
        _run([py, "-m", "paces.cli", "doctor", "--out", str(out / "environment.json")])
        _run([py, "-m", "pytest", "-q"])
        env = os.environ.copy()
        env["PACES_GPU_TEST"] = "1"
        _run([py, "-m", "pytest", "-q", "tests/test_hf_split_integration.py"], env=env)
        _run(
            [
                py,
                "-m",
                "paces.cli",
                "smoke-llm",
                "--model",
                args.model,
                "--revision",
                args.revision,
                "--dtype",
                "float16",
                "--mode",
                "cloud",
                "--max-new-tokens",
                "4",
                "--out",
                str(out / "gate_cloud_fp16.json"),
            ]
        )
        _run(
            [
                py,
                "-m",
                "paces.cli",
                "smoke-llm",
                "--model",
                args.model,
                "--revision",
                args.revision,
                "--dtype",
                "float16",
                "--mode",
                "gpu_split",
                "--cut",
                "4",
                "--prefill-codec",
                "fp16",
                "--decode-codec",
                "fp16",
                "--max-new-tokens",
                "4",
                "--out",
                str(out / "gate_gpu_split_fp16.json"),
            ]
        )
        ref = json.loads((out / "gate_cloud_fp16.json").read_text(encoding="utf-8"))
        spl = json.loads((out / "gate_gpu_split_fp16.json").read_text(encoding="utf-8"))
        assert ref["generated_token_ids"] == spl["generated_token_ids"], "Gate 4B failed: token mismatch!"
        assert [t["phase"] for t in spl["transactions"]] == ["prefill", "decode", "decode", "decode"]
        _run(
            [
                py,
                "-m",
                "paces.cli",
                "smoke-llm",
                "--model",
                args.model,
                "--revision",
                args.revision,
                "--dtype",
                "float32",
                "--mode",
                "split",
                "--cut",
                "4",
                "--prefill-codec",
                "fp16",
                "--decode-codec",
                "fp16",
                "--bandwidth",
                "50",
                "--rtt",
                "40",
                "--max-new-tokens",
                "4",
                "--out",
                str(out / "gate_cpu_gpu_split.json"),
            ]
        )
        print("ALL KAGGLE GPU CORRECTNESS GATES PASSED.")

    elif args.stage == "profile":
        _run(
            [
                py,
                "-m",
                "paces.cli",
                "profile-llm",
                "--model",
                args.model,
                "--revision",
                args.revision,
                "--cuts",
                args.cuts,
                "--codecs",
                args.codecs,
                "--prompt-lengths",
                args.prompt_lengths,
                "--generated-lengths",
                args.generated_lengths,
                "--repeat",
                str(args.repeat),
                "--out",
                str(out / "MEASURED_profile.json"),
            ]
        )

    elif args.stage == "quality":
        manifest_path = out / "quality" / "split_manifest.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        _run(
            [
                py,
                "scripts/quality_eval.py",
                "--model",
                args.model,
                "--revision",
                args.revision,
                "--mode",
                "cloud",
                "--part",
                "validation",
                "--create-manifest",
                str(manifest_path),
                "--out",
                str(out / "quality" / "val_cloud.json"),
            ]
        )
        first_cut = args.cuts.split(",")[0].strip()
        for codec in [c.strip() for c in args.codecs.split(",") if c.strip()]:
            cand_out = out / "quality" / f"val_split_k{first_cut}_{codec}.json"
            _run(
                [
                    py,
                    "scripts/quality_eval.py",
                    "--model",
                    args.model,
                    "--revision",
                    args.revision,
                    "--mode",
                    "split",
                    "--cut",
                    first_cut,
                    "--prefill-codec",
                    codec,
                    "--decode-codec",
                    codec,
                    "--part",
                    "validation",
                    "--manifest",
                    str(manifest_path),
                    "--out",
                    str(cand_out),
                ]
            )

    elif args.stage == "rl":
        prof = args.profile or str(out / "MEASURED_profile_quality_gated.json")
        traces_dir = out / "traces"
        _run(
            [
                py,
                "scripts/make_profile_aligned_traces.py",
                "--profile",
                prof,
                "--out-dir",
                str(traces_dir),
                "--requests-per-bucket",
                "30",
            ]
        )
        for s in [int(x.strip()) for x in args.seeds.split(",") if x.strip()]:
            _run(
                [
                    py,
                    "-m",
                    "paces.cli",
                    "train-rl",
                    "--profile",
                    prof,
                    "--trace",
                    str(traces_dir / "train_trace.json"),
                    "--val-trace",
                    str(traces_dir / "validation_trace.json"),
                    "--seed",
                    str(s),
                    "--timesteps",
                    str(args.timesteps),
                    "--out",
                    str(out / "checkpoints" / f"paces_seed{s}.zip"),
                ]
            )

    elif args.stage == "suite":
        prof = args.profile or str(out / "MEASURED_profile_quality_gated.json")
        test_trace = out / "traces" / "test_trace.json"
        ckpt_pairs = []
        for s in [int(x.strip()) for x in args.seeds.split(",") if x.strip()]:
            p = out / "checkpoints" / f"paces_seed{s}.zip"
            if p.is_file():
                ckpt_pairs.append(f"{s}={p}")
        cmd = [
            py,
            "scripts/run_experiments.py",
            "--config",
            args.config,
            "--profile",
            prof,
            "--trace",
            str(test_trace),
            "--stages",
            "e4,e5,e6,e7",
            "--out",
            str(out / "suite"),
        ]
        if ckpt_pairs:
            cmd.extend(["--rl-checkpoints", ",".join(ckpt_pairs)])
        _run(cmd)

    elif args.stage == "export":
        _run(
            [
                py,
                "scripts/export_manuscript_artifacts.py",
                "--run-dir",
                str(out / "suite"),
                "--out-dir",
                str(out / "manuscript_exports"),
            ]
        )
        mf = write_output_manifest(out)
        print(f"Exported hashed manifest: {mf}")


if __name__ == "__main__":
    main()
