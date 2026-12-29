#!/usr/bin/env python3
"""Config-driven, resumable PACES experiment suite runner (E4-E8)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from paces.config import load_config
from paces.experiments import ExperimentOrchestrator
from paces.profiles import ProfileStore, load_trace


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/kaggle.yaml")
    ap.add_argument("--profile", required=True)
    ap.add_argument("--trace", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stages", default="e4,e5,e6,e7", help="Comma-separated stages from e4,e5,e6,e7")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--rl-checkpoints", default="", help="Optional comma-separated seed=path pairs")
    ap.add_argument("--allow-toy", action="store_true")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    store = ProfileStore(args.profile, allow_synthetic=args.allow_toy)
    trace = load_trace(args.trace)
    orch = ExperimentOrchestrator(cfg, store, args.out)
    stages = {s.strip().lower() for s in args.stages.split(",") if s.strip()}

    rl_ckpts: dict[int, str] = {}
    if args.rl_checkpoints.strip():
        for pair in args.rl_checkpoints.split(","):
            s_str, p_str = pair.split("=", 1)
            rl_ckpts[int(s_str.strip())] = p_str.strip()

    out_summary = {}
    resume = not args.no_resume
    if "e4" in stages:
        out_summary["e4"] = orch.run_main_comparison(
            trace,
            rl_checkpoints=rl_ckpts or None,
            seed=args.seed,
            resume=resume,
            resamples=args.resamples,
        )
    if "e5" in stages:
        df5 = orch.run_sensitivity_sweep(
            requests_per_cell=min(12, cfg.workload.requests_per_cell),
            seed=args.seed,
            resume=resume,
        )
        out_summary["e5_rows"] = len(df5)
    if "e6" in stages:
        out_summary["e6"] = orch.run_robustness_suite(seed=args.seed, resume=resume)
    if "e7" in stages:
        out_summary["e7"] = orch.run_ablation_suite(trace, seed=args.seed, resume=resume)

    manifest = orch.finalize_manifest(commands=[f"run_experiments.py --config {args.config} --stages {args.stages}"])
    print(
        json.dumps(
            {
                "run_id": manifest.run_id,
                "planned_cells": len(manifest.planned_cells),
                "completed_cells": len(manifest.completed_cells),
                "failed_cells": len(manifest.failed_cells),
                "not_run_cells": len(manifest.not_run_cells),
                "manifest": str(Path(args.out) / "run_manifest.json"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
