"""Command-line entry point for the PACES research framework (`paces`)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .baselines import METHOD_ALIASES


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="paces", description="PACES collaborative LLM inference research runner")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("doctor", help="Capture hardware/software/CUDA fingerprint")
    d.add_argument("--out", default="artifacts/environment.json")

    c = sub.add_parser("codec-smoke", help="Smoke-test boundary activation codec roundtrip and exact bytes")
    c.add_argument("--codec", default="int4", choices=["fp16", "int8", "int4"])
    c.add_argument("--group-size", type=int, default=64)

    t = sub.add_parser("make-trace", help="Create a seeded synthetic request trace (for software testing)")
    t.add_argument("--n", type=int, default=20)
    t.add_argument("--seed", type=int, default=17)
    t.add_argument("--prompt-tokens", type=int, default=128)
    t.add_argument("--output-tokens", type=int, default=32)
    t.add_argument("--rate-rps", type=float, default=0.5)
    t.add_argument("--out", default="artifacts/demo_trace.json")

    e = sub.add_parser("evaluate", help="Evaluate a baseline or trained RL policy on a trace")
    e.add_argument("--profile", required=True)
    e.add_argument("--trace", required=True)
    e.add_argument("--method", default="joint_greedy", choices=sorted(METHOD_ALIASES.keys()))
    e.add_argument("--checkpoint")
    e.add_argument("--seed", type=int, default=17)
    e.add_argument("--cut", type=int, default=8)
    e.add_argument("--no-simulator", action="store_true", help="Use single-request non-overlapping mode")
    e.add_argument("--account-cloud-input", action="store_true")
    e.add_argument("--allow-toy", action="store_true")
    e.add_argument("--out", default="artifacts/evaluation")

    tr = sub.add_parser("train-rl", help="Train constrained primal-dual MaskablePPO policy")
    tr.add_argument("--profile", required=True)
    tr.add_argument("--trace", required=True)
    tr.add_argument("--val-trace", help="Optional separate validation trace for checkpoint selection")
    tr.add_argument("--seed", type=int, default=17)
    tr.add_argument("--timesteps", type=int, default=10000)
    tr.add_argument("--dual-lr", type=float, default=0.01)
    tr.add_argument("--no-dual-updates", action="store_true")
    tr.add_argument("--allow-toy", action="store_true")
    tr.add_argument("--out", default="artifacts/paces_policy.zip")

    pr = sub.add_parser("profile-llm", help="Profile whole-request Qwen CPU/GPU execution (Kaggle GPU)")
    pr.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    pr.add_argument("--revision", default="main")
    pr.add_argument("--dtype", default="float32")
    pr.add_argument("--cuts", default="4")
    pr.add_argument("--codecs", default="fp16")
    pr.add_argument("--prompt-lengths", default="128")
    pr.add_argument("--generated-lengths", default="8")
    pr.add_argument("--repeat", type=int, default=1)
    pr.add_argument("--warmup", type=int, default=1)
    pr.add_argument("--edge-mem-mb", type=float, default=12000.0)
    pr.add_argument("--approve-uncompressed-validation", action="store_true")
    pr.add_argument("--out", default="artifacts/MEASURED_profile.json")

    llm = sub.add_parser("smoke-llm", help="Run Qwen2.5 cloud/edge/split correctness smoke (Kaggle GPU)")
    llm.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    llm.add_argument("--revision", default="main")
    llm.add_argument("--dtype", default="float32")
    llm.add_argument("--mode", choices=["cloud", "edge", "split", "gpu_split", "cpu_split"], default="cloud")
    llm.add_argument("--cut", type=int, default=4)
    llm.add_argument("--prefill-codec", default="fp16", choices=["fp16", "int8", "int4"])
    llm.add_argument("--decode-codec", default="fp16", choices=["fp16", "int8", "int4"])
    llm.add_argument("--prompt", default="The capital of France is")
    llm.add_argument("--max-new-tokens", type=int, default=4)
    llm.add_argument("--bandwidth", type=float, default=50.0)
    llm.add_argument("--rtt", type=float, default=40.0)
    llm.add_argument("--out", default="artifacts/llm_smoke.json")

    rs = sub.add_parser("run-suite", help="Run config-driven resumable experiment suite (E4-E8)")
    rs.add_argument("--config", default="configs/kaggle.yaml")
    rs.add_argument("--profile", required=True)
    rs.add_argument("--trace", required=True)
    rs.add_argument("--stages", default="e4,e5,e6,e7")
    rs.add_argument("--seed", type=int, default=17)
    rs.add_argument("--resamples", type=int, default=2000)
    rs.add_argument("--allow-toy", action="store_true")
    rs.add_argument("--out", required=True)

    ex = sub.add_parser("export-manuscript", help="Export guarded LaTeX tables and figures from validated run")
    ex.add_argument("--run-dir", required=True)
    ex.add_argument("--out-dir", required=True)
    ex.add_argument("--fidelity-csv", default="configs/baseline_fidelity.csv")
    ex.add_argument("--allow-toy-software-test", action="store_true")
    ex.add_argument("--allow-incomplete", action="store_true")

    args = p.parse_args(argv)

    if args.cmd == "doctor":
        from .util import hardware, write_json

        result = hardware()
        write_json(args.out, result)
        print(json.dumps(result, indent=2))
        return 0

    if args.cmd == "codec-smoke":
        import torch
        from .codecs import ActivationCodec

        x = torch.randn((2, 7, 65), dtype=torch.float32)
        packed = ActivationCodec(args.codec, group_size=args.group_size).encode(x)
        decoded = ActivationCodec.decode(packed, dtype=torch.float32, verify_checksum=True)
        print(
            json.dumps(
                {
                    "codec": args.codec,
                    "payload_bytes": packed.nbytes,
                    "header_bytes": packed.header_bytes,
                    "scales_bytes": packed.scales_bytes,
                    "data_bytes": packed.data_bytes,
                    "max_abs_error": float((x - decoded.tensor).abs().max()),
                    "encode_ms": packed.encode_ms,
                    "decode_ms": decoded.decode_ms,
                    "staging_ms": packed.staging_ms + decoded.staging_ms,
                    "checksum_verified": decoded.checksum_verified,
                },
                indent=2,
            )
        )
        return 0

    if args.cmd == "make-trace":
        from .profiles import make_trace, save_trace

        trace = make_trace(
            n=args.n,
            seed=args.seed,
            prompt_tokens=args.prompt_tokens,
            predicted_output=args.output_tokens,
            actual_output=args.output_tokens,
            arrival_rate_rps=args.rate_rps,
        )
        save_trace(args.out, trace)
        print(f"{len(trace)} requests written to {args.out}")
        return 0

    if args.cmd == "evaluate":
        from .evaluate import run_eval, summarize
        from .profiles import ProfileStore, load_trace
        from .util import write_json

        store = ProfileStore(args.profile, allow_synthetic=args.allow_toy)
        trace = load_trace(args.trace)
        policy = None
        if METHOD_ALIASES[args.method] == "paces_maskable_ppo":
            if not args.checkpoint:
                raise ValueError("--checkpoint needed for rl evaluation")
            from sb3_contrib import MaskablePPO

            policy = MaskablePPO.load(args.checkpoint)
        df = run_eval(
            store,
            trace,
            args.method,
            seed=args.seed,
            fixed_cut=args.cut,
            model_policy=policy,
            account_cloud_input=args.account_cloud_input,
            use_simulator=(not args.no_simulator),
        )
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / f"{args.method}_requests.csv", index=False)
        summary = summarize(df)
        write_json(out / f"{args.method}_summary.json", summary)
        print(json.dumps(summary, indent=2))
        return 0

    if args.cmd == "train-rl":
        from .profiles import ProfileStore, load_trace
        from .rl import train

        store = ProfileStore(args.profile, allow_synthetic=args.allow_toy)
        val_tr = load_trace(args.val_trace) if args.val_trace else None
        train(
            store,
            load_trace(args.trace),
            args.out,
            seed=args.seed,
            timesteps=args.timesteps,
            validation_trace=val_tr,
            dual_lr=args.dual_lr,
            use_dual_updates=(not args.no_dual_updates),
        )
        print(f"checkpoint written to {args.out}")
        return 0

    if args.cmd == "profile-llm":
        from .profiling import profile_model

        def nums(t_str):
            return [int(v.strip()) for v in t_str.split(",")]

        out = profile_model(
            args.model,
            args.out,
            cuts=nums(args.cuts),
            codecs=[v.strip() for v in args.codecs.split(",")],
            prompt_lengths=nums(args.prompt_lengths),
            generated_lengths=nums(args.generated_lengths),
            revision=args.revision,
            dtype=args.dtype,
            repeat=args.repeat,
            warmup=args.warmup,
            edge_mem_mb=args.edge_mem_mb,
            approve_uncompressed_validation=args.approve_uncompressed_validation,
        )
        print("Profile rows:", len(out["rows"]), "output:", args.out)
        return 0

    if args.cmd == "smoke-llm":
        from .network import LinkCondition
        from .qwen_split import QwenSplitRunner
        from .util import write_json

        runner = QwenSplitRunner.from_pretrained(args.model, revision=args.revision, dtype=args.dtype)
        try:
            result, setup_ms = runner.generate(
                args.prompt,
                mode=args.mode,
                cut=args.cut if args.mode in ("split", "gpu_split", "cpu_split") else 0,
                prefill_codec=args.prefill_codec,
                decode_codec=args.decode_codec,
                link=LinkCondition(args.bandwidth, args.rtt),
                max_new_tokens=args.max_new_tokens,
            )
            out = result.to_dict()
            out["model_setup_ms"] = setup_ms
            out["model_id"] = args.model
            out["status"] = "MEASURED_SINGLE_HOST_SMOKE"
            write_json(args.out, out)
            print(json.dumps(out, indent=2))
            return 0
        finally:
            runner.close()

    if args.cmd == "run-suite":
        from .config import load_config
        from .experiments import ExperimentOrchestrator
        from .profiles import ProfileStore, load_trace

        cfg = load_config(args.config)
        store = ProfileStore(args.profile, allow_synthetic=args.allow_toy)
        trace = load_trace(args.trace)
        orch = ExperimentOrchestrator(cfg, store, args.out)
        stages = {s.strip().lower() for s in args.stages.split(",") if s.strip()}
        if "e4" in stages:
            orch.run_main_comparison(trace, seed=args.seed, resamples=args.resamples)
        if "e5" in stages:
            orch.run_sensitivity_sweep(requests_per_cell=min(12, cfg.workload.requests_per_cell), seed=args.seed)
        if "e6" in stages:
            orch.run_robustness_suite(seed=args.seed)
        if "e7" in stages:
            orch.run_ablation_suite(trace, seed=args.seed)
        manifest = orch.finalize_manifest(commands=[f"paces run-suite --stages {args.stages}"])
        print(json.dumps({"run_id": manifest.run_id, "completed": len(manifest.completed_cells), "failed": len(manifest.failed_cells)}, indent=2))
        return 0

    if args.cmd == "export-manuscript":
        from .manuscript_export import export_all_manuscript_artifacts

        res = export_all_manuscript_artifacts(
            args.run_dir,
            args.out_dir,
            fidelity_csv=args.fidelity_csv if Path(args.fidelity_csv).is_file() else None,
            allow_toy_software_test=args.allow_toy_software_test,
            allow_incomplete=args.allow_incomplete,
        )
        print(json.dumps(res, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
