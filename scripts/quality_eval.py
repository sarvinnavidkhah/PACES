#!/usr/bin/env python3
"""Disjoint calibration / validation / held-out test quality evaluation for PACES.

Run on Kaggle with pretrained Qwen2.5 weights, NOT on toy data.
Supports frozen SplitManifest IDs (ensuring zero overlap across calibration,
validation, and test), fixed prompt templates, parser-failure accounting,
and Wilson 95% confidence intervals.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from paces.quality import (
    SplitManifest,
    format_arc_prompt,
    format_boolq_prompt,
    parse_choice,
    parse_yes_no,
    wilson_ci,
)
from paces.qwen_split import QwenSplitRunner
from paces.util import write_json


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--mode", default="cloud", choices=["cloud", "edge", "split", "gpu_split"])
    ap.add_argument("--cut", type=int, default=4)
    ap.add_argument("--prefill-codec", default="fp16", choices=["fp16", "int8", "int4"])
    ap.add_argument("--decode-codec", default="fp16", choices=["fp16", "int8", "int4"])
    ap.add_argument("--part", choices=["calibration", "validation", "test"], default="validation")
    ap.add_argument("--manifest", help="Path to frozen SplitManifest JSON (paces.split-manifest.v1)")
    ap.add_argument("--create-manifest", help="Optional path to generate and save a disjoint SplitManifest before running")
    ap.add_argument("--cal-size", type=int, default=16)
    ap.add_argument("--val-size", type=int, default=32)
    ap.add_argument("--test-size", type=int, default=64)
    ap.add_argument("--limit", type=int, default=16, help="Fallback limit when --manifest is not supplied")
    ap.add_argument("--out", default="artifacts/quality_validation.json")
    args = ap.parse_args(argv)

    manifest: SplitManifest | None = None
    manifest_sha: str | None = None
    if args.create_manifest:
        manifest = SplitManifest.build_disjoint(
            cal_size=args.cal_size, val_size=args.val_size, test_size=args.test_size
        )
        manifest.save(args.create_manifest)
        manifest_sha = manifest.sha256()
    elif args.manifest:
        manifest = SplitManifest.load(args.manifest)
        manifest_sha = manifest.sha256()

    from datasets import load_dataset

    runner = QwenSplitRunner.from_pretrained(args.model, revision=args.revision, dtype=args.dtype)
    if manifest is not None:
        wt_ids = list(manifest.wikitext.ids_for(args.part))
        bq_ids = list(manifest.boolq.ids_for(args.part))
        arc_ids = list(manifest.arc_challenge.ids_for(args.part))
        start_index = bq_ids[0] if bq_ids else 0
        limit = len(bq_ids)
    else:
        begin = {"calibration": 0, "validation": 500, "test": 1500}[args.part]
        wt_ids = list(range(begin, begin + args.limit))
        bq_ids = list(range(begin, begin + args.limit))
        arc_ids = list(range(begin, begin + args.limit))
        start_index = begin
        limit = args.limit

    mode = args.mode
    cut = args.cut if mode in ("split", "gpu_split") else 0
    out = {
        "schema_version": "paces.quality-eval.v1",
        "model": args.model,
        "model_revision": runner.revision,
        "tokenizer_revision": runner.tokenizer_revision,
        "model_dtype": runner.model_dtype,
        "manifest_sha256": manifest_sha,
        "part": args.part,
        "start_index": start_index,
        "limit": limit,
        "mode": mode,
        "cut": cut,
        "prefill_codec": args.prefill_codec,
        "decode_codec": args.decode_codec,
        "status": "MEASURED_QUALITY_EVALUATION",
        "metric_caveat": "Continuation NLL is a finite-sample language metric; not full-corpus benchmark perplexity.",
    }

    try:
        # 1. WikiText-2 continuation NLL using exact example IDs from one unified pool to ensure 3-way disjointness.
        wt_pool = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation" if args.part != "test" else "test")
        wt_texts = [r["text"] for r in wt_pool if len(r["text"].strip()) > 100]
        language = []
        used_wt_ids = []
        for idx in wt_ids:
            if idx >= len(wt_texts):
                continue
            tokens = runner.tokenizer(wt_texts[idx], add_special_tokens=False)["input_ids"]
            if len(tokens) < 32:
                continue
            prefix = runner.tokenizer.decode(tokens[:16])
            target = runner.tokenizer.decode(tokens[16:32])
            language.append(runner.score_continuation(prefix, target, mode, cut, args.prefill_codec, args.decode_codec))
            used_wt_ids.append(idx)
        total_toks = sum(x["target_tokens"] for x in language)
        total_nll = sum(x["nll"] for x in language)
        out["wikitext_continuation_nll"] = {
            "samples": len(language),
            "example_ids": used_wt_ids,
            "total_target_tokens": total_toks,
            "total_nll": total_nll,
            "exp_avg_nll": math.exp(total_nll / total_toks) if total_toks else None,
        }

        # 2. BoolQ (disjoint IDs from public validation pool)
        boolq = load_dataset("google/boolq", split="validation")
        correct = 0
        total = 0
        unparsed = 0
        used_bq_ids = []
        for idx in bq_ids:
            if idx >= len(boolq):
                continue
            item = boolq[idx]
            prompt = format_boolq_prompt(item["passage"], item["question"])
            result, _ = runner.generate(
                prompt, mode, cut, args.prefill_codec, args.decode_codec, max_new_tokens=6, force_length=False
            )
            answer = parse_yes_no(result.generated_text)
            if answer is None:
                unparsed += 1
            correct += int(answer == ("yes" if item["answer"] else "no"))
            total += 1
            used_bq_ids.append(idx)
        out["boolq"] = {
            "correct": correct,
            "total": total,
            "accuracy": (correct / total) if total else None,
            "ci95": wilson_ci(correct, total),
            "unparsed": unparsed,
            "unparsed_rate": (unparsed / total) if total else None,
            "example_ids": used_bq_ids,
        }

        # 3. ARC-Challenge
        arc_split = "validation" if args.part != "test" else "test"
        arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split=arc_split)
        correct = 0
        total = 0
        unparsed = 0
        used_arc_ids = []
        for idx in arc_ids:
            if idx >= len(arc):
                continue
            item = arc[idx]
            prompt = format_arc_prompt(item["question"], item["choices"]["label"], item["choices"]["text"])
            result, _ = runner.generate(
                prompt, mode, cut, args.prefill_codec, args.decode_codec, max_new_tokens=4, force_length=False
            )
            answer = parse_choice(result.generated_text)
            if answer is None:
                unparsed += 1
            correct += int(answer == item["answerKey"].upper())
            total += 1
            used_arc_ids.append(idx)
        out["arc_challenge"] = {
            "correct": correct,
            "total": total,
            "accuracy": (correct / total) if total else None,
            "ci95": wilson_ci(correct, total),
            "unparsed": unparsed,
            "unparsed_rate": (unparsed / total) if total else None,
            "example_ids": used_arc_ids,
        }

        write_json(args.out, out)
        print(json.dumps(out, indent=2))
    finally:
        runner.close()


if __name__ == "__main__":
    main()
