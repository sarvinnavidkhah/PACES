#!/usr/bin/env python3
"""Build synthetic network/request traces that match exact measured profile buckets.

The resulting traces are explicitly SYNTHETIC. They are for emulator/RL testing,
not recorded production request arrivals, and must be labeled as such in the paper.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from paces.profiles import ProfileStore, Request, save_trace
from paces.util import write_json


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--requests-per-bucket", type=int, default=30)
    ap.add_argument("--arrival-rate-rps", type=float, default=1.0)
    ap.add_argument("--allow-toy", action="store_true")
    args = ap.parse_args(argv)

    if args.requests_per_bucket < 1:
        raise ValueError("requests-per-bucket must be positive")
    if args.arrival_rate_rps <= 0:
        raise ValueError("arrival-rate-rps must be positive")

    store = ProfileStore(args.profile, allow_synthetic=args.allow_toy)
    buckets = sorted({(r.prompt_tokens, r.generated_tokens) for r in store.rows})
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": "paces.trace-manifest.v1",
        "source": "SYNTHETIC_NETWORK_AND_REQUEST_LENGTHS_PROFILE_ALIGNED",
        "profile_source": args.profile,
        "buckets": buckets,
        "arrival_rate_rps": args.arrival_rate_rps,
        "split_seeds": {"train": 17, "validation": 29, "test": 43},
        "warning": "SYNTHETIC workload; not observed internet traffic and not physical WAN",
    }
    for part, seed in manifest["split_seeds"].items():
        rng = np.random.default_rng(seed)
        raw_pairs = []
        for prompt, output in buckets:
            for _ in range(args.requests_per_bucket):
                raw_pairs.append((int(prompt), int(output)))
        rng.shuffle(raw_pairs)
        requests = []
        t_ms = 0.0
        for idx, (prompt, output) in enumerate(raw_pairs):
            if idx > 0:
                t_ms += float(rng.exponential(1000.0 / args.arrival_rate_rps))
            requests.append(
                Request(
                    request_id=idx,
                    prompt_tokens=prompt,
                    predicted_generation_tokens=output,
                    actual_generation_tokens=output,
                    bandwidth_mbps=float(rng.choice([5, 20, 50, 100])),
                    rtt_ms=float(rng.choice([10, 40, 100])),
                    jitter_ms=float(rng.choice([0, 5, 10])),
                    offered_load=float(rng.uniform(0.1, 0.9)),
                    arrival_time_ms=round(t_ms, 4),
                    trace_seed=int(seed),
                    split=part,
                    provenance="APPLICATION_LEVEL_EMULATION",
                )
            )
        save_trace(out / f"{part}_trace.json", requests)
        manifest[part + "_requests"] = len(requests)
    write_json(out / "TRACE_MANIFEST.json", manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
