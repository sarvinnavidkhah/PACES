#!/usr/bin/env python3
"""Paired request-level bootstrap & Wilcoxon test CLI; no invented rows."""
from __future__ import annotations

import argparse
import json

import pandas as pd

from paces.stats import paired_bootstrap
from paces.util import write_json


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--metric", default="e2e_ms")
    ap.add_argument("--stat", default="mean", choices=["mean", "median", "p95", "p99"])
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--resamples", type=int, default=10000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    a, b = pd.read_csv(args.a), pd.read_csv(args.b)
    for df in (a, b):
        if "metric_provenance" not in df:
            raise ValueError("missing metric provenance")
    result = paired_bootstrap(a, b, args.metric, stat=args.stat, seed=args.seed, resamples=args.resamples)
    result["provenance_a"] = a.metric_provenance.unique().tolist()
    result["provenance_b"] = b.metric_provenance.unique().tolist()
    write_json(args.out, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
