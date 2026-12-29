#!/usr/bin/env python3
"""Apply ONLY validation quality gates to measured profile rows.

Inputs must share model ID, revision, manifest hash, validation IDs, and sample counts.
Using a test-set or calibration-set result here is explicitly prohibited.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from paces.quality import apply_quality_gate_to_profile
from paces.util import write_json


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--profile", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gate-out", help="Optional path to save standalone frozen quality gate record")
    ap.add_argument("--max-relative-ppl", type=float, default=0.02)
    ap.add_argument("--max-accuracy-drop", type=float, default=0.01)
    args = ap.parse_args(argv)

    ref = json.loads(Path(args.reference).read_text(encoding="utf-8"))
    cand = json.loads(Path(args.candidate).read_text(encoding="utf-8"))
    prof = json.loads(Path(args.profile).read_text(encoding="utf-8"))

    updated_prof, gate_record = apply_quality_gate_to_profile(
        ref,
        cand,
        prof,
        max_relative_ppl=args.max_relative_ppl,
        max_accuracy_drop=args.max_accuracy_drop,
        reference_file=args.reference,
        candidate_file=args.candidate,
    )
    write_json(args.out, updated_prof)
    if args.gate_out:
        write_json(args.gate_out, gate_record)
    print(json.dumps(gate_record, indent=2))


if __name__ == "__main__":
    main()
