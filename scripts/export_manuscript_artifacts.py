#!/usr/bin/env python3
"""Guarded CLI to export LaTeX tables and figures from validated Kaggle experiment runs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from paces.manuscript_export import export_all_manuscript_artifacts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", required=True, help="Directory containing immutable run_manifest.json and raw outputs")
    ap.add_argument("--out-dir", required=True, help="Output directory for generated tables/ and figures/")
    ap.add_argument("--fidelity-csv", default="configs/baseline_fidelity.csv")
    ap.add_argument(
        "--allow-toy-software-test",
        action="store_true",
        help="Quarantined software-test export only; NEVER allowed to write into manuscript/manuscript/",
    )
    ap.add_argument("--allow-incomplete", action="store_true")
    args = ap.parse_args(argv)

    res = export_all_manuscript_artifacts(
        args.run_dir,
        args.out_dir,
        fidelity_csv=args.fidelity_csv if Path(args.fidelity_csv).is_file() else None,
        allow_toy_software_test=args.allow_toy_software_test,
        allow_incomplete=args.allow_incomplete,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
