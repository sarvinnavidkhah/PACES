#!/usr/bin/env python3
"""Regenerate the deterministic 36-scenario comparison reported in the paper."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from paces.paper_grid import evaluate_grid, load_grid_config, write_results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/paper_profile_grid.json")
    parser.add_argument("--out-dir", default="results/profile_grid")
    args = parser.parse_args(argv)

    config = load_grid_config(args.config)
    outcomes = evaluate_grid(config)
    outputs = write_results(config, outcomes, args.out_dir, config_path=args.config)

    print(f"Scenarios: {len({row.scenario_id for row in outcomes})}")
    print(f"Methods: {len({row.method for row in outcomes})}")
    print(f"Rows: {len(outcomes)}")
    for kind, path in outputs.items():
        print(f"{kind}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
