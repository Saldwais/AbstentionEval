"""Command line entry point."""
from __future__ import annotations
import argparse
import csv
import json
import sys
from pathlib import Path

from .metrics import evaluate, evaluate_split, load_predictions
from .groups import load_groups, subgroup_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="abstention-eval",
        description="Measure calibration and abstention policies on labeled model predictions, offline.",
    )
    parser.add_argument("csv", type=Path, help="CSV with id, confidence, correct")
    parser.add_argument("--bins", type=int, default=10, help="equal-width reliability bins (default 10)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--threshold", type=float, help="evaluate a fixed confidence threshold")
    mode.add_argument("--target-risk", type=float, help="explore thresholds for a target observed error rate")
    parser.add_argument("--heldout", type=Path, help="holdout CSV; select threshold using tuning CSV and --target-risk only")
    parser.add_argument("--min-coverage", type=float, default=0, help="minimum coverage for --target-risk")
    parser.add_argument("--conservative", action="store_true", help="use upper nominal Wilson bound for exploratory selection")
    parser.add_argument("--output", type=Path, help="write JSON to a new file rather than stdout")
    parser.add_argument("--groups", type=Path,
                        help="CSV with id,group; report subgroups of the evaluated data (holdout when --heldout is used)")
    args = parser.parse_args(argv)
    try:
        if args.heldout is not None:
            if args.target_risk is None:
                raise ValueError("--heldout requires --target-risk, not a fixed threshold")
            holdout_data = load_predictions(args.heldout)
            report = evaluate_split(load_predictions(args.csv), holdout_data,
                                    bins=args.bins, target_risk=args.target_risk,
                                    min_coverage=args.min_coverage, conservative=args.conservative)
        else:
            input_data = load_predictions(args.csv)
            report = evaluate(input_data, bins=args.bins, threshold=args.threshold,
                              target_risk=args.target_risk, min_coverage=args.min_coverage,
                              conservative=args.conservative)
        if args.groups is not None:
            if args.heldout is not None:
                # Reload is deterministic for local files; grouping never affects threshold selection.
                data = holdout_data
                subgroups = subgroup_report(data, load_groups(args.groups),
                                            report["holdout"]["policy"], bins=args.bins)
                subgroups["evaluated_on"] = "holdout"
            else:
                subgroups = subgroup_report(input_data, load_groups(args.groups),
                                            report["policy"], bins=args.bins)
            report["subgroups"] = subgroups
        payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.output:
            with args.output.open("x", encoding="utf-8") as file:
                file.write(payload)
        else:
            sys.stdout.write(payload)
    except (ValueError, OSError, csv.Error) as exc:
        parser.exit(2, f"error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
