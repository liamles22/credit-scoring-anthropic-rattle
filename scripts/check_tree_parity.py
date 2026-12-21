#!/usr/bin/env python3
"""Compare exported forest predictions with an original prediction CSV."""
import argparse
import csv
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="Original prediction table with a column for each model")
    parser.add_argument("predictions", type=Path, nargs="+")
    parser.add_argument("--tolerance", type=float, default=1e-10)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if not math.isfinite(args.tolerance) or args.tolerance < 0:
        parser.error("Tolerance must be finite and nonnegative")
    with args.reference.open(newline="") as file:
        reference = list(csv.DictReader(file))
    report = []
    failed = False
    for prediction_file in args.predictions:
        with prediction_file.open(newline="") as file:
            scored = list(csv.DictReader(file))
        if not scored or len(scored) != len(reference):
            raise ValueError(f"{prediction_file}: prediction count mismatch")
        name = scored[0]["model"]
        errors = []
        for i, (actual, expected) in enumerate(zip(scored, reference), start=1):
            if actual["model"] != name or int(actual["row"]) != i:
                raise ValueError(f"{prediction_file}: model or row order mismatch")
            error = abs(float(expected[name]) - float(actual["pd"]))
            if not math.isfinite(error):
                raise ValueError("Non-finite probability difference")
            errors.append(error)
        mismatches = sum(e > args.tolerance for e in errors)
        failed |= mismatches != 0
        report.append({"model": name, "rows": len(errors), "max_abs_pd_error": max(errors),
                       "tolerance": args.tolerance, "mismatches": mismatches})
        print(f"{name}: {len(errors)} rows, max absolute PD error {max(errors):.3g}, mismatches {mismatches}")
    if args.report:
        with args.report.open("x", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(report[0]))
            writer.writeheader()
            writer.writerows(report)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
