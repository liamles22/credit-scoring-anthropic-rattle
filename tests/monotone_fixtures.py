#!/usr/bin/env python3
"""Verify the synthetic full-configuration model certificates."""
import csv
import pathlib
import subprocess
import sys
import tempfile

binary = pathlib.Path(sys.argv[1]).resolve(strict=True)
fixtures = pathlib.Path(__file__).resolve().parent / "fixtures" / "monotone"

with tempfile.TemporaryDirectory() as directory:
    for name in ("lightgbm_monotone", "catboost_monotone"):
        report = pathlib.Path(directory) / f"{name}.csv"
        subprocess.run(
            [str(binary), "verify-monotone", str(fixtures / f"{name}.tree.csv"),
             str(fixtures / "directions.csv"), str(report)], check=True,
        )
        with report.open(newline="") as file:
            rows = list(csv.DictReader(file))
        assert len(rows) == 22
        assert all(row["status"] == "certified" and int(row["failed_pairs"]) == 0 for row in rows)
        pairs = sum(int(row["leaf_pairs_checked"]) for row in rows)
        print(f"{name}: {len(rows)} directions certified across {pairs:,} leaf pairs.")
