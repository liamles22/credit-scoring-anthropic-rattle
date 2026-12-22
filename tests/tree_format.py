#!/usr/bin/env python3
"""Exercise the portable tree format independently of LightGBM/CatBoost."""
import csv
import pathlib
import subprocess
import sys
import tempfile

binary = str(pathlib.Path(sys.argv[1]).resolve())


def run(*args, ok=True):
    result = subprocess.run([binary, *map(str, args)], text=True, capture_output=True)
    if (result.returncode == 0) != ok:
        raise AssertionError(result.stdout + result.stderr)


with tempfile.TemporaryDirectory() as temp:
    root = pathlib.Path(temp)
    model = root / "tree.csv"
    records = [
        ["credit-tree-v1", "fixture", 1, 0, 1],
        ["feature", 0, "dti", "number"],
        ["rule", 0, "lgb_num", 0, 20, "NaN", "true"],
        ["tree", 0],
        ["node", 0, 0, 0, 1, 2],
        ["leaf", 0, 1, -2],
        ["leaf", 0, 2, 2],
    ]
    with model.open("w", newline="") as file:
        csv.writer(file).writerows(records)
    input_path = root / "sample.csv"
    input_path.write_text("dti\n10\n30\nNA\n20\n")
    output = root / "score.csv"
    run("score-tree", model, input_path, output, 1500)
    with output.open(newline="") as file:
        scored = list(csv.DictReader(file))
    assert [float(row["raw_margin"]) for row in scored] == [-2, 2, -2, -2]
    assert [row["approved"] for row in scored] == ["true", "false", "true", "true"]
    run("score-tree", model, input_path, output, 1500, ok=False)
    # Backward edge, out-of-bounds edge, duplicate child and unknown feature.
    for i, bad in enumerate([
        ["node", 0, 0, 0, 0, 2],
        ["node", 0, 0, 0, 1, 99],
        ["node", 0, 0, 0, 1, 1],
        ["feature", 0, "loan_status", "number"],
    ]):
        malformed = [record.copy() for record in records]
        malformed[4 if bad[0] == "node" else 1] = bad
        invalid = root / f"invalid_{i}.csv"
        with invalid.open("w", newline="") as file:
            csv.writer(file).writerows(malformed)
        run("score-tree", invalid, input_path, root / f"bad_{i}.csv", 1500, ok=False)
    train = root / "train.csv"
    test = root / "test.csv"
    oot = root / "oot.csv"
    for path, year in [(train, 2015), (test, 2016), (oot, 2017)]:
        path.write_text(f"issue_d,dti,target\n{year}-01,10,0\n{year}-02,30,1\n")
    validation = root / "validation"
    run("validate-tree", model, train, test, oot, validation)
    with (validation / "metrics.csv").open(newline="") as file:
        metrics = list(csv.DictReader(file))
    assert len(metrics) == 3 and all(float(row["auc"]) == 1 for row in metrics)
    direction = root / "direction.csv"
    direction.write_text("feature,direction\ndti,1\n")
    cert = root / "monotonicity.csv"
    run("verify-monotone", model, direction, cert)
    with cert.open(newline="") as file:
        result = list(csv.DictReader(file))
    assert result[0]["status"] == "certified"
    direction.write_text("feature,direction\ndti,-1\n")
    failed = root / "failed_monotonicity.csv"
    run("verify-monotone", model, direction, failed, ok=False)
    assert "inconclusive" in failed.read_text()
    print("Portable tree scoring, validation, monotonicity and malformed-edge tests passed.")
