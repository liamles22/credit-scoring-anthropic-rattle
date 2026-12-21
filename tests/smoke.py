"""Test saved-model scoring, validation metrics and policy on synthetic input."""
import csv
import math
import pathlib
import subprocess
import sys
import tempfile

binary = str(pathlib.Path(sys.argv[1]).resolve())


def run(*args, ok=True):
    result = subprocess.run([binary, *map(str, args)], text=True, capture_output=True)
    if (result.returncode == 0) != ok:
        raise AssertionError(result.stdout + result.stderr)


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


with tempfile.TemporaryDirectory() as temp:
    root = pathlib.Path(temp)
    demo = root / "demo"
    run("demo", demo)
    metrics = read(demo / "metrics.csv")
    assert len(metrics) == 9
    assert {r["sample"] for r in metrics} == {"train", "test", "oot"}
    for r in metrics:
        assert 0 <= float(r["auc"]) <= 1.0000001
        assert abs(float(r["gini"]) - (2 * float(r["auc"]) - 1)) < 1e-9
        assert math.isfinite(float(r["brier"]))
    assert len(read(demo / "oot_scored.csv")) == 1200 * 3
    assert len(read(demo / "recalibration.csv")) == 3
    model = demo / "model.model.csv"
    # Exercise a reload using the trained feature names (all can be supplied).
    sample = root / "sample.csv"
    sample.write_text("loan_amnt,annual_inc,dti,fico_range_low,purpose\n10000,50000,15,730,credit_card\n20000,40000,35,640,debt_consolidation\n")
    first = root / "first.csv"
    second = root / "second.csv"
    run("score", model, sample, first, 1500)
    run("score", model, sample, second, 1500)
    assert first.read_bytes() == second.read_bytes()
    rows = read(first)
    assert len(rows) == 6
    for r in rows:
        bps = int(r["pd_bps"])
        assert 0 <= bps <= 10000
        assert (r["approved"] == "true") == (bps <= 1500)
        assert int(r["risk_band"]) == (0 if bps <= 500 else 1 if bps <= 1500 else 2)
    run("score", model, sample, first, 1500, ok=False)
    run("score", model, sample, root / "invalid.csv", 10001, ok=False)
    run("demo", demo, ok=False)
    raw = root / "raw.csv"
    with raw.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "term", "issue_d", "last_pymnt_d", "loan_amnt", "application_type",
                         "loan_status", "total_rec_prncp", "total_rec_int", "installment",
                         "earliest_cr_line", "fico_range_low", "dti", "int_rate", "addr_state"])
        for year in (2015, 2016, 2017):
            for i in range(150):
                bad = i % 4 == 0
                writer.writerow([f"{year}-{i}", "36 months", f"Jan-{year}", "Mar-2019",
                                 10000 + 50*i, "Individual", "Charged Off" if bad else "Fully Paid",
                                 800 if bad else 10000, 0, 100, "Jan-2010",
                                 640 if bad else 740, 35 if bad else 15, 12, "CA" if i % 2 else "NY"])
            writer.writerow([f"late-{year}", "36 months", f"Jan-{year}", "Mar-2019",
                             12000, "Individual", "Charged Off", 900, 0, 100,
                             "Jan-2010", 710, 20, 12, "CA"])
        writer.writerow(["joint", "36 months", "Jan-2017", "Mar-2019", 12000, "Joint App",
                         "Fully Paid", 12000, 0, 100, "Jan-2010", 710, 20, 12, "CA"])
    prepared = root / "prepared"
    run("prepare", raw, prepared)
    train, test, oot = [read(prepared / f"{cohort}.csv") for cohort in ("train", "test", "oot")]
    assert len(train) + len(test) == 302
    assert len(oot) == 151
    assert all(r["issue_d"] == "2017-01" for r in oot)
    assert next(r for r in oot if r["id"] == "2017-0")["target"] == "1"
    assert next(r for r in oot if r["id"] == "late-2017")["target"] == "0"
    assert all("loan_status" not in r and "total_rec_prncp" not in r for r in oot)
    historical_mock = root / "historical_mock"
    run("fit", prepared / "train.csv", prepared / "test.csv", prepared / "oot.csv", historical_mock)
    assert len(read(historical_mock / "metrics.csv")) == 9
    assert len(read(historical_mock / "fairness.csv")) == 18
    run("fit", prepared / "oot.csv", prepared / "test.csv", prepared / "train.csv", root / "bad_dates", ok=False)
    print("Native pipeline smoke checks passed (Rust dialect compatibility build).")
