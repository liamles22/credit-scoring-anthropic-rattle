#!/usr/bin/env python3
"""Train real engine fixtures and compare Rattle tree scorer PD/raw margins."""
import argparse
import csv
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import catboost
import lightgbm
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from export_tree_model import convert_catboost, convert_lightgbm  # noqa: E402


def compare(runner, model, input_path, output_path, raw, pd):
    subprocess.run([*runner, "score-tree", str(model.relative_to(ROOT)), str(input_path.relative_to(ROOT)),
                    str(output_path.relative_to(ROOT)), "1500"], cwd=ROOT, check=True)
    with output_path.open(newline="") as file:
        scored = list(csv.DictReader(file))
    assert len(scored) == len(pd)
    for i, row in enumerate(scored):
        assert int(row["row"]) == i + 1
        assert math.isclose(float(row["raw_margin"]), float(raw[i]), rel_tol=0, abs_tol=1e-10), (i, row, raw[i])
        assert math.isclose(float(row["pd"]), float(pd[i]), rel_tol=0, abs_tol=1e-10), (i, row, pd[i])
        bps = int(row["pd_bps"])
        assert 0 <= bps <= 10000 and (row["approved"] == "true") == (bps <= 1500)
    print(f"{model.stem}: {len(scored)} predictions match, maximum PD error "
          f"{max(abs(float(x['pd']) - float(y)) for x, y in zip(scored, pd)):.3g}")


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", help="Native verified or Rust-compatible binary path")
    parser.add_argument("--docker", action="store_true", help="Use the local Docker compatibility build")
    args = parser.parse_args()
    if args.docker == bool(args.binary):
        parser.error("Choose --docker or --binary")
    if args.docker:
        runner = ["docker", "run", "--rm", "-v", f"{ROOT}:/work", "-w", "/work", "rust:1.85-slim",
                  "./build/rust/credit_scoring"]
    else:
        runner = [str(Path(args.binary).resolve())]

    rng = np.random.default_rng(42)
    categories = ["A", "B", "abcdefgh1234567890", "длинная-категория-тест", "X" * 50,
                  "Y" * 90, "(Missing)"]
    n = 1600
    code = rng.integers(0, len(categories), n)
    home = rng.integers(0, 3, n)
    x = pd.DataFrame({"purpose": np.array(categories)[code], "home_ownership": np.array(["OWN", "RENT", "MORTGAGE"])[home],
                      "dti": rng.normal(20, 10, n), "annual_inc": rng.normal(60000, 17000, n)})
    x.loc[np.arange(0, n, 11), "dti"] = np.nan
    y = ((code % 2 == 0) ^ (home == 1) ^ (x["annual_inc"].to_numpy() > 70000)).astype(int)
    probe = x.iloc[:180].copy()
    probe.loc[0, "purpose"] = "never-seen-before"
    probe.loc[1, "purpose"] = "未知类别"
    probe.loc[2, "dti"] = 0.0
    probe.loc[3, "dti"] = np.nan
    probe.loc[4, "annual_inc"] = np.nan
    probe.loc[5, "purpose"] = "(Missing)"

    (ROOT / "build").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "build") as directory:
        directory = Path(directory)
        probe_csv = directory / "probe.csv"
        probe.to_csv(probe_csv, index=False)
        # Native categorical split codes, including unknown/missing categories.
        levels = {"purpose": categories, "home_ownership": ["OWN", "RENT", "MORTGAGE"]}

        def encode(frame):
            result = frame.copy()
            for field, names in levels.items():
                result[field] = result[field].map({name: i for i, name in enumerate(names)})
            return result

        for zero_missing in (False, True):
            train = lightgbm.Dataset(encode(x), label=y, categorical_feature=list(levels))
            fitted = lightgbm.train({"objective": "binary", "num_leaves": 12, "min_data_in_leaf": 15,
                                     "num_threads": 2, "verbosity": -1, "zero_as_missing": zero_missing,
                                     "feature_pre_filter": False, "sigmoid": 1.3},
                                    train, num_boost_round=15)
            name = f"lightgbm_zero_{zero_missing}"
            model = directory / f"{name}.csv"
            convert_lightgbm(fitted.dump_model(), name, levels).write(model)
            compare(runner, model, probe_csv, directory / f"{name}_scores.csv",
                    fitted.predict(encode(probe), raw_score=True), fitted.predict(encode(probe)))

        # One-hot and CTR categorical models, including asymmetric trees.
        train = catboost.Pool(x, label=y, cat_features=["purpose", "home_ownership"])
        test = catboost.Pool(probe, cat_features=["purpose", "home_ownership"])
        cases = [
            ("onehot", {"one_hot_max_size": 20, "nan_mode": "Max"}),
            ("ctr", {"one_hot_max_size": 1, "max_ctr_complexity": 2}),
            ("asymmetric", {"one_hot_max_size": 1, "grow_policy": "Depthwise"}),
        ]
        for name, options in cases:
            fitted = catboost.CatBoostClassifier(iterations=18, depth=4, thread_count=2, verbose=False,
                                                random_seed=42, allow_writing_files=False, **options)
            fitted.fit(train)
            # Exercise CatBoost scale/bias semantics.
            fitted.set_scale_and_bias(0.85, 0.15)
            exported = directory / f"{name}.json"
            fitted.save_model(str(exported), format="json", pool=train)
            document = json.loads(exported.read_text())
            model = directory / f"catboost_{name}.csv"
            converted = convert_catboost(document, f"catboost_{name}", "(Missing)")
            converted.write(model)
            if name == "onehot":
                assert any("cat_onehot" in rule for rule in converted.rules)
            else:
                assert converted.ctrs, "Fixture must exercise CatBoost CTRs"
            compare(runner, model, probe_csv, directory / f"{name}_scores.csv",
                    fitted.predict(test, prediction_type="RawFormulaVal"), fitted.predict_proba(test)[:, 1])


if __name__ == "__main__":
    run()
