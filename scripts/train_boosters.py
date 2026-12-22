#!/usr/bin/env python3
"""Train the original LightGBM/CatBoost engines and validate their exported models in Rattle."""
import argparse
import csv
import importlib.metadata
import json
import math
import subprocess
from pathlib import Path

import catboost
import lightgbm
import numpy as np
import optuna
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from export_tree_model import convert_catboost, convert_lightgbm

MISSING = {"", "NA", "NaN", "NULL"}
CAT_MISSING = "(Missing)"


def run_native(binary, *args):
    subprocess.run([str(binary), *map(str, args)], check=True)


def read_cohort(path, schema):
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    target = raw["target"].map({"0": 0, "1": 1, "non_default": 0, "default": 1})
    if target.isna().any():
        raise ValueError(f"{path}: invalid binary target")
    features = pd.DataFrame(index=raw.index)
    for name, kind in schema:
        values = raw[name]
        missing = values.str.strip().isin(MISSING)
        if kind == "number":
            cleaned = values.str.strip().str.rstrip("%")
            numeric = pd.to_numeric(cleaned.mask(missing), errors="coerce")
            if (numeric.isna() & ~missing).any() or np.isinf(numeric.to_numpy(dtype=float)).any():
                raise ValueError(f"{path}: invalid numeric feature {name}")
            features[name] = numeric
        elif kind == "categorical":
            features[name] = values.mask(missing)
        else:
            raise ValueError(f"Unknown feature kind: {kind}")
    return features, target.to_numpy(dtype=int)


def direction_map(selection, schema, supplied):
    names = {name for name, _ in schema}
    categories = {name for name, kind in schema if kind == "categorical"}
    if supplied:
        raw = json.loads(supplied.read_text(encoding="utf-8"))
        if any(name not in names or value not in (-1, 0, 1) or
               (name in categories and value != 0) for name, value in raw.items()):
            raise ValueError("Invalid monotone direction map")
        return {name: int(raw.get(name, 0)) for name, _ in schema}
    # WoE ranks have the same ordering as event rates for a fixed fitted feature.
    # This applies the original monotone-direction rule to the selected native bins.
    bins = pd.read_csv(selection)
    directions = {name: 0 for name, _ in schema}
    for name, group in bins.groupby("feature", sort=False):
        if name in categories:
            continue
        values = group.loc[group["bin"] != "Missing", "woe"].to_numpy()
        if len(values) > 1 and len(set(values)) > 1:
            rho = spearmanr(np.arange(len(values)), values).statistic
            if math.isfinite(rho):
                directions[name] = int(np.sign(rho))
    return directions


def train_and_validate(args):
    binary = args.binary.resolve(strict=True)
    train, test, oot = [path.resolve(strict=True) for path in (args.train, args.test, args.oot)]
    output = args.output.resolve()
    output.mkdir()
    schema_file = output / "training_schema.csv"
    # Check cohorts and the single Rattle origination allow-list before using Python.
    run_native(binary, "training-schema", train, test, oot, schema_file)
    with schema_file.open(newline="") as file:
        schema = [(row["feature"], row["kind"]) for row in csv.DictReader(file)]
    native = output / "native"
    run_native(binary, "fit", train, test, oot, native)
    x_train, y_train = read_cohort(train, schema)
    x_oot, y_oot = read_cohort(oot, schema)
    cat_fields = [name for name, kind in schema if kind == "categorical"]
    features = [name for name, _ in schema]
    directions = direction_map(native / "feature_selection.csv", schema, args.directions)
    directions_csv = output / "monotone_directions.csv"
    pd.DataFrame(directions.items(), columns=["feature", "direction"]).to_csv(directions_csv, index=False)
    fit_idx, stop_idx = train_test_split(np.arange(len(y_train)), test_size=0.1,
                                         stratify=y_train, random_state=args.seed)
    fit_y, stop_y = y_train[fit_idx], y_train[stop_idx]
    levels = {name: sorted(x_train.iloc[fit_idx][name].dropna().unique().tolist()) for name in cat_fields}

    def lgb_frame(frame):
        encoded = frame.copy()
        for name, values in levels.items():
            encoded[name] = pd.Categorical(encoded[name], categories=values)
        return encoded

    def cb_frame(frame):
        encoded = frame.copy()
        for name in cat_fields:
            encoded[name] = encoded[name].fillna(CAT_MISSING).astype(str)
        return encoded

    xl = lgb_frame(x_train)
    xc = cb_frame(x_train)
    xl_oot = lgb_frame(x_oot)
    xc_oot = cb_frame(x_oot)

    def lgb_model(params, monotone):
        config = dict(n_estimators=args.lightgbm_rounds, learning_rate=0.05, subsample_freq=1,
                      random_state=args.seed, verbosity=-1, n_jobs=args.threads, objective="binary",
                      metric="auc", **params)
        if monotone:
            config["monotone_constraints"] = [directions[name] for name in features]
        model = lightgbm.LGBMClassifier(**config)
        model.fit(xl.iloc[fit_idx], fit_y, eval_set=[(xl.iloc[stop_idx], stop_y)], eval_metric="auc",
                  callbacks=[lightgbm.early_stopping(args.early_stopping, verbose=False)])
        return model

    def objective(trial):
        min_child, max_child = (10, 100) if args.quick else (100, 3000)
        params = dict(num_leaves=trial.suggest_int("num_leaves", 15, 127, log=True),
                      min_child_samples=trial.suggest_int("min_child_samples", min_child, max_child, log=True),
                      colsample_bytree=trial.suggest_float("colsample_bytree", 0.3, 1.0),
                      subsample=trial.suggest_float("subsample", 0.5, 1.0),
                      reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 50, log=True))
        model = lgb_model(params, False)
        trial.set_user_attr("trees", model.best_iteration_)
        return 2.0 * roc_auc_score(stop_y, model.predict_proba(xl.iloc[stop_idx])[:, 1]) - 1.0

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=args.seed))
    study.optimize(objective, n_trials=args.trials, n_jobs=1)
    study.trials_dataframe().to_csv(output / "lightgbm_search.csv", index=False)
    (output / "lightgbm_levels.json").write_text(json.dumps(levels, indent=2), encoding="utf-8")

    def cb_model(monotone):
        config = dict(iterations=args.catboost_rounds, learning_rate=0.1, depth=6, eval_metric="AUC",
                      loss_function="Logloss", od_type="Iter", od_wait=args.early_stopping,
                      random_seed=args.seed, thread_count=args.threads, cat_features=cat_fields,
                      verbose=False, allow_writing_files=False)
        if monotone:
            config["monotone_constraints"] = {name: value for name, value in directions.items() if value}
        model = catboost.CatBoostClassifier(**config)
        return model.fit(xc.iloc[fit_idx], fit_y, eval_set=(xc.iloc[stop_idx], stop_y), use_best_model=True)

    reference = pd.DataFrame({"row": np.arange(1, len(y_oot) + 1), "target": y_oot})
    parity = []
    metrics = pd.read_csv(native / "metrics.csv").query('model == "Scorecard"').copy()
    details = {}
    for engine in ("lightgbm", "catboost"):
        for monotone in (False, True):
            name = engine + ("_monotone" if monotone else "")
            directory = output / name
            directory.mkdir()
            exported = directory / "model.tree.csv"
            print(f"Training {name}", flush=True)
            if engine == "lightgbm":
                fitted = lgb_model(study.best_params, monotone)
                fitted.booster_.save_model(str(directory / "model.txt"))
                document = fitted.booster_.dump_model()
                (directory / "model.json").write_text(json.dumps(document, allow_nan=False), encoding="utf-8")
                convert_lightgbm(document, name, levels).write(exported)
                original = fitted.predict_proba(xl_oot)[:, 1]
                raw_margin = fitted.predict(xl_oot, raw_score=True)
                iterations = fitted.best_iteration_
            else:
                fitted = cb_model(monotone)
                fitted.save_model(str(directory / "model.cbm"))
                fitted.save_model(str(directory / "model.json"), format="json")
                document = json.loads((directory / "model.json").read_text(encoding="utf-8"))
                convert_catboost(document, name, CAT_MISSING).write(exported)
                original = fitted.predict_proba(xc_oot)[:, 1]
                raw_margin = fitted.predict(xc_oot, prediction_type="RawFormulaVal")
                iterations = fitted.tree_count_

            reference[name] = original
            scored_path = directory / "oot_scored.csv"
            run_native(binary, "score-tree", exported, oot, scored_path, 1500)
            scored = pd.read_csv(scored_path)
            if len(scored) != len(original) or not np.array_equal(scored["row"].to_numpy(), reference["row"].to_numpy()):
                raise ValueError(f"{name}: scoring row order/count mismatch")
            error_pd = float(np.max(np.abs(scored["pd"].to_numpy() - original)))
            error_margin = float(np.max(np.abs(scored["raw_margin"].to_numpy() - raw_margin)))
            if not math.isfinite(error_pd) or not math.isfinite(error_margin) or max(error_pd, error_margin) > 1e-10:
                raise ValueError(f"{name}: exported inference failed parity: PD {error_pd}, raw margin {error_margin}")
            parity.append(dict(model=name, rows=len(original), max_abs_pd_error=error_pd,
                               max_abs_margin_error=error_margin, tolerance=1e-10))
            if monotone and any(directions.values()):
                run_native(binary, "verify-monotone", exported, directions_csv, directory / "monotonicity.csv")
            run_native(binary, "validate-tree", exported, train, test, oot, directory / "validation")
            validation = pd.read_csv(directory / "validation/metrics.csv")
            oot_gini = float(validation.loc[validation["sample"] == "oot", "gini"].iloc[0])
            if abs(oot_gini - (2 * roc_auc_score(y_oot, original) - 1)) > 1e-10:
                raise ValueError(f"{name}: native OOT Gini disagrees with original predictions")
            metrics = pd.concat([metrics, validation], ignore_index=True)
            details[name] = {"iterations": int(iterations), "monotone": monotone,
                             "oot_rows": len(original), "engine": engine}

    reference.to_csv(output / "original_oot_predictions.csv", index=False)
    pd.DataFrame(parity).to_csv(output / "prediction_parity.csv", index=False)
    metrics.to_csv(output / "model_comparison.csv", index=False)
    manifest = dict(seed=args.seed, quick=args.quick, training_rows=len(y_train), fit_rows=len(fit_idx),
                    early_stop_rows=len(stop_idx), oot_rows=len(y_oot), features=features, categorical=cat_fields,
                    directions=directions, direction_source=str(args.directions) if args.directions else "native_scorecard",
                    lightgbm_best_params=study.best_params, lightgbm_trials=args.trials,
                    lightgbm_rounds=args.lightgbm_rounds, catboost_rounds=args.catboost_rounds,
                    early_stopping=args.early_stopping, models=details,
                    packages={name: importlib.metadata.version(name) for name in
                              ("lightgbm", "catboost", "optuna", "numpy", "pandas", "scikit-learn", "scipy")})
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(metrics.loc[metrics["sample"] == "oot", ["model", "loans", "gini", "ks", "brier"]].to_string(index=False))
    print(f"Completed original-engine training and Rattle validation: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True, help="Checked Rattle executable or a compatibility build")
    parser.add_argument("train", type=Path)
    parser.add_argument("test", type=Path)
    parser.add_argument("oot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--trials", type=int)
    parser.add_argument("--lightgbm-rounds", type=int)
    parser.add_argument("--catboost-rounds", type=int)
    parser.add_argument("--early-stopping", type=int)
    parser.add_argument("--directions", type=Path, help="Optional original study direction map JSON")
    parser.add_argument("--quick", action="store_true", help="Small synthetic smoke-run settings")
    args = parser.parse_args()
    defaults = (2, 40, 40, 5) if args.quick else (25, 5000, 3000, 100)
    for option, default in zip(("trials", "lightgbm_rounds", "catboost_rounds", "early_stopping"), defaults):
        if getattr(args, option) is None:
            setattr(args, option, default)
        if getattr(args, option) < 1:
            parser.error(f"{option} must be positive")
    if args.threads < 1:
        parser.error("threads must be positive")
    train_and_validate(args)


if __name__ == "__main__":
    main()
