# Credit Scoring — Anthropic Rattle

Experimental native credit-risk development and validation in [Anthropic Rattle](https://github.com/anthropics/rattle), the Rust-inspired research language with AnTT contracts.

This is a separate port of [Credit Scoring Development and Validation](https://github.com/liamles22/credit-scoring-dev-and-validation). Its training algorithms are implemented from scratch with Rattle's Rust dialect. Credit policy functions use plain Rattle contracts.

## Workflow

1. Prepare Lending Club raw CSV, filter matured individual 36-month loans, reconstruct a 12-month target, export the 2013-07–2016-12 development window and separate 2017 OOT cohort.
2. Fit smoothed WoE bins and select origination-time features by IV on training data.
3. Train a logistic WoE scorecard and two native gradient-boosted stump models, one constrained to increasing risk as WoE increases.
4. Validate each model on train, test and OOT; generate AUC, Gini, KS, Brier, calibration, score PSI, threshold business metrics, optional state diagnostics and lender sub-grade benchmark.
5. Fit an intercept-only PD calibration shift on the test cohort and evaluate it on OOT.
6. Save models and score new feature CSV files with a risk band, PD basis points, score and approval decision.
7. Import trained binary LightGBM and CatBoost forests, calculate their predictions in Rattle, and validate the imported models on separate cohorts.

## Credit policy contracts

`policy/src/lib.rt` defines AnTT contracts for mathematical properties of the integer policy:

- PD bounded to 0–10,000 basis points.
- Approval requires in-range PD and cutoff and PD at or below the cutoff.
- Risk band is in 0–2 with explicitly specified boundaries.
- The 12-month default rule for a bad status checks no more than eight paid instalments (the original study adds one missed instalment and three months past due).
- A tree traversal step chooses the specified child only when it is a strictly forward in-range index, otherwise returning a sentinel. Every imported tree is checked for reachable nodes, valid forward edges and unique parentage before scoring.

The build requests proof checking for both crates. **The Anthropic proof checker and compiler have not been run on this project yet.** A compatibility smoke test compiles the same executable code with ordinary Rust after mechanically removing the contract annotations. It checks behavior only.

## Build with Anthropic Rattle

Upstream currently targets x86-64 Linux. Its documentation requires AVX2 and 16 GiB RAM to run; a full bootstrap requires 32 GiB RAM and typically takes 4–6 hours. Read the [official setup instructions](https://github.com/anthropics/rattle/tree/main/rattle) for dependencies and trusted-base limitations.

On a suitable Linux host, install the upstream prerequisites (rustup, gcc, Bazelisk as `bazel`, Bash, GNU tools) and bootstrap the pinned compiler revision:

```sh
git clone https://github.com/anthropics/rattle.git
git -C rattle checkout 3237c1496bb7566637d2bacf51c67d8c984d4e56
(cd rattle/antt && rustup target add x86_64-unknown-linux-musl)
(cd rattle/rattle && ./bootstrap.sh)
```

From this project:

```sh
./scripts/build-rattle.sh /absolute/path/to/rattle
bazel run //app:credit_scoring -- demo "$PWD/output-demo"
```

Fit on prepared CSV files with binary `target` columns (0/1 or non_default/default, as in the previous R exports):

```sh
bazel run //app:credit_scoring -- fit "$PWD/train.csv" "$PWD/test.csv" "$PWD/oot.csv" "$PWD/output-study"
```

Prepare Lending Club accepted-loan data first when needed:

```sh
bazel run //app:credit_scoring -- prepare "$PWD/accepted_2007_to_2018Q4.csv" "$PWD/prepared"
bazel run //app:credit_scoring -- fit "$PWD/prepared/train.csv" "$PWD/prepared/test.csv" "$PWD/prepared/oot.csv" "$PWD/output-study"
```

Run scoring using a saved model and a fresh output path. Supply a cutoff in integer basis points (1,500 = 15% PD).

```sh
bazel run //app:credit_scoring -- score "$PWD/output-study/model.model.csv" "$PWD/new_loans.csv" "$PWD/scored.csv" 1500
```

## Import actual LightGBM and CatBoost models

The exporter uses the original library model format or its JSON dump and emits a portable CSV tree model. Inference and validation run through the Rattle implementation. This supports ordinary binary LightGBM trees (numeric/categorical splits, missing modes, sigmoid scaling) and binary CatBoost symmetric/asymmetric trees (float, one-hot, CTR, float32 borders, missing handling, scale and bias). For CatBoost the native scorer computes its CityHash64-v1 categorical hashes and CTR projections.

```sh
# Use JSON without extra Python packages, or native .txt/.cbm with the
# corresponding Python library installed.
python3 scripts/export_tree_model.py lightgbm lightgbm.json lightgbm.tree.csv --levels levels.json
python3 scripts/export_tree_model.py catboost catboost.cbm catboost.tree.csv
bazel run //app:credit_scoring -- score-tree "$PWD/lightgbm.tree.csv" "$PWD/new_loans.csv" "$PWD/scored-tree.csv" 1500
bazel run //app:credit_scoring -- validate-tree "$PWD/lightgbm.tree.csv" "$PWD/train.csv" "$PWD/test.csv" "$PWD/oot.csv" "$PWD/imported-validation"
```

LightGBM `levels.json` maps feature names to the original training-time category strings in integer-code order. Where that mapping is omitted, categorical splits require the original numeric category codes. CatBoost accepts the original text values; adjust `--cat-missing` to the token used during training (defaults to `(Missing)` in the previous R port). Required model feature names must be in the audited origination-time feature inventory. Unsupported formats or split types fail explicitly.

To export the four boosting models from a completed previous R workflow, run the following using its R environment:

```sh
Rscript scripts/export_r_tree_models.R /path/to/completed-run /path/to/new-export
```

Then convert each generated JSON using `export_tree_model.py`, using its `.levels.json` file for each LightGBM model. The resulting models can be scored or validated by the Rattle executable without R or Python at inference time. The parity checker compares the score CSVs against the original `rattle/oot_predictions.csv` with a default absolute tolerance of 1e-10.

```sh
python3 scripts/check_tree_parity.py original/oot_predictions.csv exported/*.predictions.csv
```

### Prediction parity achieved in the compatibility build

The four original saved boosting models were compared on the same 1,129 synthetic OOT loans, with identical row order:

| Model | Rows | Maximum absolute PD error |
|---|---:|---:|
| LightGBM | 1,129 | 5.27e-16 |
| LightGBM monotone | 1,129 | 5.55e-16 |
| CatBoost | 1,129 | 5.55e-16 |
| CatBoost monotone | 1,129 | 5.55e-16 |

Additional deterministic fixtures exercise LightGBM category/missing handling and CatBoost one-hot, CTR, asymmetric trees, unknown categories, NaN handling and non-default scale/bias. Their raw margins and probabilities are compared to the original libraries by `tests/tree_parity.py`. Additionally, native train/test/OOT Gini, KS, Brier and observed/predicted PD matched the original four models within 1e-10. These comparisons were run on the Rust-dialect compatibility build and do not establish AnTT proof validity. GitHub Actions runs the synthetic smoke and original-library parity fixtures for changes to this project.

## Input and output conventions

The output directory must be new. Required scoring features are listed in `feature_selection.csv`. The program supports the 78 original audited features. Other data columns are excluded from model fitting. `issue_d` (ISO YYYY-MM), `id`, `addr_state`, `sub_grade` and `int_rate` are optional audit/diagnostic columns. When dates or IDs are absent, temporal separation or disjointness must be established by upstream preparation.

## Compatibility run on macOS

Run the computational implementation in Docker on a Mac, using the Rust-compatible dialect while an official Rattle Linux toolchain is unavailable:

```sh
docker run --rm -v "$PWD:/work" -w /work rust:1.85-slim sh -c \
  'apt-get update -qq && apt-get install -y -qq --no-install-recommends python3 >/dev/null && ./scripts/rust-smoke.sh'
docker run --rm -v "$PWD:/work" -w /work rust:1.85-slim \
  ./build/rust/credit_scoring demo output-demo
```

The smoke script exercises synthetic training, metrics, model reload, score output, raw target construction, OOT chronology, malformed tree edges and duplicate output rejection. To run the real-library parity fixtures, install numpy, pandas, lightgbm and catboost in a Python environment, then run `python3 tests/tree_parity.py --docker` from the project directory.

## Full checked build on Linux

With Git, Rustup, gcc, Bazelisk (as `bazel`), Python 3 and the official prerequisites installed, the helper can bootstrap the pinned toolchain and execute the checked build:

```sh
./scripts/verify-linux.sh /absolute/path/to/anthropics-rattle --bootstrap
```

If the compiler is already bootstrapped, omit `--bootstrap`. The script runs the official checked Bazel targets for both crates (without skipping proofs), followed by executable smoke tests. On Linux with the Python ML libraries installed, also run:

```sh
python3 tests/tree_parity.py --binary bazel-bin/app/credit_scoring
```

The formal checker has yet to run on a suitable x86-64 Linux host. The contract obligations remain open for verification until that build succeeds.

## Reports

| Output | Purpose |
|---|---|
| `metrics.csv` | AUC, Gini, KS, Brier, observed/predicted PD |
| `calibration.csv` | Fixed PD bucket calibration |
| `stability.csv` | Score PSI versus training |
| `benchmark.csv` | Lender sub-grade benchmark on eligible rows |
| `recalibration.csv` | Test-fitted intercept shift evaluated on OOT |
| `business.csv` | Threshold approval/default rates and optional illustrative profit |
| `fairness.csv` | State-level diagnostics when state is supplied |
| `feature_selection.csv` | Selected features, WoE bins, IV, coefficients |
| `model.model.csv` | Saved native models |
| `*_scored.csv` | Per-row and model PD, score, risk band and decision |

## Scope and limitations

NativeBoost and NativeBoostMonotoneWoE are small dependency-free gradient-boosted stump implementations; they have monotonic constraints in WoE coordinates. The original LightGBM/CatBoost models can now be imported for native inference and validation. Their original training engines, exact feature selection, hyperparameter search, significance tests and all preregistered experiments have not been ported. LightGBM linear leaves, averaged random forests, multiclass models and CatBoost text/embedding features fall outside the imported binary model format. The deterministic development split uses a different random sequence, the target reconstruction is an approximation as in the source study, and the native model training stores prepared rows in memory. Historical Lending Club results have not been reproduced. Business profit uses fixed simplified assumptions from the original research where amount and interest rate are present. The policy contracts do not establish predictive accuracy or regulatory compliance.

Rattle and AnTT are experimental research software with an incomplete toolchain and known proof-system gaps. This is research code, and the model and proof system require independent validation before any operational use.
