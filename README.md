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

## Credit policy contracts

`policy/src/lib.rt` defines AnTT contracts for mathematical properties of the integer policy:

- PD bounded to 0–10,000 basis points.
- Approval requires in-range PD and cutoff and PD at or below the cutoff.
- Risk band is in 0–2 with explicitly specified boundaries.
- The 12-month default rule for a bad status checks no more than eight paid instalments (the original study adds one missed instalment and three months past due).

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

The output directory must be new. Required scoring features are listed in `feature_selection.csv`. The program supports the 78 original audited features. Other data columns are excluded from model fitting. `issue_d` (ISO YYYY-MM), `id`, `addr_state`, `sub_grade` and `int_rate` are optional audit/diagnostic columns. When dates or IDs are absent, temporal separation or disjointness must be established by upstream preparation.

## Compatibility run on macOS

Run the computational implementation in Docker on a Mac, using the Rust-compatible dialect while an official Rattle Linux toolchain is unavailable:

```sh
docker run --rm -v "$PWD:/work" -w /work rust:1.85-slim sh -c \
  'apt-get update -qq && apt-get install -y -qq --no-install-recommends python3 >/dev/null && ./scripts/rust-smoke.sh'
docker run --rm -v "$PWD:/work" -w /work rust:1.85-slim \
  ./build/rust/credit_scoring demo output-demo
```

The smoke script exercises synthetic training, metrics, model reload, score output, raw target construction, OOT chronology and duplicate output rejection.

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

NativeBoost and NativeBoostMonotoneWoE are small dependency-free gradient-boosted stump implementations; they have monotonic constraints in WoE coordinates. The original LightGBM/CatBoost training engines, exact feature selection, hyperparameter search, significance tests and all preregistered experiments have not been ported. The deterministic development split uses a different random sequence, the target reconstruction is an approximation as in the source study, and the native model training stores prepared rows in memory. Historical Lending Club results have not been reproduced. Business profit uses fixed simplified assumptions from the original research where amount and interest rate are present. The policy contracts do not establish predictive accuracy or regulatory compliance.

Rattle and AnTT are experimental research software with an incomplete toolchain and known proof-system gaps. This is research code, and the model and proof system require independent validation before any operational use.
