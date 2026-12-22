#!/bin/sh
# Smoke test of the same computational source using its Rust dialect.
# This does not verify the AnTT contracts.
set -eu
cd "$(dirname "$0")/.."
mkdir -p build/rust/src
sed '/^#\[total\]/d; /^ghost {/d; /^[[:space:]]*ensures /d; s/core::num::MaybeNan::<f64>::new(/(/g; s/core::num::casts::FloatCast::cast(rounded)/rounded as u32/g' policy/src/lib.rt > build/rust/policy.rs
sed '/^#!\[dialect(Rust)\]/d' app/src/main.rt > build/rust/src/main.rs
cp app/src/*.rs build/rust/src/
rustc --edition 2021 --crate-name credit_policy --crate-type rlib build/rust/policy.rs -o build/rust/libcredit_policy.rlib
rustc --edition 2021 -O --extern credit_policy=build/rust/libcredit_policy.rlib build/rust/src/main.rs -o build/rust/credit_scoring
rustc --edition 2021 --test --extern credit_policy=build/rust/libcredit_policy.rlib build/rust/src/main.rs -o build/rust/tests
build/rust/tests
rustc --edition 2021 --test --extern credit_policy=build/rust/libcredit_policy.rlib tests/policy.rs -o build/rust/policy-tests
build/rust/policy-tests
python3 tests/smoke.py build/rust/credit_scoring
python3 tests/tree_format.py build/rust/credit_scoring
python3 tests/monotone_fixtures.py build/rust/credit_scoring
