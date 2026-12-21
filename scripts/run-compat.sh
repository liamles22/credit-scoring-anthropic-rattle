#!/bin/sh
# Linux Rust-dialect compatibility runner for macOS Docker. Project files
# retain their host paths inside the container.
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
if [ ! -x "$root/build/rust/credit_scoring" ]; then
  echo "Build the compatibility executable with scripts/rust-smoke.sh in Docker first." >&2
  exit 1
fi
exec docker run --rm -v "$root:$root" -w "$root" rust:1.85-slim "$root/build/rust/credit_scoring" "$@"
