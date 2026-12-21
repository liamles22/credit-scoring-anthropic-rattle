#!/bin/sh
# Run the official checked compiler, then exercise the verified build.
set -eu
cd "$(dirname "$0")/.."
if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
  echo "Usage: $0 /path/to/anthropics/rattle [--bootstrap]" >&2
  exit 1
fi
if [ "$(uname -s)" != Linux ] || [ "$(uname -m)" != x86_64 ]; then
  echo "The Anthropic Rattle compiler currently requires x86-64 Linux." >&2
  exit 1
fi
revision=3237c1496bb7566637d2bacf51c67d8c984d4e56
checkout=$1
if [ "${2:-}" = --bootstrap ]; then
  for tool in git rustup gcc bazel python3 bash; do
    command -v "$tool" >/dev/null || { echo "Install required tool: $tool" >&2; exit 1; }
  done
  if [ ! -e "$checkout" ]; then
    git clone https://github.com/anthropics/rattle.git "$checkout"
    git -C "$checkout" checkout "$revision"
  fi
  if [ "$(git -C "$checkout" rev-parse HEAD)" != "$revision" ]; then
    echo "Expected existing checkout at $revision" >&2
    exit 1
  fi
  checkout=$(cd "$checkout" && pwd)
  if [ ! -x "$checkout/rattle/build/rattle" ]; then
    echo "Bootstrapping upstream Rattle; allow 4–6 hours and around 32 GiB RAM."
    (cd "$checkout/antt" && rustup target add x86_64-unknown-linux-musl)
    (cd "$checkout/rattle" && ./bootstrap.sh)
  fi
elif [ "$#" -eq 2 ]; then
  echo "Unknown option: $2" >&2
  exit 1
fi
./scripts/build-rattle.sh "$checkout"
python3 tests/smoke.py bazel-bin/app/credit_scoring
python3 tests/tree_format.py bazel-bin/app/credit_scoring
echo "Checked Rattle build and executable smoke tests completed."
