#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
if [ "$(uname -s)" != Linux ] || [ "$(uname -m)" != x86_64 ]; then
  echo 'Anthropic Rattle currently targets x86-64 Linux.' >&2
  exit 1
fi
if [ "$#" -ne 1 ]; then
  echo "Usage: $0 /path/to/anthropics/rattle (bootstrapped toolchain)" >&2
  exit 1
fi
toolchain=$(cd "$1" && pwd)
revision=3237c1496bb7566637d2bacf51c67d8c984d4e56
if [ "$(git -C "$toolchain" rev-parse HEAD)" != "$revision" ]; then
  echo "Expected Anthropic Rattle revision $revision" >&2
  exit 1
fi
if [ ! -x "$toolchain/rattle/build/rattle" ]; then
  echo "Run ./bootstrap.sh from $toolchain/rattle before building." >&2
  exit 1
fi
if [ ! -e .rattle-toolchain ]; then
  ln -s "$toolchain" .rattle-toolchain
fi
if [ "$(cd .rattle-toolchain && pwd -P)" != "$(cd "$toolchain" && pwd -P)" ]; then
  echo 'The .rattle-toolchain link points to a different checkout.' >&2
  exit 1
fi
bazel build //policy:credit_policy //app:credit_scoring
