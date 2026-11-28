#!/usr/bin/env bash
# Usage: scripts/build.sh [Release|Debug] [extra cmake args...]
set -euo pipefail
BUILD_TYPE="${1:-Release}"; shift || true
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE="$BUILD_TYPE" "$@"
cmake --build build
ctest --test-dir build --output-on-failure
