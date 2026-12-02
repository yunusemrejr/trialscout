#!/usr/bin/env bash
# Builds the C core, the C++ learning code and the kernel test with clang++
# AddressSanitizer + UndefinedBehaviorSanitizer and runs it. Exit code 0 = clean.
# The shared numerics headers come from PLANTBENCH_INCLUDE, or ../plantbench/include.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
inc="${PLANTBENCH_INCLUDE:-$here/../plantbench/include}"
out="$(mktemp -d)"
trap 'rm -rf "$out"' EXIT

cc="${CLANG:-clang}"
cxx="${CLANGXX:-clang++}"
san="-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer"

# C99 with the strictest warnings, then C++17.
$cc -std=c99 -Wall -Wextra -pedantic -Werror -O1 -g $san -c "$here/core/trialscout_core.c" -o "$out/core.o"
$cxx -std=c++17 -Wall -Wextra -pedantic -Werror -O1 -g $san -I"$inc" -c "$here/ml/trialscout_ml.cpp" -o "$out/ml.o"
$cxx -std=c++17 -Wall -Wextra -pedantic -Werror -O1 -g $san -c "$here/tests/kernel_test.cpp" -o "$out/test.o"
$cxx $san "$out/core.o" "$out/ml.o" "$out/test.o" -o "$out/kernel_test"
ASAN_OPTIONS=detect_leaks=1:abort_on_error=0 UBSAN_OPTIONS=print_stacktrace=1 "$out/kernel_test"
