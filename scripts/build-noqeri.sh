#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
DEFAULT_COMPILER=$(command -v noqeri || true)
if [[ -z "$DEFAULT_COMPILER" && -x "$ROOT/../Noqeri/build/noqeri" ]]; then
  DEFAULT_COMPILER="$ROOT/../Noqeri/build/noqeri"
fi
COMPILER=${1:-$DEFAULT_COMPILER}
OUT=${2:-$ROOT/build-noqeri}

if [[ -z "$COMPILER" || ! -x "$COMPILER" ]]; then
  echo "Noqeri compiler not found; pass its path as argument 1" >&2
  exit 2
fi

mkdir -p "$OUT"

echo "=== [1/3] Compiling Sthen Noqeri core -> C11 ==="
t0=$(date +%s%N)
"$COMPILER" emit-c "$ROOT/src/sthen_core.noqeri" "$OUT/sthen_noqeri.c" -O3
cc -std=c11 -O3 -fPIC -DNOQERI_NO_MAIN -c "$OUT/sthen_noqeri.c" -o "$OUT/sthen_noqeri.o"
cc -std=c11 -O3 -fPIC -I"$ROOT/include" -c "$ROOT/src/host_abi.c" -o "$OUT/host_abi.o"
cc -std=c11 -O3 -fPIC -I"$ROOT/include" -c "$ROOT/src/host_formats.c" -o "$OUT/host_formats.o"
t1=$(date +%s%N)
echo "Noqeri emit-c + C11 compile time: $(( (t1 - t0) / 1000000 )) ms"

LIBS=(-lm -ldl -lpthread -lbrotlienc -lbrotlidec)

echo "=== [2/3] Linking libsthen.so & sthen CLI ==="
cc -shared "$OUT/sthen_noqeri.o" "$OUT/host_abi.o" "$OUT/host_formats.o" "${LIBS[@]}" -o "$OUT/libsthen.so"
cc -std=c11 -O3 -I"$ROOT/include" "$ROOT/src/sthen_cli.c"     "$OUT/sthen_noqeri.o" "$OUT/host_abi.o" "$OUT/host_formats.o" "${LIBS[@]}" -o "$OUT/sthen"

echo "=== [3/3] Running qualification tests ==="
c++ -std=c++17 -O3 -I"$ROOT/include" "$ROOT/tests/sthen_test.cpp"     "$OUT/sthen_noqeri.o" "$OUT/host_abi.o" "$OUT/host_formats.o" "${LIBS[@]}" -o "$OUT/sthen_test"
"$OUT/sthen_test"

c++ -std=c++17 -O3 -I"$ROOT/include" "$ROOT/tests/noqeri_parity_test.cpp"     "$OUT/sthen_noqeri.o" "$OUT/host_abi.o" "$OUT/host_formats.o" "${LIBS[@]}" -o "$OUT/noqeri_parity_test"
"$OUT/noqeri_parity_test"
