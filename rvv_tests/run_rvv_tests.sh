#!/usr/bin/env bash
# RVSPOC S2605 — build and run the standalone RVV/Zbc kernel tests.
#   - rvv_selftest : bit-exact correctness of every shipped kernel vs scalar
#   - xxh_verify   : XXH3 scalar(-DXXPH_VECTOR=0) vs RVV digest must MATCH
#   - rvv_bench    : kernel throughput (CRC32C clmul vs scalar table; XXH3)
#
# Runs directly on the target board (no SSH). Env overrides:
#   CC=<compiler>   MARCH=<arch>   OUTDIR=<dir>
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
CXX="${CC:-g++}"
OUT="${OUTDIR:-/tmp/rvv_test_out}"
mkdir -p "$OUT"

# Pick -march: explicit override, else the running CPU's full ISA (riscv64),
# else a sane RVV+Zbc default, else native.
if [ -n "${MARCH:-}" ]; then
  ARCH="$MARCH"
elif [ "$(uname -m)" = "riscv64" ]; then
  ISA="$(grep -m1 -E '^isa' /proc/cpuinfo | cut -d: -f2 | tr -d ' ')"
  if [ -n "$ISA" ] && echo 'int main(){}' | "$CXX" -march="$ISA" -x c++ - -o /dev/null 2>/dev/null; then
    ARCH="$ISA"
  else
    ARCH="rv64gcv_zbc_zvbc"
  fi
else
  ARCH="native"
fi

CXXFLAGS="-O2 -std=c++20 -march=$ARCH -I$ROOT -I$ROOT/include"
echo "## CXX=$CXX  -march=$ARCH"
echo

echo "== correctness self-test =="
"$CXX" $CXXFLAGS "$HERE/rvv_selftest.cc" "$ROOT/util/crc32c_riscv.cc" \
  -pthread -o "$OUT/rvv_selftest"
"$OUT/rvv_selftest"
echo

echo "== XXH3 scalar vs RVV equivalence (digests must match) =="
"$CXX" $CXXFLAGS -DXXPH_VECTOR=0 "$HERE/xxh_verify.cc" -o "$OUT/xxh_scalar"
"$CXX" $CXXFLAGS                 "$HERE/xxh_verify.cc" -o "$OUT/xxh_rvv"
S="$("$OUT/xxh_scalar")"
R="$("$OUT/xxh_rvv")"
echo "  $S"
echo "  $R"
if [ "${S##* }" = "${R##* }" ]; then
  echo "  [ OK ] XXH3 RVV digest == scalar digest"
else
  echo "  [FAIL] XXH3 RVV digest != scalar digest"; exit 1
fi
echo

echo "== microbenchmark =="
"$CXX" $CXXFLAGS "$HERE/rvv_bench.cc" "$ROOT/util/crc32c_riscv.cc" -o "$OUT/rvv_bench"
"$OUT/rvv_bench"
