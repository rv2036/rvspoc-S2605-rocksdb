#!/usr/bin/env bash
# RVSPOC S2605 — db_bench harness (fillrandom / readrandom / seekrandom).
# Run once per build (scalar baseline and optimized) and compare the ops/sec.
#
#   Build the two binaries first (from the repo root):
#     make clean && make -j"$(nproc)" db_bench DEBUG_LEVEL=0 DISABLE_WARNING_AS_ERROR=1
#       -> optimized (full CPU ISA: RVV + Zbc)
#     make clean && PORTABLE=rv64gc make -j"$(nproc)" db_bench DEBUG_LEVEL=0 DISABLE_WARNING_AS_ERROR=1
#       -> scalar baseline (-march=rv64gc, no vector/Zbc)
#
#   Then:  rvv_tests/bench_db_bench.sh <db_bench-binary> <label>
# Env overrides: NUM=3000000  VAL=100  DB=<dir>
set -euo pipefail
BIN="${1:?usage: bench_db_bench.sh <db_bench-binary> <label>}"
LABEL="${2:-run}"
NUM="${NUM:-3000000}"
VAL="${VAL:-100}"
DB="${DB:-/tmp/rvv_dbbench_$LABEL}"

rm -rf "$DB"
echo "== db_bench [$LABEL]  num=$NUM value_size=$VAL  bin=$BIN =="
"$BIN" --benchmarks=fillrandom,readrandom,seekrandom \
  --num="$NUM" --value_size="$VAL" --db="$DB" \
  --compression_type=none --verify_checksum=1 2>&1 |
  grep -E "fillrandom|readrandom|seekrandom"
