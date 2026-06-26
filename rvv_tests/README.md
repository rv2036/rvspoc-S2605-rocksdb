# RVSPOC S2605 — RVV/Zbc tests (`rvv_tests/`)

Standalone tests and benchmark harnesses for the RISC-V optimizations. They run
**directly on the target board** (no SSH) and exercise the **actual shipped
kernels** (they include the real `util/*` headers and link `util/crc32c_riscv.cc`).

These complement the in-tree gtest `util/riscv_simd_test.cc` (part of
`make check`) and the RocksDB suites (`crc32c_test`, `bloom_test`, `block_test`,
`db_test`, `hash_test`, `inlineskiplist_test`).

| File | What it checks |
|---|---|
| `rvv_selftest.cc` | Bit-exact correctness of every kept kernel vs a scalar reference over randomized inputs: `CommonPrefixLength`, `Memcmp`, `FastLocalBloomProbe` (200k–300k inputs), `crc32c_riscv` (Zbc clmul, 20k inputs incl. alignment + chaining), and `FetchMaxRelaxed` (amomaxu, single-thread + 8-thread concurrent). |
| `xxh_verify.cc` | XXH3 (XXPH3) equivalence: built twice (`-DXXPH_VECTOR=0` scalar vs RVV) and the digests must match — proves the RVV accumulate path is byte-exact. |
| `rvv_bench.cc` | Kernel throughput: CRC32C (Zbc clmul vs scalar slice-by-4 table) and XXH3. |
| `run_rvv_tests.sh` | Builds + runs all three (auto-detects `-march` from the CPU). |
| `bench_db_bench.sh` | `db_bench` fillrandom/readrandom/seekrandom harness (run once per build, compare). |
| `rocketmq/Stress.java`, `bench_rocketmq.sh` | RocketMQ 60-minute stress load generator (TPS / p99 / OOM / corruption / loss). |

## Quick start (correctness + microbench)

```sh
rvv_tests/run_rvv_tests.sh
#   env overrides: CC=<compiler>  MARCH=<arch>  OUTDIR=<dir>
```

Expected (abridged) — every check must say `OK` / `PASSED` / digests match:

```
## CXX=g++  -march=rv64imafdcv..._zbc..._zvbc...
== correctness self-test ==
RVV/Zbc kernels: ENABLED (RISC-V vector build)
  [ OK ] CommonPrefixLength == scalar (200k inputs)
  [ OK ] Memcmp == scalar (200k inputs)
  [ OK ] FastLocalBloomProbe == scalar (300k inputs)
  [ OK ] crc32c_riscv (Zbc clmul) == reference (20k inputs, alignments+chaining)
  [ OK ] FetchMaxRelaxed single-thread
  [ OK ] FetchMaxRelaxed concurrent (8 threads) == global max (4095)
SELFTEST PASSED (0 failures)
== XXH3 scalar vs RVV equivalence (digests must match) ==
  XXPH_VECTOR=0 digest=...
  XXPH_VECTOR=5 digest=...
  [ OK ] XXH3 RVV digest == scalar digest
== microbenchmark ==
CRC32C  : scalar table ~380 MB/s   Zbc clmul ~1800 MB/s   (~4.7x)
XXH3    : ~3140 MB/s on 8KB (backend XXPH_VECTOR=5)
```

Absolute MB/s and the exact CRC ratio depend on the `-O` level and board load
(this runner uses `-O2`; the report's "2.88x, 793->2280 MB/s" figure was a
separate `-O3` microbench). The point is that the Zbc clmul path is several times
faster than the scalar table.

## db_bench (end-to-end)

```sh
# Build both binaries from the repo root, then:
rvv_tests/bench_db_bench.sh /path/to/optimized/db_bench optimized
rvv_tests/bench_db_bench.sh /path/to/baseline/db_bench  baseline
# (build commands are documented at the top of the script)
```

## RocketMQ 60-minute stress

See `docs/rocketmq_integration.md` for the full deployment, then:

```sh
export ROCKETMQ_HOME=/path/to/rocketmq-all-5.5.0-bin-release
export JAVA_HOME=/usr/lib/jvm/java-17-openjdk-riscv64
rvv_tests/bench_rocketmq.sh          # DURATION=3600 THREADS=16 MSGSIZE=1024
```

## In-tree RocksDB unit suites (debug build)

```sh
# clear ccache once if a release build ran first (avoids a stale -fno-rtti gtest-all.o)
ccache -C; rm -f third-party/gtest-1.8.1/fused-src/gtest/gtest-all.o
make -j"$(nproc)" DEBUG_LEVEL=1 DISABLE_WARNING_AS_ERROR=1 \
     riscv_simd_test crc32c_test bloom_test block_test slice_test \
     hash_test inlineskiplist_test db_test
for t in riscv_simd_test crc32c_test bloom_test block_test slice_test \
         hash_test inlineskiplist_test; do ./$t || exit 1; done
./db_test --gtest_filter=DBTest.*
```
