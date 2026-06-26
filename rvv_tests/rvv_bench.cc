// RVSPOC S2605 — kernel microbenchmark (throughput of the shipped kernels).
//
// Reports CRC32C (Zbc clmul vs a scalar slice-by-4 table) and XXH3 throughput.
// This is the *kernel-level* speedup; end-to-end db_bench / RocketMQ numbers are
// produced by bench_db_bench.sh / bench_rocketmq.sh.

#include <cstdint>
#include <cstdio>
#include <ctime>
#include <vector>

#include "rocksdb/rocksdb_namespace.h"
// Include unconditionally: it *defines* HAVE_RISCV_CRC32C on RISC-V+Zbc.
#include "util/crc32c_riscv.h"
#include "util/xxph3.h"
#ifdef HAVE_RISCV_CRC32C
using namespace ROCKSDB_NAMESPACE;
#endif

static double now() {
  timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec / 1e9;
}

#ifdef HAVE_RISCV_CRC32C
// scalar slice-by-4 CRC32C reference (the "scalar baseline" path)
static uint32_t t0[256], t1[256], t2[256], t3[256];
static void crc_init() {
  for (uint32_t i = 0; i < 256; i++) {
    uint32_t c = i;
    for (int k = 0; k < 8; k++)
      c = (c >> 1) ^ (0x82F63B78u & (uint32_t)(-(int32_t)(c & 1)));
    t0[i] = c;
  }
  for (uint32_t i = 0; i < 256; i++) {
    uint32_t c = t0[i];
    t1[i] = (c >> 8) ^ t0[c & 0xff];
    c = t1[i];
    t2[i] = (c >> 8) ^ t0[c & 0xff];
    c = t2[i];
    t3[i] = (c >> 8) ^ t0[c & 0xff];
  }
}
static uint32_t crc_scalar(uint32_t crc, const uint8_t* p, size_t n) {
  crc = ~crc;
  while (n >= 4) {
    uint32_t v;
    __builtin_memcpy(&v, p, 4);
    crc ^= v;
    crc = t3[crc & 0xff] ^ t2[(crc >> 8) & 0xff] ^ t1[(crc >> 16) & 0xff] ^
          t0[(crc >> 24) & 0xff];
    p += 4;
    n -= 4;
  }
  while (n--) crc = (crc >> 8) ^ t0[(crc ^ *p++) & 0xff];
  return ~crc;
}
#endif

int main() {
  const size_t N = 1 << 20;  // 1 MiB
  std::vector<uint8_t> buf(N);
  for (size_t i = 0; i < N; i++) buf[i] = (uint8_t)(i * 131 + 7);
  volatile uint64_t sink = 0;
  const int reps = 200;

#ifdef HAVE_RISCV_CRC32C
  crc_init();
  double t = now();
  for (int r = 0; r < reps; r++) sink ^= crc_scalar(0, buf.data(), N);
  double ts = now() - t;
  t = now();
  for (int r = 0; r < reps; r++) sink ^= crc32c::crc32c_riscv(0, buf.data(), N);
  double tc = now() - t;
  double mb = (double)reps * N / 1e6;
  printf("CRC32C  : scalar table %.0f MB/s   Zbc clmul %.0f MB/s   (%.2fx)\n",
         mb / ts, mb / tc, ts / tc);
#else
  printf("CRC32C  : Zbc path absent on this host (scalar only)\n");
#endif

  // XXH3 throughput (active backend = XXPH_VECTOR; on RISC-V this is RVV).
  std::vector<uint8_t> big(8192);
  for (size_t i = 0; i < big.size(); i++) big[i] = (uint8_t)(i * 31 + 1);
  double tstart = now();
  for (int r = 0; r < 300000; r++) sink ^= XXPH3_64bits(big.data(), big.size());
  double tx = now() - tstart;
  printf("XXH3    : %.0f MB/s on 8KB (backend XXPH_VECTOR=%d)  (sink=%llx)\n",
         (double)300000 * big.size() / 1e6 / tx, (int)XXPH_VECTOR,
         (unsigned long long)sink);
  return 0;
}
