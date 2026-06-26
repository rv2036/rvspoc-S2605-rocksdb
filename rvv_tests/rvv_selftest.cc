// RVSPOC S2605 — RVV/Zbc kernel correctness self-test.
//
// Exercises the ACTUAL shipped kernels (it includes the real headers and links
// the real crc32c_riscv.cc), asserting each is bit-exact with a scalar
// reference over randomized inputs. On a non-RISC-V host the vector/Zbc kernels
// are absent, so those checks are skipped and only the portable FetchMaxRelaxed
// fallback is exercised.
//
// Build/run: see rvv_tests/run_rvv_tests.sh (or the command in the report).

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#include "util/atomic.h"        // RelaxedAtomic::FetchMaxRelaxed (amomaxu on RV)
#include "util/riscv_simd.h"    // CommonPrefixLength / Memcmp / FastLocalBloomProbe
// Include unconditionally: this header *defines* HAVE_RISCV_CRC32C on a
// RISC-V+Zbc target (guarding the include with the macro would skip it forever).
#include "util/crc32c_riscv.h"  // crc32c_riscv() (Zbc clmul)

using namespace ROCKSDB_NAMESPACE;

static uint64_t g_seed = 0x9e3779b97f4a7c15ULL;
static uint32_t rnd() {
  g_seed ^= g_seed << 13;
  g_seed ^= g_seed >> 7;
  g_seed ^= g_seed << 17;
  return static_cast<uint32_t>(g_seed >> 11);
}

static int g_fail = 0;
#define CHECK(name, cond)                                       \
  do {                                                          \
    if (!(cond)) {                                              \
      printf("  [FAIL] %s\n", name);                            \
      g_fail++;                                                 \
    } else {                                                    \
      printf("  [ OK ] %s\n", name);                            \
    }                                                           \
  } while (0)

// ---- scalar references ----
static size_t ref_common_prefix(const char* a, const char* b, size_t n) {
  size_t i = 0;
  for (; i < n; i++)
    if (a[i] != b[i]) break;
  return i;
}
static int ref_memcmp_sign(const char* a, const char* b, size_t n) {
  int r = memcmp(a, b, n);
  return (r > 0) - (r < 0);
}
#ifdef ROCKSDB_RISCV_RVV
static bool ref_bloom_probe(uint32_t h, int np, const char* line) {
  for (int i = 0; i < np; ++i, h *= uint32_t{0x9e3779b9}) {
    int bitpos = h >> (32 - 9);
    if ((line[bitpos >> 3] & (char(1) << (bitpos & 7))) == 0) return false;
  }
  return true;
}
#endif
#ifdef HAVE_RISCV_CRC32C
static uint32_t ref_crc32c(uint32_t crc, const uint8_t* p, size_t n) {
  crc = ~crc;
  for (size_t i = 0; i < n; i++) {
    crc ^= p[i];
    for (int k = 0; k < 8; k++)
      crc = (crc >> 1) ^ (0x82F63B78u & (uint32_t)(-(int32_t)(crc & 1)));
  }
  return ~crc;
}
#endif

int main() {
#ifdef ROCKSDB_RISCV_RVV
  printf("RVV/Zbc kernels: ENABLED (RISC-V vector build)\n");
#else
  printf("RVV/Zbc kernels: not present on this host -- testing portable "
         "fallbacks only\n");
#endif

#ifdef ROCKSDB_RISCV_RVV
  // CommonPrefixLength + Memcmp (SST shared-prefix / key compare)
  {
    int pf = 0, mf = 0;
    std::string a, b;
    for (int t = 0; t < 200000; t++) {
      size_t n = rnd() % 300;
      a.resize(n);
      b.resize(n);
      for (size_t i = 0; i < n; i++) {
        a[i] = (char)rnd();
        b[i] = a[i];
      }
      if (n && (rnd() & 3)) {
        size_t pos = rnd() % n;
        b[pos] = (char)(b[pos] ^ (1 + (rnd() & 0xff)));
      }
      if (riscv_simd::CommonPrefixLength(a.data(), b.data(), n) !=
          ref_common_prefix(a.data(), b.data(), n))
        pf++;
      int rv = riscv_simd::Memcmp(a.data(), b.data(), n);
      if (((rv > 0) - (rv < 0)) != ref_memcmp_sign(a.data(), b.data(), n)) mf++;
    }
    CHECK("CommonPrefixLength == scalar (200k inputs)", pf == 0);
    CHECK("Memcmp == scalar (200k inputs)", mf == 0);
  }
  // FastLocalBloomProbe (Bloom bitmap lookup)
  {
    int bf = 0;
    char line[64];
    for (int t = 0; t < 300000; t++) {
      for (int i = 0; i < 64; i++) line[i] = (char)rnd();
      if (rnd() & 1)
        for (int i = 0; i < 64; i++) line[i] &= (char)rnd();
      uint32_t h = rnd();
      int np = 1 + (rnd() % 30);
      if (riscv_simd::FastLocalBloomProbe(h, np, line) !=
          ref_bloom_probe(h, np, line))
        bf++;
    }
    CHECK("FastLocalBloomProbe == scalar (300k inputs)", bf == 0);
  }
#endif  // ROCKSDB_RISCV_RVV

#ifdef HAVE_RISCV_CRC32C
  // CRC32C (Zbc clmul) vs bit-by-bit reference, all lengths + alignments
  {
    int cf = 0;
    std::vector<uint8_t> buf(9000);
    for (int t = 0; t < 20000; t++) {
      size_t off = rnd() % 8;
      size_t n = rnd() % (t < 10000 ? 260 : 9000);
      if (n + off > buf.size()) n = buf.size() - off;
      for (size_t i = 0; i < n; i++) buf[off + i] = (uint8_t)rnd();
      uint32_t want = ref_crc32c(0, buf.data() + off, n);
      uint32_t got = crc32c::crc32c_riscv(0, buf.data() + off, n);
      // chaining must also match
      size_t s = n / 3;
      uint32_t chained = crc32c::crc32c_riscv(
          crc32c::crc32c_riscv(0, buf.data() + off, s), buf.data() + off + s,
          n - s);
      if (got != want || (n >= 4 && chained != want)) cf++;
    }
    CHECK("crc32c_riscv (Zbc clmul) == reference (20k inputs, "
          "alignments+chaining)",
          cf == 0);
  }
#endif

  // FetchMaxRelaxed (amomaxu on RISC-V; CAS-loop fallback elsewhere)
  {
    // single-thread
    RelaxedAtomic<uint32_t> a{5};
    bool ok = (a.FetchMaxRelaxed(3) == 5) && (a.LoadRelaxed() == 5) &&
              (a.FetchMaxRelaxed(9) == 5) && (a.LoadRelaxed() == 9);
    CHECK("FetchMaxRelaxed single-thread", ok);
    // concurrent: final value must equal the global max pushed by all threads
    RelaxedAtomic<uint32_t> g{0};
    const int NT = 8, ITERS = 200000;
    std::vector<std::thread> ts;
    for (int i = 0; i < NT; i++) {
      ts.emplace_back([&, i] {
        for (uint32_t k = 1; k <= ITERS; k++)
          g.FetchMaxRelaxed((uint32_t)(((uint64_t)(i + 1) * 131 + k) % 4096));
      });
    }
    for (auto& t : ts) t.join();
    CHECK("FetchMaxRelaxed concurrent (8 threads) == global max (4095)",
          g.LoadRelaxed() == 4095);
  }

  printf("%s (%d failure%s)\n", g_fail ? "SELFTEST FAILED" : "SELFTEST PASSED",
         g_fail, g_fail == 1 ? "" : "s");
  return g_fail ? 1 : 0;
}
