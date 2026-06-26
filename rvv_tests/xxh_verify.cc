// RVSPOC S2605 — XXH3 (XXPH3) scalar-vs-RVV equivalence.
//
// The XXPH3 accumulate/scramble can only have ONE active vector backend per
// translation unit, so equivalence is checked by building this file twice and
// diffing the printed digest:
//   scalar: -DXXPH_VECTOR=0     rvv: -DXXPH_VECTOR=5 (auto-selected on RISC-V)
// run_rvv_tests.sh does this automatically. A match proves the RVV accumulate
// path is byte-exact with scalar over the sampled inputs.
//
// It folds a digest of XXPH3_64bits() and ..._withSeed() over many random
// inputs, biased toward >240-byte inputs that exercise the accumulate loop.

#include <cstdint>
#include <cstdio>
#include <vector>

#include "util/xxph3.h"

int main() {
  uint64_t s = 0x123456789abcdef0ULL;
  auto rnd = [&]() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
  };
  uint64_t digest = 0xcbf29ce484222325ULL;
  std::vector<uint8_t> buf(4096);
  for (int t = 0; t < 200000; t++) {
    uint64_t r = rnd();
    size_t len = ((r & 3) == 0) ? 240 + (r >> 8) % 3600   // long: accumulate path
                                : (r >> 8) % 260;          // short paths
    for (size_t i = 0; i < len; i++) buf[i] = (uint8_t)(rnd() >> 11);
    digest = (digest ^ XXPH3_64bits(buf.data(), len)) * 0x100000001b3ULL;
    digest =
        (digest ^ XXPH3_64bits_withSeed(buf.data(), len, rnd())) *
        0x100000001b3ULL;
  }
  printf("XXPH_VECTOR=%d digest=%016llx\n", (int)XXPH_VECTOR,
         (unsigned long long)digest);
  return 0;
}
