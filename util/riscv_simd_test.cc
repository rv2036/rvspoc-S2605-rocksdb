//  Copyright (c) Meta Platforms, Inc. and affiliates.
//  This source code is licensed under both the GPLv2 (found in the
//  COPYING file in the root directory) and Apache 2.0 License
//  (found in the LICENSE.Apache file in the root directory).
//
// Equivalence tests for the RISC-V Vector (RVV) helpers in util/riscv_simd.h.
// The vector routines must be bit-exact with their scalar references; these
// tests assert that over randomized inputs and edge cases.  On non-RISC-V (or
// non-vector) builds ROCKSDB_RISCV_RVV is undefined and the tests are skipped.

#include "port/stack_trace.h"
#include "test_util/testharness.h"
#include "util/random.h"
// Defines ROCKSDB_RISCV_RVV on RISC-V vector targets; a no-op header elsewhere.
#include "util/riscv_simd.h"

namespace ROCKSDB_NAMESPACE {

#ifdef ROCKSDB_RISCV_RVV

namespace {
// Scalar references.
size_t RefCommonPrefix(const char* a, const char* b, size_t n) {
  size_t i = 0;
  for (; i < n; i++) {
    if (a[i] != b[i]) break;
  }
  return i;
}

int RefMemcmpSign(const char* a, const char* b, size_t n) {
  int r = memcmp(a, b, n);
  return (r > 0) - (r < 0);
}

bool RefBloomProbe(uint32_t h, int num_probes, const char* line) {
  for (int i = 0; i < num_probes; ++i, h *= uint32_t{0x9e3779b9}) {
    int bitpos = h >> (32 - 9);
    if ((line[bitpos >> 3] & (char(1) << (bitpos & 7))) == 0) {
      return false;
    }
  }
  return true;
}
}  // namespace

class RiscvSimdTest : public testing::Test {};

TEST_F(RiscvSimdTest, CommonPrefixAndMemcmp) {
  Random rnd(test::RandomSeed());
  SCOPED_TRACE("seed=" + std::to_string(test::RandomSeed()));
  std::string a, b;
  for (int iter = 0; iter < 200000; iter++) {
    size_t n = rnd.Uniform(300);
    a.resize(n);
    b.resize(n);
    for (size_t i = 0; i < n; i++) {
      a[i] = static_cast<char>(rnd.Uniform(256));
      b[i] = a[i];
    }
    // Usually introduce a single mismatch so prefixes vary.
    if (n > 0 && rnd.Uniform(4) != 0) {
      size_t pos = rnd.Uniform(static_cast<int>(n));
      b[pos] = static_cast<char>(b[pos] ^ (1 + rnd.Uniform(255)));
    }
    ASSERT_EQ(RefCommonPrefix(a.data(), b.data(), n),
              riscv_simd::CommonPrefixLength(a.data(), b.data(), n));
    ASSERT_EQ(RefMemcmpSign(a.data(), b.data(), n),
              (riscv_simd::Memcmp(a.data(), b.data(), n) > 0) -
                  (riscv_simd::Memcmp(a.data(), b.data(), n) < 0));
  }
}

TEST_F(RiscvSimdTest, FastLocalBloomProbe) {
  Random rnd(test::RandomSeed());
  SCOPED_TRACE("seed=" + std::to_string(test::RandomSeed()));
  char line[64];
  for (int iter = 0; iter < 300000; iter++) {
    for (int i = 0; i < 64; i++) {
      line[i] = static_cast<char>(rnd.Uniform(256));
    }
    if (rnd.OneIn(2)) {
      for (int i = 0; i < 64; i++) {
        line[i] &= static_cast<char>(rnd.Uniform(256));  // sparser -> misses
      }
    }
    uint32_t h = rnd.Next();
    int num_probes = 1 + rnd.Uniform(30);
    ASSERT_EQ(RefBloomProbe(h, num_probes, line),
              riscv_simd::FastLocalBloomProbe(h, num_probes, line));
  }
}

#endif  // ROCKSDB_RISCV_RVV

}  // namespace ROCKSDB_NAMESPACE

int main(int argc, char** argv) {
  ROCKSDB_NAMESPACE::port::InstallStackTraceHandler();
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
