//  Copyright (c) Meta Platforms, Inc. and affiliates.
//  This source code is licensed under both the GPLv2 (found in the
//  COPYING file in the root directory) and Apache 2.0 License
//  (found in the LICENSE.Apache file in the root directory).
//
// RISC-V Zbc (carryless-multiply) CRC32C.  See util/crc32c_riscv.h.
//
// The reduction logic is adapted from the Linux kernel clmul CRC template
// (lib/crc/riscv/crc-clmul-template.h and crc-clmul-consts.h, GPL-2.0-or-later,
// Copyright 2025 Google LLC), specialized for the reflected CRC32C polynomial
// 0x82F63B78.  RISC-V is always little-endian, so the "lsb-first" path matches
// RocksDB's on-disk CRC32C.

#include "util/crc32c_riscv.h"

#ifdef HAVE_RISCV_CRC32C

#include <cstring>

#include "rocksdb/rocksdb_namespace.h"

namespace ROCKSDB_NAMESPACE::crc32c {

namespace {

// clmul/clmulh/clmulr via inline asm so this file builds even if the global
// -march does not advertise zbc to the intrinsics headers; HAVE_RISCV_CRC32C
// already guarantees the target supports Zbc.
inline uint64_t Clmul(uint64_t a, uint64_t b) {
  uint64_t res;
  asm(".option push\n.option arch,+zbc\nclmul %0, %1, %2\n.option pop\n"
      : "=r"(res)
      : "r"(a), "r"(b));
  return res;
}
inline uint64_t Clmulh(uint64_t a, uint64_t b) {
  uint64_t res;
  asm(".option push\n.option arch,+zbc\nclmulh %0, %1, %2\n.option pop\n"
      : "=r"(res)
      : "r"(a), "r"(b));
  return res;
}
inline uint64_t Clmulr(uint64_t a, uint64_t b) {
  uint64_t res;
  asm(".option push\n.option arch,+zbc\nclmulr %0, %1, %2\n.option pop\n"
      : "=r"(res)
      : "r"(a), "r"(b));
  return res;
}

// Constants for least-significant-bit-first CRC-32 with G(x) reflected as
// 0x82F63B78 (CRC32C / Castagnoli), 64-bit "unsigned long".
constexpr uint64_t kFoldHi = 0x3743f7bd00000000ULL;  // x^191 mod G
constexpr uint64_t kFoldLo = 0x3171d43000000000ULL;  // x^127 mod G
constexpr uint64_t kBarrett1 = 0x4869ec38dea713f1ULL;  // floor(x^95 / G)
constexpr uint64_t kBarrett2 = 0x0000000082f63b78ULL;  // (G - x^32) * x^32

inline uint64_t LoadLong(const uint8_t* p) {
  uint64_t v;
  std::memcpy(&v, p, sizeof(v));  // RISC-V is little-endian: == le64
  return v;
}

// Multiply the 64-bit msgpoly by x^32 and reduce modulo G (one long of data).
inline uint32_t CrcClmulLong(uint64_t msgpoly) {
  uint64_t tmp = Clmul(msgpoly, kBarrett1);
  return static_cast<uint32_t>(Clmulr(tmp, kBarrett2));
}

inline uint64_t CrcClmulPrep(uint32_t crc, uint64_t msgpoly) {
  return msgpoly ^ crc;
}

inline uint32_t CrcClmulUpdateLong(uint32_t crc, uint64_t msgpoly) {
  return CrcClmulLong(CrcClmulPrep(crc, msgpoly));
}

// Handle 1 <= len < 8 trailing/leading bytes.
inline uint32_t CrcClmulUpdatePartial(uint32_t crc, const uint8_t* p,
                                      size_t len) {
  uint64_t msgpoly = static_cast<uint64_t>(p[0]) << (64 - 8);
  for (size_t i = 1; i < len; i++) {
    msgpoly = (msgpoly >> 8) ^ (static_cast<uint64_t>(p[i]) << (64 - 8));
  }
  if (len >= sizeof(uint32_t)) {
    msgpoly ^= static_cast<uint64_t>(crc) << (64 - 8 * len);
    return CrcClmulLong(msgpoly);
  }
  msgpoly ^= static_cast<uint64_t>(crc) << (64 - 8 * len);
  return CrcClmulLong(msgpoly) ^ (crc >> (8 * len));
}

// Reflected (lsb-first) CRC32C over a raw buffer (no one's-complement).
uint32_t CrcClmul(uint32_t crc, const uint8_t* p, size_t len) {
  size_t align = reinterpret_cast<uintptr_t>(p) % sizeof(uint64_t);
  if (align && len) {
    size_t a = sizeof(uint64_t) - align;
    if (a > len) a = len;
    crc = CrcClmulUpdatePartial(crc, p, a);
    p += a;
    len -= a;
  }

  if (len >= 4 * sizeof(uint64_t)) {
    // Fold 2 longs (16 bytes) per iteration; m0/m1 are independent chains so
    // the two clmul/clmulh pairs can overlap on an out-of-order core.
    uint64_t m0 = CrcClmulPrep(crc, LoadLong(p));
    uint64_t m1 = LoadLong(p + 8);
    p += 16;
    len -= 16;
    do {
      uint64_t p0 = Clmulh(m0, kFoldHi);
      uint64_t p1 = Clmul(m0, kFoldHi);
      uint64_t p2 = Clmulh(m1, kFoldLo);
      uint64_t p3 = Clmul(m1, kFoldLo);
      m0 = (p1 ^ p3) ^ LoadLong(p);
      m1 = (p0 ^ p2) ^ LoadLong(p + 8);
      p += 16;
      len -= 16;
    } while (len >= 16);
    crc = CrcClmulLong(m0);
    crc = CrcClmulUpdateLong(crc, m1);
  }

  while (len >= sizeof(uint64_t)) {
    crc = CrcClmulUpdateLong(crc, LoadLong(p));
    p += 8;
    len -= 8;
  }
  if (len) {
    crc = CrcClmulUpdatePartial(crc, p, len);
  }
  return crc;
}

}  // namespace

uint32_t crc32c_riscv(uint32_t crc, const unsigned char* data, size_t len) {
  // Match the complemented-CRC convention used by util/crc32c.cc.
  return ~CrcClmul(~crc, data, len);
}

}  // namespace ROCKSDB_NAMESPACE::crc32c

#endif  // HAVE_RISCV_CRC32C
