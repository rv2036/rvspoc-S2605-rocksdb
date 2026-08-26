//  Copyright (c) 2024, RISC-V International. All rights reserved.
//  This source code is licensed under both the GPLv2 (found in the
//  COPYING file in the root directory) and Apache 2.0 License
//  (found in the LICENSE.Apache file in the directory).
//
// RISC-V RVV 1.0 optimized CRC32C implementation
//
// This file provides multiple CRC32C implementations for RISC-V:
//   1. Table-based software CRC32C (crc32c_riscv / crc32c_riscv_rvv)
//      - always available when compiled with __riscv_vector
//   2. Zbc scalar clmul CRC32C (crc32c_riscv_zbc)
//      - available when compiled with __riscv_zbc
//      - ~3-4x faster than table-based, uses clmul/clmulh instructions
//      - runtime-detected via /proc/cpuinfo
//   3. Zvbc vector clmul CRC32C (placeholder)
//      - available when compiled with __riscv_zvbc
//      - uses vclmul/vclmulh vector instructions

#include "util/crc32c_riscv.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

// =========================================================================
// Section 1: Table-based software CRC32C (always available)
// =========================================================================
#if defined(HAVE_RISCV_CRC)

#include <vector>

// CRC32C polynomial (Castagnoli)

// Pre-computed CRC32C lookup table
static const uint32_t crc32c_table[256] = {
    0x00000000, 0xF26B8303, 0xE13B70F7, 0x1350F3F4,
    0xC79A971F, 0x35F1141C, 0x26A1E7E8, 0xD4CA64EB,
    0x8AD958CF, 0x78B2DBCC, 0x6BE22838, 0x9989AB3B,
    0x4D43CFD0, 0xBF284CD3, 0xAC78BF27, 0x5E133C24,
    0x105EC76F, 0xE235446C, 0xF165B798, 0x030E349B,
    0xD7C45070, 0x25AFD373, 0x36FF2087, 0xC494A384,
    0x9A879FA0, 0x68EC1CA3, 0x7BBCEF57, 0x89D76C54,
    0x5D1D08BF, 0xAF768BBC, 0xBC267848, 0x4E4DFB4B,
    0x20BD8EDE, 0xD2D60DDD, 0xC186FE29, 0x33ED7D2A,
    0xE72719C1, 0x154C9AC2, 0x061C6936, 0xF477EA35,
    0xAA64D611, 0x580F5512, 0x4B5FA6E6, 0xB93425E5,
    0x6DFE410E, 0x9F95C20D, 0x8CC531F9, 0x7EAEB2FA,
    0x30E349B1, 0xC288CAB2, 0xD1D83946, 0x23B3BA45,
    0xF779DEAE, 0x05125DAD, 0x1642AE59, 0xE4292D5A,
    0xBA3A117E, 0x4851927D, 0x5B016189, 0xA96AE28A,
    0x7DA08661, 0x8FCB0562, 0x9C9BF696, 0x6EF07595,
    0x417B1DBC, 0xB3109EBF, 0xA0406D4B, 0x522BEE48,
    0x86E18AA3, 0x748A09A0, 0x67DAFA54, 0x95B17957,
    0xCBA24573, 0x39C9C670, 0x2A993584, 0xD8F2B687,
    0x0C38D26C, 0xFE53516F, 0xED03A29B, 0x1F682198,
    0x5125DAD3, 0xA34E59D0, 0xB01EAA24, 0x42752927,
    0x96BF4DCC, 0x64D4CECF, 0x77843D3B, 0x85EFBE38,
    0xDBFC821C, 0x2997011F, 0x3AC7F2EB, 0xC8AC71E8,
    0x1C661503, 0xEE0D9600, 0xFD5D65F4, 0x0F36E6F7,
    0x61C69362, 0x93AD1061, 0x80FDE395, 0x72966096,
    0xA65C047D, 0x5437877E, 0x4767748A, 0xB50CF789,
    0xEB1FCBAD, 0x197448AE, 0x0A24BB5A, 0xF84F3859,
    0x2C855CB2, 0xDEEEDFB1, 0xCDBE2C45, 0x3FD5AF46,
    0x7198540D, 0x83F3D70E, 0x90A324FA, 0x62C8A7F9,
    0xB602C312, 0x44694011, 0x5739B3E5, 0xA55230E6,
    0xFB410CC2, 0x092A8FC1, 0x1A7A7C35, 0xE811FF36,
    0x3CDB9BDD, 0xCEB018DE, 0xDDE0EB2A, 0x2F8B6829,
    0x82F63B78, 0x709DB87B, 0x63CD4B8F, 0x91A6C88C,
    0x456CAC67, 0xB7072F64, 0xA457DC90, 0x563C5F93,
    0x082F63B7, 0xFA44E0B4, 0xE9141340, 0x1B7F9043,
    0xCFB5F4A8, 0x3DDE77AB, 0x2E8E845F, 0xDCE5075C,
    0x92A8FC17, 0x60C37F14, 0x73938CE0, 0x81F80FE3,
    0x55326B08, 0xA759E80B, 0xB4091BFF, 0x466298FC,
    0x1871A4D8, 0xEA1A27DB, 0xF94AD42F, 0x0B21572C,
    0xDFEB33C7, 0x2D80B0C4, 0x3ED04330, 0xCCBBC033,
    0xA24BB5A6, 0x502036A5, 0x4370C551, 0xB11B4652,
    0x65D122B9, 0x97BAA1BA, 0x84EA524E, 0x7681D14D,
    0x2892ED69, 0xDAF96E6A, 0xC9A99D9E, 0x3BC21E9D,
    0xEF087A76, 0x1D63F975, 0x0E330A81, 0xFC588982,
    0xB21572C9, 0x407EF1CA, 0x532E023E, 0xA145813D,
    0x758FE5D6, 0x87E466D5, 0x94B49521, 0x66DF1622,
    0x38CC2A06, 0xCAA7A905, 0xD9F75AF1, 0x2B9CD9F2,
    0xFF56BD19, 0x0D3D3E1A, 0x1E6DCDEE, 0xEC064EED,
    0xC38D26C4, 0x31E6A5C7, 0x22B65633, 0xD0DDD530,
    0x0417B1DB, 0xF67C32D8, 0xE52CC12C, 0x1747422F,
    0x49547E0B, 0xBB3FFD08, 0xA86F0EFC, 0x5A048DFF,
    0x8ECEE914, 0x7CA56A17, 0x6FF599E3, 0x9D9E1AE0,
    0xD3D3E1AB, 0x21B862A8, 0x32E8915C, 0xC083125F,
    0x144976B4, 0xE622F5B7, 0xF5720643, 0x07198540,
    0x590AB964, 0xAB613A67, 0xB831C993, 0x4A5A4A90,
    0x9E902E7B, 0x6CFBAD78, 0x7FAB5E8C, 0x8DC0DD8F,
    0xE330A81A, 0x115B2B19, 0x020BD8ED, 0xF0605BEE,
    0x24AA3F05, 0xD6C1BC06, 0xC5914FF2, 0x37FACCF1,
    0x69E9F0D5, 0x9B8273D6, 0x88D28022, 0x7AB90321,
    0xAE7367CA, 0x5C18E4C9, 0x4F48173D, 0xBD23943E,
    0xF36E6F75, 0x0105EC76, 0x12551F82, 0xE03E9C81,
    0x34F4F86A, 0xC69F7B69, 0xD5CF889D, 0x27A40B9E,
    0x79B737BA, 0x8BDCB4B9, 0x988C474D, 0x6AE7C44E,
    0xBE2DA0A5, 0x4C4623A6, 0x5F16D052, 0xAD7D5351
};

// Runtime check for RISC-V CRC support
uint32_t crc32c_riscv_runtime_check(void) {
  // For the software table-based path, always available
  return 1;
}

// Table-based software CRC32C (word-at-a-time, without table lookup loops)
uint32_t crc32c_riscv(uint32_t crc, unsigned char const* data, size_t len) {
  uint32_t c = crc ^ 0xFFFFFFFF;
  const uint8_t* p = reinterpret_cast<const uint8_t*>(data);
  size_t n = len;

  while (n >= 8) {
    uint32_t v0, v1;
    memcpy(&v0, p, 4);
    memcpy(&v1, p + 4, 4);
    c = crc32c_table[(c ^ v0) & 0xFF] ^ (c >> 8);
    c = crc32c_table[(c ^ (v0 >> 8)) & 0xFF] ^ (c >> 8);
    c = crc32c_table[(c ^ (v0 >> 16)) & 0xFF] ^ (c >> 8);
    c = crc32c_table[(c ^ (v0 >> 24)) & 0xFF] ^ (c >> 8);
    c = crc32c_table[(c ^ v1) & 0xFF] ^ (c >> 8);
    c = crc32c_table[(c ^ (v1 >> 8)) & 0xFF] ^ (c >> 8);
    c = crc32c_table[(c ^ (v1 >> 16)) & 0xFF] ^ (c >> 8);
    c = crc32c_table[(c ^ (v1 >> 24)) & 0xFF] ^ (c >> 8);
    p += 8;
    n -= 8;
  }

  while (n >= 4) {
    uint32_t v;
    memcpy(&v, p, 4);
    c = crc32c_table[(c ^ v) & 0xFF] ^ (c >> 8);
    c = crc32c_table[(c ^ (v >> 8)) & 0xFF] ^ (c >> 8);
    c = crc32c_table[(c ^ (v >> 16)) & 0xFF] ^ (c >> 8);
    c = crc32c_table[(c ^ (v >> 24)) & 0xFF] ^ (c >> 8);
    p += 4;
    n -= 4;
  }

  if (n >= 2) {
    uint16_t v;
    memcpy(&v, p, 2);
    c = crc32c_table[(c ^ v) & 0xFF] ^ (c >> 8);
    c = crc32c_table[(c ^ (v >> 8)) & 0xFF] ^ (c >> 8);
    p += 2;
    n -= 2;
  }

  if (n >= 1) {
    c = crc32c_table[(c ^ *p) & 0xFF] ^ (c >> 8);
  }

  return c ^ 0xFFFFFFFF;
}

// RVV-style software CRC32C (for backward compatibility)
// This uses the table-based approach (the old "RVV" label was misleading;
// no actual vector instructions are used here.)
uint32_t crc32c_riscv_rvv(uint32_t crc, unsigned char const* data, size_t len) {
  return crc32c_riscv(crc, data, len);
}

#endif  // HAVE_RISCV_CRC

// =========================================================================
// Section 2: Zbc scalar carry-less multiply CRC32C
// Requires: __riscv_zbc (compile-time), Zbc-capable CPU (runtime)
// Ported from Apache bRPC PR #3312 (Felix-Gong)
// =========================================================================
#if defined(HAVE_RISCV_ZBC)

#include <cstdio>
#include <cstring>

// -------------------------------------------------------------------------
// Inline assembly wrappers for Zbc instructions
// -------------------------------------------------------------------------

static inline uint64_t rv_clmul(uint64_t a, uint64_t b) {
  uint64_t result;
  __asm__ volatile("clmul %0, %1, %2" : "=r"(result) : "r"(a), "r"(b));
  return result;
}

static inline uint64_t rv_clmulh(uint64_t a, uint64_t b) {
  uint64_t result;
  __asm__ volatile("clmulh %0, %1, %2" : "=r"(result) : "r"(a), "r"(b));
  return result;
}

// -------------------------------------------------------------------------
// Bitwise CRC32C fallback for small chunks (< 64 bytes)
// Uses internal CRC state (crc ^ 0xFFFFFFFF already applied).
// -------------------------------------------------------------------------
static inline uint32_t rv_crc32c_bitwise(uint32_t crc, const uint8_t* buf,
                                         size_t len) {
  uint32_t c = crc;
  for (size_t i = 0; i < len; ++i) {
    c ^= buf[i];
    for (int k = 0; k < 8; ++k) {
      c = (c >> 1) ^ ((c & 1) ? 0x82F63B78U : 0);
    }
  }
  return c;
}

// -------------------------------------------------------------------------
// 128-bit folding helpers using carry-less multiplication
// -------------------------------------------------------------------------

// Fold a 128-bit CRC state (lo:hi) with fold constants and XOR in new data
static inline void rv_fold_pair_xor_data(uint64_t* lo, uint64_t* hi,
                                         uint64_t k0, uint64_t k1,
                                         uint64_t d0, uint64_t d1) {
  uint64_t l = rv_clmul(*lo, k0) ^ rv_clmul(*hi, k1);
  uint64_t h = rv_clmulh(*lo, k0) ^ rv_clmulh(*hi, k1);
  *lo = l ^ d0;
  *hi = h ^ d1;
}

// Fold a 128-bit CRC state with fold constants and XOR in another state
static inline void rv_fold_pair_xor_state(uint64_t* lo, uint64_t* hi,
                                          uint64_t k0, uint64_t k1,
                                          uint64_t s0, uint64_t s1) {
  uint64_t l = rv_clmul(*lo, k0) ^ rv_clmul(*hi, k1);
  uint64_t h = rv_clmulh(*lo, k0) ^ rv_clmulh(*hi, k1);
  *lo = l ^ s0;
  *hi = h ^ s1;
}

// -------------------------------------------------------------------------
// Folding constants for CRC32C (Castagnoli polynomial 0x1EDC6F41)
// x^(64*i+64) mod P(x) for i=1..4, in bit-reflected form
// -------------------------------------------------------------------------
static const uint64_t crc32c_fold_const[4] __attribute__((aligned(16))) = {
    0x00000000740eef02ULL,  // k1: fold 512->256
    0x000000009e4addf8ULL,  // k2: fold 512->256
    0x00000000f20c0dfeULL,  // k3: fold 256->128
    0x00000000493c7d27ULL   // k4: fold 256->128
};

// Barrett reduction constants for CRC32C finalization
#define RV_CRC32C_CONST_0    0x00000000dd45aab8ULL  // x^64 mod P
#define RV_CRC32C_CONST_1    0x00000000493c7d27ULL  // x^96 mod P
#define RV_CRC32C_CONST_QUO  0x0000000dea713f1ULL   // floor(x^64 / P)
#define RV_CRC32C_CONST_POLY 0x0000000105ec76f1ULL  // P(x) full
#define RV_CRC32_MASK32      0x00000000FFFFFFFFULL

// -------------------------------------------------------------------------
// Main Zbc CRC32C: 128-bit folding with 4-way parallelism, Barrett reduction
// Processes 64 bytes/iteration, requires at least 64 bytes to trigger.
// -------------------------------------------------------------------------
static uint32_t rv_crc32c_clmul(uint32_t crc, const uint8_t* buf,
                                size_t len) {
  // Convert external CRC (CRC ^ 0xFFFFFFFF) to internal register state
  crc ^= 0xFFFFFFFF;

  const uint8_t* p = buf;
  size_t n = len;

  // Small data: use bitwise fallback
  if (n < 64) {
    return rv_crc32c_bitwise(crc, p, n) ^ 0xFFFFFFFF;
  }

  // Align to 16-byte boundary
  uintptr_t mis = (uintptr_t)p & 0xF;
  if (mis) {
    size_t pre = 16 - mis;
    if (pre > n) pre = n;
    crc = rv_crc32c_bitwise(crc, p, pre);
    p += pre;
    n -= pre;
    if (n < 64) {
      return rv_crc32c_bitwise(crc, p, n) ^ 0xFFFFFFFF;
    }
  }

  // Load first 64 bytes and XOR CRC into the first 8 bytes
  uint64_t x0, x1, y0, y1, z0, z1, w0, w1;
  memcpy(&x0, p + 0, 8);
  memcpy(&x1, p + 8, 8);
  memcpy(&y0, p + 16, 8);
  memcpy(&y1, p + 24, 8);
  memcpy(&z0, p + 32, 8);
  memcpy(&z1, p + 40, 8);
  memcpy(&w0, p + 48, 8);
  memcpy(&w1, p + 56, 8);

  x0 ^= (uint64_t)crc;
  p += 64;
  n -= 64;

  const uint64_t k1 = crc32c_fold_const[0];
  const uint64_t k2 = crc32c_fold_const[1];
  const uint64_t k3 = crc32c_fold_const[2];
  const uint64_t k4 = crc32c_fold_const[3];

  // Main loop: fold 64 bytes per iteration using 128-bit folding
  while (n >= 64) {
    uint64_t d0, d1;
    memcpy(&d0, p + 0, 8);
    memcpy(&d1, p + 8, 8);
    rv_fold_pair_xor_data(&x0, &x1, k1, k2, d0, d1);
    memcpy(&d0, p + 16, 8);
    memcpy(&d1, p + 24, 8);
    rv_fold_pair_xor_data(&y0, &y1, k1, k2, d0, d1);
    memcpy(&d0, p + 32, 8);
    memcpy(&d1, p + 40, 8);
    rv_fold_pair_xor_data(&z0, &z1, k1, k2, d0, d1);
    memcpy(&d0, p + 48, 8);
    memcpy(&d1, p + 56, 8);
    rv_fold_pair_xor_data(&w0, &w1, k1, k2, d0, d1);
    p += 64;
    n -= 64;
  }

  // Reduce 4x128-bit to 1x128-bit
  rv_fold_pair_xor_state(&x0, &x1, k3, k4, y0, y1);
  rv_fold_pair_xor_state(&x0, &x1, k3, k4, z0, z1);
  rv_fold_pair_xor_state(&x0, &x1, k3, k4, w0, w1);

  // Barrett reduction: 128-bit -> 32-bit CRC
  uint64_t t4 = rv_clmul(x0, RV_CRC32C_CONST_1);
  uint64_t t3 = rv_clmulh(x0, RV_CRC32C_CONST_1);
  uint64_t t1 = x1 ^ t4;
  t4 = t1 & RV_CRC32_MASK32;
  t1 >>= 32;
  uint64_t t0 = rv_clmul(t4, RV_CRC32C_CONST_0);
  t3 = (t3 << 32) ^ t1 ^ t0;

  t4 = t3 & RV_CRC32_MASK32;
  t4 = rv_clmul(t4, RV_CRC32C_CONST_QUO);
  t4 &= RV_CRC32_MASK32;
  t4 = rv_clmul(t4, RV_CRC32C_CONST_POLY);
  t4 ^= t3;

  uint32_t c = static_cast<uint32_t>((t4 >> 32) & RV_CRC32_MASK32);

  // Handle remaining bytes
  if (n) {
    c = rv_crc32c_bitwise(c, p, n);
  }

  // Convert internal register state to external CRC
  return c ^ 0xFFFFFFFF;
}

// -------------------------------------------------------------------------
// Runtime Zbc detection via /proc/cpuinfo
// Cached after first call (C++11 thread-safe static initialization).
// -------------------------------------------------------------------------
int crc32c_riscv_zbc_enabled(void) {
  static const bool zbc_supported = []() -> bool {
    FILE* f = fopen("/proc/cpuinfo", "r");
    if (!f) return false;
    bool supported = false;
    char line[1024];
    while (fgets(line, sizeof(line), f)) {
      if (strstr(line, "isa") || strstr(line, "hart isa")) {
        const char* colon = strchr(line, ':');
        if (colon) {
          // Check for both "zbc" and "_zbc" in ISA string
          if (strstr(colon, "_zbc") || strstr(colon, "zbc")) {
            supported = true;
            break;
          }
        }
      }
    }
    fclose(f);
    return supported;
  }();
  // Only return true if we also compiled with Zbc support
#if defined(HAVE_RISCV_ZBC)
  return zbc_supported ? 1 : 0;
#else
  (void)zbc_supported;
  return 0;
#endif
}

// Entry point for Zbc-accelerated CRC32C
uint32_t crc32c_riscv_zbc(uint32_t crc, unsigned char const* data, size_t len) {
  return rv_crc32c_clmul(crc, data, len);
}

#endif  // HAVE_RISCV_ZBC

// =========================================================================
// Section 3: Zvbc vector carry-less multiply CRC32C
// Requires: __riscv_zvbc (compile-time), Zvbc-capable CPU (runtime)
// Uses vclmul.vx/vclmulh.vx with LMUL=2 for 4-way parallel 128-bit folding.
// Clang 17 integrated assembler does not support Zvbc mnemonics, so vclmul
// instructions are emitted via .4byte encodings:
//   vclmul.vx v8, v0, t0   → 0xB002C457
//   vclmul.vx v10, v2, t1  → 0xB0234557
//   vclmulh.vx v12, v0, t0 → 0xBC02C657
//   vclmulh.vx v14, v2, t1 → 0xBC234757
// =========================================================================
#if defined(HAVE_RISCV_ZVBC)

// Runtime Zvbc detection via /proc/cpuinfo
// Cached after first call (C++11 thread-safe static initialization).
int crc32c_riscv_zvbc_enabled(void) {
  static const bool zvbc_supported = []() -> bool {
    FILE* f = fopen("/proc/cpuinfo", "r");
    if (!f) return false;
    bool supported = false;
    char line[1024];
    while (fgets(line, sizeof(line), f)) {
      if (strstr(line, "isa") || strstr(line, "hart isa")) {
        const char* colon = strchr(line, ':');
        if (colon) {
          if (strstr(colon, "_zvbc") || strstr(colon, "zvbc")) {
            supported = true;
            break;
          }
        }
      }
    }
    fclose(f);
    return supported;
  }();
  return zvbc_supported ? 1 : 0;
}

// -------------------------------------------------------------------------
// Zvbc CRC32C: Vectorized 128-bit folding using vclmul.vx/vclmulh.vx
// Processes 64 bytes per iteration via LMUL=2, 4×64-bit elements.
//
// Algorithm: same 4-way 128-bit folding as Zbc, but vectorized:
//   v_lo = {x0, y0, z0, w0}  (4 lo parts in v0/v1, LMUL=2)
//   v_hi = {x1, y1, z1, w1}  (4 hi parts in v2/v3, LMUL=2)
//
// Per iteration:
//   1. Strided-load next 64 bytes, de-interleaved into
//      v_data_lo = {d0, d2, d4, d6} (even indices)
//      v_data_hi = {d1, d3, d5, d7} (odd indices)
//   2. vclmul.vx(v_lo, k1) ^ vclmul.vx(v_hi, k2) ^= v_data_lo → new v_lo
//   3. vclmulh.vx(v_lo, k1) ^ vclmulh.vx(v_hi, k2) ^= v_data_hi → new v_hi
//   4. loop
//
// After loop: reduce 4→1 scalar states, Barrett reduction (same as Zbc).
// -------------------------------------------------------------------------
static uint32_t rv_crc32c_vclmul(uint32_t crc, const uint8_t* buf,
                                 size_t len) {
  // Convert external CRC to internal register state
  crc ^= 0xFFFFFFFF;

  const uint8_t* p = buf;
  size_t n = len;

  // Small data: use bitwise fallback
  if (n < 64) {
    return rv_crc32c_bitwise(crc, p, n) ^ 0xFFFFFFFF;
  }

  // Align to 16-byte boundary (same as Zbc)
  uintptr_t mis = (uintptr_t)p & 0xF;
  if (mis) {
    size_t pre = 16 - mis;
    if (pre > n) pre = n;
    crc = rv_crc32c_bitwise(crc, p, pre);
    p += pre;
    n -= pre;
    if (n < 64) {
      return rv_crc32c_bitwise(crc, p, n) ^ 0xFFFFFFFF;
    }
  }

  // Load first 64 bytes and XOR CRC into first 8 bytes
  uint64_t x0, x1, y0, y1, z0, z1, w0, w1;
  memcpy(&x0, p + 0, 8);
  memcpy(&x1, p + 8, 8);
  memcpy(&y0, p + 16, 8);
  memcpy(&y1, p + 24, 8);
  memcpy(&z0, p + 32, 8);
  memcpy(&z1, p + 40, 8);
  memcpy(&w0, p + 48, 8);
  memcpy(&w1, p + 56, 8);

  x0 ^= (uint64_t)crc;
  p += 64;
  n -= 64;

  size_t iters = n / 64;

  if (iters > 0) {
    const uint64_t k1 = crc32c_fold_const[0];
    const uint64_t k2 = crc32c_fold_const[1];

    // Pack state for vector processing:
    //   state[0..3] = {x0, y0, z0, w0}  (lo parts, loaded into v0/v1)
    //   state[4..7] = {x1, y1, z1, w1}  (hi parts, loaded into v2/v3)
    alignas(32) uint64_t v_state[8];
    v_state[0] = x0;
    v_state[1] = y0;
    v_state[2] = z0;
    v_state[3] = w0;
    v_state[4] = x1;
    v_state[5] = y1;
    v_state[6] = z1;
    v_state[7] = w1;

    // Fixed register allocation for inline asm:
    //   t0  = k1, t1 = k2, t2 = data ptr, t3 = iters, t4 = state ptr
    //   t5/t6 = temps
    register uint64_t r_k1 asm("t0") = k1;
    register uint64_t r_k2 asm("t1") = k2;
    register const uint8_t* r_p asm("t2") = p;
    register size_t r_iters asm("t3") = iters;
    register uint64_t* r_state asm("t4") = v_state;

    __asm__ volatile(
        // Set VLEN=128, LMUL=2, 4×SEW=64 elements, tail-agnostic, mask-agnostic
        "vsetivli zero, 4, e64, m2, ta, ma\n"

        // Load initial state into vector registers
        "vle64.v v0, (t4)\n"           // v0/v1 = {x0, y0, z0, w0}
        "addi t5, t4, 32\n"
        "vle64.v v2, (t5)\n"           // v2/v3 = {x1, y1, z1, w1}

        // Stride for de-interleaved loads
        "li t5, 16\n"

        // Main loop: process 64 bytes/iteration
        "1:\n"
        // Load next data, de-interleaved via stride-2 strided loads
        // vlse64.v v4, (t2), 16 → v4/v5 = {d0, d2, d4, d6} (even elements)
        "vlse64.v v4, (t2), t5\n"
        "addi t6, t2, 8\n"
        // vlse64.v v6, (t2+8), 16 → v6/v7 = {d1, d3, d5, d7} (odd elements)
        "vlse64.v v6, (t6), t5\n"

        // vclmul.vx v8, v0, t0: clmul of each lo element with k1
        ".4byte 0xB002C457\n"
        // vclmul.vx v10, v2, t1: clmul of each hi element with k2
        ".4byte 0xB0234557\n"
        
"vxor.vv v8, v8, v10\n"          // v8 = clmul(v_lo,k1) ^ clmul(v_hi,k2)

        // vclmulh.vx v12, v0, t0: clmulh of each lo element with k1
        ".4byte 0xBC02C657\n"
        // vclmulh.vx v14, v2, t1: clmulh of each hi element with k2
        ".4byte 0xBC234757\n"
        
"vxor.vv v12, v12, v14\n"        // v12 = clmulh(v_lo,k1) ^ clmulh(v_hi,k2)

        // XOR in the next data chunk
        
"vxor.vv v0, v8, v4\n"           // new v_lo = fold_lo ^ data_lo
        
"vxor.vv v2, v12, v6\n"          // new v_hi = fold_hi ^ data_hi

        // Advance pointer and loop
        "addi t2, t2, 64\n"
        "addi t3, t3, -1\n"
        "bnez t3, 1b\n"

        // Store results back to state array
        "vse64.v v0, (t4)\n"
        "addi t5, t4, 32\n"
        "vse64.v v2, (t5)\n"
        :
        : "r"(r_k1), "r"(r_k2), "r"(r_p), "r"(r_iters), "r"(r_state)
        : "t5", "t6", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8",
          "v9", "v10", "v11", "v12", "v13", "v14", "v15", "memory");

    // Extract results from vector state array
    x0 = v_state[0];
    y0 = v_state[1];
    z0 = v_state[2];
    w0 = v_state[3];
    x1 = v_state[4];
    y1 = v_state[5];
    z1 = v_state[6];
    w1 = v_state[7];

    p += iters * 64;
    n -= iters * 64;
  }

  // Reduce 4x128-bit folded state to 1x128-bit (same scalar logic as Zbc)
  const uint64_t k3 = crc32c_fold_const[2];
  const uint64_t k4 = crc32c_fold_const[3];

  uint64_t l = rv_clmul(x0, k3) ^ rv_clmul(x1, k4);
  uint64_t h = rv_clmulh(x0, k3) ^ rv_clmulh(x1, k4);
  x0 = l ^ y0;
  x1 = h ^ y1;

  l = rv_clmul(x0, k3) ^ rv_clmul(x1, k4);
  h = rv_clmulh(x0, k3) ^ rv_clmulh(x1, k4);
  x0 = l ^ z0;
  x1 = h ^ z1;

  l = rv_clmul(x0, k3) ^ rv_clmul(x1, k4);
  h = rv_clmulh(x0, k3) ^ rv_clmulh(x1, k4);
  x0 = l ^ w0;
  x1 = h ^ w1;

  // Barrett reduction: 128-bit -> 32-bit CRC (same as Zbc)
  uint64_t t4_val = rv_clmul(x0, RV_CRC32C_CONST_1);
  uint64_t t3_val = rv_clmulh(x0, RV_CRC32C_CONST_1);
  uint64_t t1_val = x1 ^ t4_val;
  t4_val = t1_val & RV_CRC32_MASK32;
  t1_val >>= 32;
  uint64_t t0_val = rv_clmul(t4_val, RV_CRC32C_CONST_0);
  t3_val = (t3_val << 32) ^ t1_val ^ t0_val;

  t4_val = t3_val & RV_CRC32_MASK32;
  t4_val = rv_clmul(t4_val, RV_CRC32C_CONST_QUO);
  t4_val &= RV_CRC32_MASK32;
  t4_val = rv_clmul(t4_val, RV_CRC32C_CONST_POLY);
  t4_val ^= t3_val;

  uint32_t c = static_cast<uint32_t>((t4_val >> 32) & RV_CRC32_MASK32);

  // Handle remaining bytes
  if (n) {
    c = rv_crc32c_bitwise(c, p, n);
  }

  // Convert internal register state to external CRC
  return c ^ 0xFFFFFFFF;
}

// Entry point for Zvbc-accelerated CRC32C
uint32_t crc32c_riscv_zvbc(uint32_t crc, unsigned char const* data,
                           size_t len) {
  return rv_crc32c_vclmul(crc, data, len);
}

#endif  // HAVE_RISCV_ZVBC
