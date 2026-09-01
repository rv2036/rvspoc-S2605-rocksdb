//  Copyright (c) 2024, RISC-V International. All rights reserved.
//  This source code is licensed under both the GPLv2 (found in the
//  COPYING file in the root directory) and Apache 2.0 License
//  (found in the LICENSE.Apache file in the directory).
//
// RISC-V RVV 1.0 optimized CRC32C header

#pragma once

#include <stddef.h>
#include <stdint.h>

// HAVE_RISCV_CRC: basic RVV-enabled compilation
#if defined(__riscv) && defined(__riscv_vector)
#define HAVE_RISCV_CRC
#endif

// HAVE_RISCV_ZBC: Zbc scalar carry-less multiply for CRC32C
#if defined(__riscv) && (__riscv_xlen == 64) && defined(__riscv_zbc)
#define HAVE_RISCV_ZBC
#endif

// HAVE_RISCV_ZVBC: Zvbc vector carry-less multiply for CRC32C
#if defined(__riscv) && (__riscv_xlen == 64) && defined(__riscv_zvbc)
#define HAVE_RISCV_ZVBC
#endif

#ifdef HAVE_RISCV_CRC

#ifdef __cplusplus
extern "C" {
#endif

// Runtime check for basic RISC-V CRC support (software fallback)
uint32_t crc32c_riscv_runtime_check(void);

// Main CRC32C implementation for RISC-V (table-based software)
uint32_t crc32c_riscv(uint32_t crc, unsigned char const* data, size_t len);

// RVV-optimized CRC32C (vectorized software fallback)
uint32_t crc32c_riscv_rvv(uint32_t crc, unsigned char const* data, size_t len);

#ifdef __cplusplus
}
#endif

#endif  // HAVE_RISCV_CRC

// Zbc/Zvbc runtime detection and entry points
// Declared outside HAVE_RISCV_CRC so crc32c.cc can reference them without
// requiring vector support in the build target.
#if defined(HAVE_RISCV_ZBC) || defined(HAVE_RISCV_ZVBC)

#ifdef __cplusplus
extern "C" {
#endif

// Runtime check: does this CPU support Zbc (carry-less multiply)?
// Uses /proc/cpuinfo on Linux, caches result after first call.
int crc32c_riscv_zbc_enabled(void);

// Hardware-accelerated CRC32C using RISC-V Zbc scalar clmul instructions.
// ~3-4x faster than table-based software, requires __riscv_zbc at compile.
uint32_t crc32c_riscv_zbc(uint32_t crc, unsigned char const* data, size_t len);

// Runtime check: does this CPU support Zvbc (vector carry-less multiply)?
// Uses /proc/cpuinfo on Linux, caches result after first call.
int crc32c_riscv_zvbc_enabled(void);

// Hardware-accelerated CRC32C using RISC-V Zvbc vector clmul instructions.
// Uses vclmul.vx/vclmulh.vx with LMUL=2 for 4-way parallel folding.
// Requires __riscv_zvbc at compile (Clang 17: -march=...+zvbc1p0).
uint32_t crc32c_riscv_zvbc(uint32_t crc, unsigned char const* data, size_t len);

#ifdef __cplusplus
}
#endif

#endif  // HAVE_RISCV_ZBC || HAVE_RISCV_ZVBC
