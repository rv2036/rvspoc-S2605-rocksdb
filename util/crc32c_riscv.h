//  Copyright (c) Meta Platforms, Inc. and affiliates.
//  This source code is licensed under both the GPLv2 (found in the
//  COPYING file in the root directory) and Apache 2.0 License
//  (found in the LICENSE.Apache file in the root directory).
//
// RISC-V CRC32C (Castagnoli) acceleration using the Zbc scalar carryless
// multiplication extension ("clmul"/"clmulh"/"clmulr").  The reduction is a
// faithful adaptation of the Linux kernel's clmul CRC template
// (lib/crc/riscv/crc-clmul-template.h, GPL-2.0-or-later, Copyright 2025 Google
// LLC) specialized for the least-significant-bit-first (reflected) CRC32C
// polynomial 0x82F63B78.
//
// Selection is compile-time: when the compiler is targeting a RISC-V CPU with
// the Zbc extension (-march=...zbc..., which defines __riscv_zbc) HAVE_RISCV_CRC32C
// is defined and crc32c_riscv() is available.  On any other target this header
// compiles to nothing, preserving compatibility with x86/ARM/PPC builds.

#ifndef UTIL_CRC32C_RISCV_H
#define UTIL_CRC32C_RISCV_H

#include <cstddef>
#include <cstdint>

#if defined(__riscv) && defined(__riscv_zbc)
#define HAVE_RISCV_CRC32C

namespace ROCKSDB_NAMESPACE::crc32c {

// Extend the running CRC32C value `crc` with `len` bytes at `data`, using the
// same complemented-CRC convention as the rest of util/crc32c.cc (the caller
// passes the masked CRC; the leading/trailing one's-complement is applied by
// the Extend() wrapper in crc32c.cc, not here).
uint32_t crc32c_riscv(uint32_t crc, const unsigned char* data, size_t len);

}  // namespace ROCKSDB_NAMESPACE::crc32c

#endif  // __riscv && __riscv_zbc
#endif  // UTIL_CRC32C_RISCV_H
