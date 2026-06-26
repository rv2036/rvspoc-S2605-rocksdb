//  Copyright (c) Meta Platforms, Inc. and affiliates.
//  This source code is licensed under both the GPLv2 (found in the
//  COPYING file in the root directory) and Apache 2.0 License
//  (found in the LICENSE.Apache file in the root directory).
//
// Internal RISC-V Vector (RVV 1.0) helpers for RocksDB hot paths.
//
// Every routine here is length-agnostic: it uses `vsetvl` to obtain the
// hardware vector length each iteration, so the same binary adapts to any
// VLEN (128 / 256 / 512 bits ...) without recompilation, as required by the
// RVSPOC port.  All routines are bit-exact equivalents of the scalar code they
// replace and have scalar fallbacks at the call sites (guarded by
// ROCKSDB_RISCV_RVV), so non-RISC-V and non-vector builds are unaffected.

#ifndef UTIL_RISCV_SIMD_H
#define UTIL_RISCV_SIMD_H

#include <cstddef>
#include <cstdint>

#if defined(__riscv) && defined(__riscv_vector)
#define ROCKSDB_RISCV_RVV

#include <riscv_vector.h>

#include "rocksdb/rocksdb_namespace.h"

namespace ROCKSDB_NAMESPACE {
namespace riscv_simd {

// Length of the common prefix of a[0..n) and b[0..n) (i.e. the index of the
// first differing byte, or n if equal).  Equivalent to the scalar loop in
// Slice::difference_offset; used for SST block delta-encoding (shared key
// prefixes) on the write path.
inline size_t CommonPrefixLength(const char* a, const char* b, size_t n) {
  size_t off = 0;
  while (off < n) {
    size_t vl = __riscv_vsetvl_e8m8(n - off);
    vuint8m8_t va = __riscv_vle8_v_u8m8(
        reinterpret_cast<const uint8_t*>(a) + off, vl);
    vuint8m8_t vb = __riscv_vle8_v_u8m8(
        reinterpret_cast<const uint8_t*>(b) + off, vl);
    vbool1_t ne = __riscv_vmsne_vv_u8m8_b1(va, vb, vl);
    long idx = __riscv_vfirst_m_b1(ne, vl);  // -1 if all equal
    if (idx >= 0) {
      return off + static_cast<size_t>(idx);
    }
    off += vl;
  }
  return n;
}

// memcmp-compatible comparison (sign of the first differing byte, treating
// bytes as unsigned).  Used for large-key comparisons during SST iteration.
inline int Memcmp(const char* a, const char* b, size_t n) {
  size_t off = 0;
  while (off < n) {
    size_t vl = __riscv_vsetvl_e8m8(n - off);
    vuint8m8_t va = __riscv_vle8_v_u8m8(
        reinterpret_cast<const uint8_t*>(a) + off, vl);
    vuint8m8_t vb = __riscv_vle8_v_u8m8(
        reinterpret_cast<const uint8_t*>(b) + off, vl);
    vbool1_t ne = __riscv_vmsne_vv_u8m8_b1(va, vb, vl);
    long idx = __riscv_vfirst_m_b1(ne, vl);
    if (idx >= 0) {
      size_t at = off + static_cast<size_t>(idx);
      return static_cast<int>(static_cast<unsigned char>(a[at])) -
             static_cast<int>(static_cast<unsigned char>(b[at]));
    }
    off += vl;
  }
  return 0;
}

// FastLocalBloom single-key probe: returns true if all `num_probes` bits are
// set in the 64-byte (512-bit) cache line.  Bit-identical to the scalar
// reference in util/bloom_impl.h (9-bit byte-addressed probe positions derived
// from the 32-bit golden-ratio hash sequence), but evaluates a full vector of
// probes per iteration.
inline bool FastLocalBloomProbe(uint32_t h, int num_probes,
                                const char* data_at_cache_line) {
  constexpr uint32_t kGolden = 0x9e3779b9u;
  const size_t vlmax = __riscv_vsetvlmax_e32m4();
  // multipliers[j] = kGolden^j ; step = kGolden^vlmax (advances h by a chunk).
  uint32_t multipliers[64];  // vlmax for e32m4 is <= 64 (VLEN <= 512)
  uint32_t m = 1;
  for (size_t j = 0; j < vlmax; j++) {
    multipliers[j] = m;
    m *= kGolden;
  }
  const uint32_t step = m;

  int rem = num_probes;
  uint32_t hbase = h;
  const uint8_t* line = reinterpret_cast<const uint8_t*>(data_at_cache_line);
  while (rem > 0) {
    size_t vl = __riscv_vsetvl_e32m4(static_cast<size_t>(rem));
    vuint32m4_t vmul = __riscv_vle32_v_u32m4(multipliers, vl);
    vuint32m4_t vh = __riscv_vmul_vx_u32m4(vmul, hbase, vl);  // h * golden^j
    vuint32m4_t vbitpos = __riscv_vsrl_vx_u32m4(vh, 23, vl);  // 9-bit position
    vuint32m4_t vbyte = __riscv_vsrl_vx_u32m4(vbitpos, 3, vl);
    vuint32m4_t vbit = __riscv_vand_vx_u32m4(vbitpos, 7, vl);
    // Gather the addressed bytes from the cache line.
    vuint8m1_t vb = __riscv_vluxei32_v_u8m1(line, vbyte, vl);
    vuint16m2_t vb16 = __riscv_vzext_vf2_u16m2(vb, vl);
    vuint32m4_t vb32 = __riscv_vzext_vf2_u32m4(vb16, vl);
    vuint32m4_t vmask =
        __riscv_vsll_vv_u32m4(__riscv_vmv_v_x_u32m4(1, vl), vbit, vl);
    vuint32m4_t vand = __riscv_vand_vv_u32m4(vb32, vmask, vl);
    // A probe misses when (byte & (1 << bit)) == 0.
    vbool8_t miss = __riscv_vmseq_vx_u32m4_b8(vand, 0, vl);
    if (__riscv_vfirst_m_b8(miss, vl) >= 0) {
      return false;
    }
    rem -= static_cast<int>(vl);
    hbase *= step;
  }
  return true;
}

// Batched FastLocalBloom probe for MultiGet: probe `num_keys` keys (each with
// its own 64-byte cache line at byte_offsets[k]) against `num_probes` bits.
// Vectorizes ACROSS keys (one vector gather per probe index over all keys'
// cache lines) instead of across probes per key, which amortizes vector setup
// and turns num_keys small probe loops into a few wide gathers. Bit-identical
// to calling FastLocalBloomProbe(hashes[k], num_probes, data+byte_offsets[k])
// for each key. VLEN-adaptive via vsetvl. Caller must have already prefetched
// the cache lines (RocksDB's PrepareHash loop does).
inline void FastLocalBloomBatchProbe(int num_keys, const uint32_t* hashes,
                                     const uint32_t* byte_offsets,
                                     int num_probes, const char* data,
                                     bool* may_match) {
  constexpr uint32_t kGolden = 0x9e3779b9u;
  const uint8_t* d = reinterpret_cast<const uint8_t*>(data);
  int i = 0;
  while (i < num_keys) {
    size_t vl = __riscv_vsetvl_e32m4(static_cast<size_t>(num_keys - i));
    vuint32m4_t vh = __riscv_vle32_v_u32m4(hashes + i, vl);
    vuint32m4_t vbase = __riscv_vle32_v_u32m4(byte_offsets + i, vl);
    // "still a candidate" mask, initially all-true (0 != 1).
    vbool8_t alive =
        __riscv_vmsne_vx_u32m4_b8(__riscv_vmv_v_x_u32m4(0, vl), 1, vl);
    for (int p = 0; p < num_probes; p++) {
      vuint32m4_t vbitpos = __riscv_vsrl_vx_u32m4(vh, 23, vl);  // 9-bit position
      vuint32m4_t vbyte = __riscv_vadd_vv_u32m4(
          vbase, __riscv_vsrl_vx_u32m4(vbitpos, 3, vl), vl);  // abs byte index
      vuint32m4_t vbit = __riscv_vand_vx_u32m4(vbitpos, 7, vl);
      vuint8m1_t vb = __riscv_vluxei32_v_u8m1(d, vbyte, vl);  // gather across keys
      vuint16m2_t vb16 = __riscv_vzext_vf2_u16m2(vb, vl);
      vuint32m4_t vb32 = __riscv_vzext_vf2_u32m4(vb16, vl);
      vuint32m4_t vmask =
          __riscv_vsll_vv_u32m4(__riscv_vmv_v_x_u32m4(1, vl), vbit, vl);
      vbool8_t hit = __riscv_vmsne_vx_u32m4_b8(
          __riscv_vand_vv_u32m4(vb32, vmask, vl), 0, vl);
      alive = __riscv_vmand_mm_b8(alive, hit, vl);
      vh = __riscv_vmul_vx_u32m4(vh, kGolden, vl);
    }
    // Write 0/1 bytes (valid bool values) for this chunk of keys.
    vuint8m1_t out =
        __riscv_vmerge_vxm_u8m1(__riscv_vmv_v_x_u8m1(0, vl), 1, alive, vl);
    __riscv_vse8_v_u8m1(reinterpret_cast<uint8_t*>(may_match + i), out, vl);
    i += static_cast<int>(vl);
  }
}

}  // namespace riscv_simd
}  // namespace ROCKSDB_NAMESPACE

#endif  // __riscv && __riscv_vector
#endif  // UTIL_RISCV_SIMD_H
