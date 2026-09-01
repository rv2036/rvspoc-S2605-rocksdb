//  Copyright (c) 2024, RISC-V International. All rights reserved.
//  This source code is licensed under both the GPLv2 (found in the
//  COPYING file in the root directory) and Apache 2.0 License
//  (found in the LICENSE.Apache file in the directory).
//
// NEON to RVV 1.0 conversion header
// Provides RVV equivalents for common ARM NEON intrinsics

#pragma once

#ifdef __riscv_vector
#include <riscv_vector.h>

// Type aliases for NEON-like types
typedef vuint8m1_t uint8x16_t;
typedef vuint16m1_t uint16x8_t;
typedef vuint32m1_t uint32x4_t;
typedef vuint64m1_t uint64x2_t;
typedef vint8m1_t int8x16_t;
typedef vint16m1_t int16x8_t;
typedef vint32m1_t int32x4_t;
typedef vint64m1_t int64x2_t;

// Load operations
static inline uint8x16_t vld1q_u8(const uint8_t* ptr) {
  return __riscv_vle8_v_u8m1(ptr, 16);
}

static inline uint16x8_t vld1q_u16(const uint16_t* ptr) {
  return __riscv_vle16_v_u16m1(ptr, 8);
}

static inline uint32x4_t vld1q_u32(const uint32_t* ptr) {
  return __riscv_vle32_v_u32m1(ptr, 4);
}

static inline uint64x2_t vld1q_u64(const uint64_t* ptr) {
  return __riscv_vle64_v_u64m1(ptr, 2);
}

// Store operations
static inline void vst1q_u8(uint8_t* ptr, uint8x16_t val) {
  __riscv_vse8_v_u8m1(ptr, val, 16);
}

static inline void vst1q_u16(uint16_t* ptr, uint16x8_t val) {
  __riscv_vse16_v_u16m1(ptr, val, 8);
}

static inline void vst1q_u32(uint32_t* ptr, uint32x4_t val) {
  __riscv_vse32_v_u32m1(ptr, val, 4);
}

static inline void vst1q_u64(uint64_t* ptr, uint64x2_t val) {
  __riscv_vse64_v_u64m1(ptr, val, 2);
}

// Duplicate operations
static inline uint8x16_t vdupq_n_u8(uint8_t val) {
  return __riscv_vmv_v_x_u8m1(val, 16);
}

static inline uint16x8_t vdupq_n_u16(uint16_t val) {
  return __riscv_vmv_v_x_u16m1(val, 8);
}

static inline uint32x4_t vdupq_n_u32(uint32_t val) {
  return __riscv_vmv_v_x_u32m1(val, 4);
}

static inline uint64x2_t vdupq_n_u64(uint64_t val) {
  return __riscv_vmv_v_x_u64m1(val, 2);
}

// Arithmetic operations
static inline uint8x16_t vaddq_u8(uint8x16_t a, uint8x16_t b) {
  return __riscv_vadd_vv_u8m1(a, b, 16);
}

static inline uint16x8_t vaddq_u16(uint16x8_t a, uint16x8_t b) {
  return __riscv_vadd_vv_u16m1(a, b, 8);
}

static inline uint32x4_t vaddq_u32(uint32x4_t a, uint32x4_t b) {
  return __riscv_vadd_vv_u32m1(a, b, 4);
}

static inline uint64x2_t vaddq_u64(uint64x2_t a, uint64x2_t b) {
  return __riscv_vadd_vv_u64m1(a, b, 2);
}

static inline uint8x16_t vsubq_u8(uint8x16_t a, uint8x16_t b) {
  return __riscv_vsub_vv_u8m1(a, b, 16);
}

static inline uint16x8_t vsubq_u16(uint16x8_t a, uint16x8_t b) {
  return __riscv_vsub_vv_u16m1(a, b, 8);
}

static inline uint32x4_t vsubq_u32(uint32x4_t a, uint32x4_t b) {
  return __riscv_vsub_vv_u32m1(a, b, 4);
}

// Bitwise operations
static inline uint8x16_t vandq_u8(uint8x16_t a, uint8x16_t b) {
  return __riscv_vand_vv_u8m1(a, b, 16);
}

static inline uint16x8_t vandq_u16(uint16x8_t a, uint16x8_t b) {
  return __riscv_vand_vv_u16m1(a, b, 8);
}

static inline uint32x4_t vandq_u32(uint32x4_t a, uint32x4_t b) {
  return __riscv_vand_vv_u32m1(a, b, 4);
}

static inline uint8x16_t vorrq_u8(uint8x16_t a, uint8x16_t b) {
  return __riscv_vor_vv_u8m1(a, b, 16);
}

static inline uint16x8_t vorrq_u16(uint16x8_t a, uint16x8_t b) {
  return __riscv_vor_vv_u16m1(a, b, 8);
}

static inline uint32x4_t vorrq_u32(uint32x4_t a, uint32x4_t b) {
  return __riscv_vor_vv_u32m1(a, b, 4);
}

static inline uint8x16_t veorq_u8(uint8x16_t a, uint8x16_t b) {
  return __riscv_vxor_vv_u8m1(a, b, 16);
}

static inline uint16x8_t veorq_u16(uint16x8_t a, uint16x8_t b) {
  return __riscv_vxor_vv_u16m1(a, b, 8);
}

static inline uint32x4_t veorq_u32(uint32x4_t a, uint32x4_t b) {
  return __riscv_vxor_vv_u32m1(a, b, 4);
}

// Shift operations
static inline uint8x16_t vshrq_n_u8(uint8x16_t a, int n) {
  return __riscv_vsrl_vx_u8m1(a, n, 16);
}

static inline uint16x8_t vshrq_n_u16(uint16x8_t a, int n) {
  return __riscv_vsrl_vx_u16m1(a, n, 8);
}

static inline uint32x4_t vshrq_n_u32(uint32x4_t a, int n) {
  return __riscv_vsrl_vx_u32m1(a, n, 4);
}

static inline uint8x16_t vshlq_n_u8(uint8x16_t a, int n) {
  return __riscv_vsll_vx_u8m1(a, n, 16);
}

static inline uint16x8_t vshlq_n_u16(uint16x8_t a, int n) {
  return __riscv_vsll_vx_u16m1(a, n, 8);
}

static inline uint32x4_t vshlq_n_u32(uint32x4_t a, int n) {
  return __riscv_vsll_vx_u32m1(a, n, 4);
}

// Multiply operations
static inline uint16x8_t vmull_u8(uint8x16_t a, uint8x16_t b) {
  // Widen to 16-bit and multiply
  vuint16m2_t a_wide = __riscv_vzext_vf2_u16m2(a, 8);
  vuint16m2_t b_wide = __riscv_vzext_vf2_u16m2(b, 8);
  return __riscv_vmul_vv_u16m1(__riscv_vlmul_trunc_v_u16m2_u16m1(a_wide),
                                __riscv_vlmul_trunc_v_u16m2_u16m1(b_wide), 8);
}

static inline uint32x4_t vmull_u16(uint16x8_t a, uint16x8_t b) {
  // Widen to 32-bit and multiply
  vuint32m2_t a_wide = __riscv_vzext_vf2_u32m2(a, 4);
  vuint32m2_t b_wide = __riscv_vzext_vf2_u32m2(b, 4);
  return __riscv_vmul_vv_u32m1(__riscv_vlmul_trunc_v_u32m2_u32m1(a_wide),
                                __riscv_vlmul_trunc_v_u32m2_u32m1(b_wide), 4);
}

// Comparison operations
static inline vbool8_t vceqq_u8(uint8x16_t a, uint8x16_t b) {
  return __riscv_vmseq_vv_u8m1_b8(a, b, 16);
}

static inline vbool16_t vceqq_u16(uint16x8_t a, uint16x8_t b) {
  return __riscv_vmseq_vv_u16m1_b16(a, b, 8);
}

static inline vbool32_t vceqq_u32(uint32x4_t a, uint32x4_t b) {
  return __riscv_vmseq_vv_u32m1_b32(a, b, 4);
}

// Lane access (extract/insert)
static inline uint8_t vgetq_lane_u8(uint8x16_t a, int lane) {
  return __riscv_vmv_x_s_u8m1_u8(__riscv_vslidedown_vx_u8m1(a, lane, 16));
}

static inline uint16_t vgetq_lane_u16(uint16x8_t a, int lane) {
  return __riscv_vmv_x_s_u16m1_u16(__riscv_vslidedown_vx_u16m1(a, lane, 8));
}

static inline uint32_t vgetq_lane_u32(uint32x4_t a, int lane) {
  return __riscv_vmv_x_s_u32m1_u32(__riscv_vslidedown_vx_u32m1(a, lane, 4));
}

// Combine/Widen operations
static inline uint16x8_t vmovl_u8(uint8x16_t a) {
  return __riscv_vzext_vf2_u16m1(a, 8);
}

static inline uint32x4_t vmovl_u16(uint16x8_t a) {
  return __riscv_vzext_vf2_u32m1(a, 4);
}

static inline uint64x2_t vmovl_u32(uint32x4_t a) {
  return __riscv_vzext_vf2_u64m1(a, 2);
}

// Narrow operations
static inline uint8x16_t vmovn_u16(uint16x8_t a) {
  return __riscv_vnsrl_wx_u8m1(a, 0, 8);
}

static inline uint16x8_t vmovn_u32(uint32x4_t a) {
  return __riscv_vnsrl_wx_u16m1(a, 0, 4);
}

static inline uint32x4_t vmovn_u64(uint64x2_t a) {
  return __riscv_vnsrl_wx_u32m1(a, 0, 2);
}

#endif  // __riscv_vector
