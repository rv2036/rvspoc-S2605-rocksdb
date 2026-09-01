//  Copyright (c) 2024, RISC-V International. All rights reserved.
//  This source code is licensed under both the GPLv2 (found in the
//  COPYING file in the root directory) and Apache 2.0 License
//  (found in the LICENSE.Apache file in the directory).
//
// RISC-V AMO (Atomic Memory Operations) optimization header
// Provides optimized atomic operations using RISC-V AMO instructions

#pragma once

#if defined(__riscv) && defined(__riscv_atomic)

#include <cstdint>

namespace ROCKSDB_NAMESPACE {

// RISC-V AMO optimized atomic operations
// These use the native RISC-V AMO instructions for better performance

// Atomic Add (AMOADD)
static inline int32_t amo_add_i32(volatile int32_t* addr, int32_t val) {
  int32_t result;
  __asm__ __volatile__(
      "amoadd.w %0, %2, %1"
      : "=r"(result), "+A"(*addr)
      : "r"(val)
      : "memory");
  return result;
}

static inline int64_t amo_add_i64(volatile int64_t* addr, int64_t val) {
  int64_t result;
  __asm__ __volatile__(
      "amoadd.d %0, %2, %1"
      : "=r"(result), "+A"(*addr)
      : "r"(val)
      : "memory");
  return result;
}

// Atomic Swap (AMOSWAP)
static inline int32_t amo_swap_i32(volatile int32_t* addr, int32_t val) {
  int32_t result;
  __asm__ __volatile__(
      "amoswap.w %0, %2, %1"
      : "=r"(result), "+A"(*addr)
      : "r"(val)
      : "memory");
  return result;
}

static inline int64_t amo_swap_i64(volatile int64_t* addr, int64_t val) {
  int64_t result;
  __asm__ __volatile__(
      "amoswap.d %0, %2, %1"
      : "=r"(result), "+A"(*addr)
      : "r"(val)
      : "memory");
  return result;
}

// Atomic Compare-and-Swap (AMOCAS)
// Note: RISC-V doesn't have native CAS, but we can implement it with LR/SC
static inline bool amo_cas_i32(volatile int32_t* addr, int32_t expected,
                               int32_t desired) {
  int32_t result;
  int32_t success;
  __asm__ __volatile__(
      "1: lr.w %0, %1\n"
      "   bne %0, %3, 2f\n"
      "   sc.w %4, %2, %1\n"
      "   bnez %4, 1b\n"
      "2:"
      : "=&r"(result), "+A"(*addr), "+r"(desired), "+r"(expected),
        "=&r"(success)
      :
      : "memory");
  return success == 0;
}

static inline bool amo_cas_i64(volatile int64_t* addr, int64_t expected,
                               int64_t desired) {
  int64_t result;
  int64_t success;
  __asm__ __volatile__(
      "1: lr.d %0, %1\n"
      "   bne %0, %3, 2f\n"
      "   sc.d %4, %2, %1\n"
      "   bnez %4, 1b\n"
      "2:"
      : "=&r"(result), "+A"(*addr), "+r"(desired), "+r"(expected),
        "=&r"(success)
      :
      : "memory");
  return success == 0;
}

// Atomic Fetch-And (AMOAND)
static inline int32_t amo_and_i32(volatile int32_t* addr, int32_t val) {
  int32_t result;
  __asm__ __volatile__(
      "amoand.w %0, %2, %1"
      : "=r"(result), "+A"(*addr)
      : "r"(val)
      : "memory");
  return result;
}

static inline int64_t amo_and_i64(volatile int64_t* addr, int64_t val) {
  int64_t result;
  __asm__ __volatile__(
      "amoand.d %0, %2, %1"
      : "=r"(result), "+A"(*addr)
      : "r"(val)
      : "memory");
  return result;
}

// Atomic Fetch-Or (AMOOR)
static inline int32_t amo_or_i32(volatile int32_t* addr, int32_t val) {
  int32_t result;
  __asm__ __volatile__(
      "amoor.w %0, %2, %1"
      : "=r"(result), "+A"(*addr)
      : "r"(val)
      : "memory");
  return result;
}

static inline int64_t amo_or_i64(volatile int64_t* addr, int64_t val) {
  int64_t result;
  __asm__ __volatile__(
      "amoor.d %0, %2, %1"
      : "=r"(result), "+A"(*addr)
      : "r"(val)
      : "memory");
  return result;
}

// Atomic Fetch-Xor (AMOXOR)
static inline int32_t amo_xor_i32(volatile int32_t* addr, int32_t val) {
  int32_t result;
  __asm__ __volatile__(
      "amoxor.w %0, %2, %1"
      : "=r"(result), "+A"(*addr)
      : "r"(val)
      : "memory");
  return result;
}

static inline int64_t amo_xor_i64(volatile int64_t* addr, int64_t val) {
  int64_t result;
  __asm__ __volatile__(
      "amoxor.d %0, %2, %1"
      : "=r"(result), "+A"(*addr)
      : "r"(val)
      : "memory");
  return result;
}

// Memory fence using RISC-V fence instruction
static inline void amo_fence() {
  __asm__ __volatile__("fence rw, rw" ::: "memory");
}

// Acquire fence
static inline void amo_fence_acquire() {
  __asm__ __volatile__("fence r, rw" ::: "memory");
}

// Release fence
static inline void amo_fence_release() {
  __asm__ __volatile__("fence rw, w" ::: "memory");
}

}  // namespace ROCKSDB_NAMESPACE

#endif  // __riscv && __riscv_atomic
