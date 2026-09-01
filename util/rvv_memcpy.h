//  Copyright (c) 2024, RISC-V International. All rights reserved.
//  This source code is licensed under both the GPLv2 (found in the
//  COPYING file in the root directory) and Apache 2.0 License
//  (found in the LICENSE.Apache file in the root directory).

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace ROCKSDB_NAMESPACE {

inline void* MemcpyRVV(void* dst, const void* src, size_t n) {
  return ::memcpy(dst, src, n);
}

inline void* MemmoveRVV(void* dst, const void* src, size_t n) {
  return ::memmove(dst, src, n);
}

}  // namespace ROCKSDB_NAMESPACE
