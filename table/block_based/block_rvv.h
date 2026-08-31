//  Copyright (c) 2024, RISC-V International. All rights reserved.
//  This source code is licensed under both the GPLv2 (found in the
//  COPYING file in the root directory) and Apache 2.0 License
//  (found in the LICENSE.Apache file in the root directory).
//
// RISC-V RVV 1.0 optimized block operations for SST.
//
// Hot path analysis (DataBlockIter::SeekImpl → BinarySeekRestartPointIndex
// → FindKeyAfterBinarySeek):
//
//   1. CompareCurrentKey(target) is called per iteration of the linear
//      scan. The call chain goes through InternalKeyComparator →
//      BytewiseComparatorImpl::Compare → CompareKeysRVV (in
//      util/comparator_rvv.h). That's the primary vectorization win and
//      is already covered by comparator_rvv.h being included in the
//      comparator.cc compilation.
//
//   2. CommonPrefixLengthRVV (this file) targets the prefix-scan loop
//      in BytewiseComparatorImpl::FindShortestSeparator.
//
//   3. ReadDecodedKeyRVV (future) could accelerate the key-reconstruction
//      inside Next() / Prev() for large restart intervals.
//
// Provides:
//   CompareKeysRVV(ptr, len, ptr, len)   - delegates to comparator_rvv.h
//   CommonPrefixLengthRVV(ptr, len, ptr, len) - vectorized common prefix

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "rocksdb/slice.h"
#include "util/comparator_rvv.h"

namespace ROCKSDB_NAMESPACE {

// RVV-optimized key comparison for raw (ptr, len) pairs used inside block
// processing. Delegates to the canonical Slice-based implementation in
// comparator_rvv.h.
inline int CompareKeysRVV(const char* a, size_t a_len, const char* b,
                          size_t b_len) {
  return CompareKeysRVV(Slice(a, a_len), Slice(b, b_len));
}

// Raw-pointer overload for CommonPrefixLengthRVV.  Delegates to the canonical
// Slice-based implementation in util/comparator_rvv.h.
inline size_t CommonPrefixLengthRVV(const char* a, size_t a_len, const char* b,
                                    size_t b_len) {
  return CommonPrefixLengthRVV(Slice(a, a_len), Slice(b, b_len));
}

}  // namespace ROCKSDB_NAMESPACE
