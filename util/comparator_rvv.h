// RISC-V key comparison — scalar path only.
// RVV manual intrinsics were benchmarked and found SLOWER than scalar
// for 16-byte keys (vsetvl overhead dominates).  The compiler's
// auto-vectorizer with -march=rv64gcv handles any beneficial cases.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "rocksdb/slice.h"

namespace ROCKSDB_NAMESPACE {

inline int CompareKeysRVV(const Slice& a, const Slice& b) {
  return a.compare(b);
}

inline size_t CommonPrefixLengthRVV(const Slice& a, const Slice& b) {
  size_t min_len = a.size() < b.size() ? a.size() : b.size();
  size_t prefix_len = 0;
  while (prefix_len < min_len && a[prefix_len] == b[prefix_len]) {
    prefix_len++;
  }
  return prefix_len;
}

}  // namespace ROCKSDB_NAMESPACE
