// Copyright (c) 2011-present, Facebook, Inc.  All rights reserved.
//  This source code is licensed under both the GPLv2 (found in the
//  COPYING file in the root directory) and Apache 2.0 License
//  (found in the LICENSE.Apache file in the root directory).
//
// Forward-ported from the RocketMQ RocksDB fork (aliyunmq/rocketmq-rocksdb,
// RocksDB 8.4) so that this optimized RocksDB 11.x can serve as the RocketMQ
// 5.5.0 ConsumeQueue store. The C++ CompactionFilter::Filter API used here is
// stable and unchanged in 11.x, so the logic is a verbatim port.

#pragma once

#include <string>

#include "rocksdb/compaction_filter.h"
#include "rocksdb/slice.h"

namespace ROCKSDB_NAMESPACE {

class RemoveConsumeQueueCompactionFilter : public CompactionFilter {
 private:
  static const int CQ_MIN_SIZE = 36;
  static const int PHY_OFFSET_OFFSET = 0;

 private:
  long minPhyOffset_;

 public:
  RemoveConsumeQueueCompactionFilter(long minPhyOffset);

  static const char* kClassName() { return "RemoveConsumeQueueCompactionFilter"; }

  const char* Name() const override { return kClassName(); }

  bool Filter(int level, const Slice& key, const Slice& existing_value,
              std::string* new_value, bool* value_changed) const override;

  static long getLong(const Slice& value, int offset);
};

}  // namespace ROCKSDB_NAMESPACE
