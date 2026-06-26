#!/usr/bin/env bash
# RVSPOC S2605 — RocketMQ 60-minute stress harness (the scored §5 metric).
#
# Prereq: RocketMQ 5.5.0 is already running with storeType=defaultRocksDB on the
# optimized RocksDB JNI jar. See docs/rocketmq_integration.md for the full
# deployment (build librocksdbjni-linux-riscv64.so + jar, swap into lib/, set
# storeType=defaultRocksDB and rocksdbCompressionType=zstd, start nameserver +
# broker, pre-create the BenchmarkTest topic).
#
# This script compiles Stress.java against the RocketMQ client jars and drives
# the producer + consumer, then you check: TPS, p99, no OOM (dmesg), no
# corruption (broker/rocksdb logs), no loss (produced <= consumed).
#
# Env:  ROCKETMQ_HOME=<dist dir>  JAVA_HOME=<jdk>  NAMESRV_ADDR=localhost:9876
#       DURATION=3600  THREADS=16  MSGSIZE=1024
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${ROCKETMQ_HOME:?set ROCKETMQ_HOME to the unpacked rocketmq-all-5.5.0-bin-release}"
export NAMESRV_ADDR="${NAMESRV_ADDR:-localhost:9876}"
CP=".:$ROCKETMQ_HOME/lib/*"
DUR="${DURATION:-3600}"; THREADS="${THREADS:-16}"; MSG="${MSGSIZE:-1024}"

cd "$HERE/rocketmq"
javac -cp "$CP" Stress.java

echo "== start: $(date)  used/avail mem: $(free -h | awk '/Mem:/{print $3"/"$7}') =="
java -cp "$CP" Stress consume "$DUR" > /tmp/stress_consumer.log 2>&1 &
java -cp "$CP" Stress produce "$THREADS" "$DUR" "$MSG" | tee /tmp/stress_producer.log

echo "== producer FINAL ==";  grep FINAL /tmp/stress_producer.log
echo "== consumer FINAL ==";  grep FINAL /tmp/stress_consumer.log
echo "== OOM check ==";       (dmesg 2>/dev/null | grep -ic 'out of memory\|oom-kill') || true
echo "== corruption check (store/rocksdb logs) =="
grep -icE 'corrupt|checksum mismatch|Status::Corruption' \
  ~/logs/rocketmqlogs/store.log ~/logs/rocketmqlogs/rocksdb.log 2>/dev/null || true
echo "Acceptance: producer fail=0, consumed >= produced, OOM=0, corruption=0."
