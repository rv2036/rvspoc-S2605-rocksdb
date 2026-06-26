// RVSPOC S2605 — custom RocketMQ load generator for the 60-minute stress test.
//
// Needed because RocketMQ 5.5.0's bundled async benchmark Producer trips a
// NumberFormatException in the broker's own Message.getPriority() under load
// (a RocketMQ-side issue, independent of RocksDB). This synchronous client-API
// producer/consumer drives load and reports TPS + p99/p99.9.
//
// Compile/run: see rvv_tests/bench_rocketmq.sh.
//   Stress produce <threads> <seconds> <msgSize>
//   Stress consume <seconds>

import org.apache.rocketmq.client.producer.*;
import org.apache.rocketmq.client.consumer.*;
import org.apache.rocketmq.client.consumer.listener.*;
import org.apache.rocketmq.common.message.*;
import java.util.*;
import java.util.concurrent.*;
import java.util.concurrent.atomic.*;

public class Stress {
  static final AtomicLong ok = new AtomicLong(), fail = new AtomicLong(), recv = new AtomicLong();
  static final AtomicLongArray hist = new AtomicLongArray(4000); // ms buckets 0..3999
  static volatile boolean firstErr = false;

  public static void main(String[] a) throws Exception {
    String ns = System.getenv().getOrDefault("NAMESRV_ADDR", "localhost:9876");
    if (a[0].equals("produce")) {
      produce(ns, Integer.parseInt(a[1]), Integer.parseInt(a[2]),
              a.length > 3 ? Integer.parseInt(a[3]) : 1024);
    } else {
      consume(ns, Integer.parseInt(a[1]));
    }
  }

  static void record(long us) { hist.incrementAndGet((int) Math.min(us / 1000, 3999)); }
  static long pctile(double p) {
    long total = 0;
    for (int i = 0; i < hist.length(); i++) total += hist.get(i);
    long target = (long) (total * p), cum = 0;
    for (int i = 0; i < hist.length(); i++) { cum += hist.get(i); if (cum >= target) return i; }
    return -1;
  }

  static void produce(String ns, int threads, int seconds, int size) throws Exception {
    DefaultMQProducer p = new DefaultMQProducer("stress_pg");
    p.setNamesrvAddr(ns);
    p.setSendMsgTimeout(3000);
    p.start();
    byte[] body = new byte[size]; Arrays.fill(body, (byte) 'x');
    long endNs = System.nanoTime() + seconds * 1_000_000_000L;
    long t0 = System.currentTimeMillis();
    ExecutorService ex = Executors.newFixedThreadPool(threads);
    ScheduledExecutorService rep = Executors.newSingleThreadScheduledExecutor();
    long[] last = {0, t0};
    rep.scheduleAtFixedRate(() -> {
      long now = System.currentTimeMillis(), o = ok.get();
      System.out.printf("[%ds] ok=%d fail=%d TPS=%.0f p99=%dms p999=%dms%n",
          (now - t0) / 1000, o, fail.get(),
          (o - last[0]) * 1000.0 / Math.max(1, now - last[1]), pctile(0.99), pctile(0.999));
      last[0] = o; last[1] = now;
    }, 10, 10, TimeUnit.SECONDS);
    for (int i = 0; i < threads; i++) ex.submit(() -> {
      while (System.nanoTime() < endNs) {
        Message m = new Message("BenchmarkTest", body);
        long st = System.nanoTime();
        try {
          SendResult r = p.send(m);
          if (r.getSendStatus() == SendStatus.SEND_OK) { ok.incrementAndGet(); record((System.nanoTime() - st) / 1000); }
          else fail.incrementAndGet();
        } catch (Throwable t) {
          fail.incrementAndGet();
          if (!firstErr) { firstErr = true; System.out.println("=== FIRST SEND EXCEPTION ==="); t.printStackTrace(System.out); }
        }
      }
    });
    ex.shutdown(); ex.awaitTermination(seconds + 60, TimeUnit.SECONDS);
    rep.shutdown(); p.shutdown();
    System.out.printf("FINAL produce: ok=%d fail=%d p99=%dms p999=%dms over %ds%n",
        ok.get(), fail.get(), pctile(0.99), pctile(0.999), (System.currentTimeMillis() - t0) / 1000);
  }

  static void consume(String ns, int seconds) throws Exception {
    DefaultMQPushConsumer c = new DefaultMQPushConsumer("stress_cg");
    c.setNamesrvAddr(ns);
    c.subscribe("BenchmarkTest", "*");
    c.setConsumeMessageBatchMaxSize(32);
    c.registerMessageListener((MessageListenerConcurrently) (msgs, ctx) -> {
      recv.addAndGet(msgs.size());
      return ConsumeConcurrentlyStatus.CONSUME_SUCCESS;
    });
    c.start();
    long t0 = System.currentTimeMillis(), lastR = 0, lastT = t0;
    for (int i = 0; i < seconds / 10; i++) {
      Thread.sleep(10000);
      long now = System.currentTimeMillis(), r = recv.get();
      System.out.printf("[%ds] consumed=%d TPS=%.0f%n", (now - t0) / 1000, r,
          (r - lastR) * 1000.0 / (now - lastT));
      lastR = r; lastT = now;
    }
    c.shutdown();
    System.out.printf("FINAL consume: total=%d%n", recv.get());
  }
}
