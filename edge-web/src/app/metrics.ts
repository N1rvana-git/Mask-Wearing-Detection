/**
 * Measurement primitives for the Phase 4 HUD and the automated E2E run.
 *
 * The one number this module exists to get right is **end-to-end throughput**:
 * `1 / inference_time` (what the legacy page reported) is not a frame rate - it
 * ignores the capture interval, the postMessage hop and the fact that frames are
 * dropped. Here throughput is the count of *completed inference results* inside
 * a 1 s sliding window, which is the only definition the E2E can also verify.
 */

import type { DropReason, WorkerResultMessage } from '../worker/protocol';

export interface NumericStats {
  count: number;
  mean: number;
  p50: number;
  p95: number;
  min: number;
  max: number;
  last: number;
}

export interface LongTaskStats {
  supported: boolean;
  count: number;
  totalMs: number;
  maxMs: number;
  /** Individual durations above 50 ms, capped to the last 50 for the report. */
  recentMs: number[];
}

/** Nearest-rank percentile on an unsorted copy. */
export function percentile(values: readonly number[], p: number): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const rank = Math.min(sorted.length - 1, Math.max(0, Math.ceil((p / 100) * sorted.length) - 1));
  return sorted[rank];
}

export function summarize(values: readonly number[]): NumericStats {
  if (values.length === 0) return { count: 0, mean: 0, p50: 0, p95: 0, min: 0, max: 0, last: 0 };
  let sum = 0;
  let min = Infinity;
  let max = -Infinity;
  for (const value of values) {
    sum += value;
    if (value < min) min = value;
    if (value > max) max = value;
  }
  return {
    count: values.length,
    mean: sum / values.length,
    p50: percentile(values, 50),
    p95: percentile(values, 95),
    min,
    max,
    last: values[values.length - 1],
  };
}

/** Fixed-size ring buffer of samples; O(1) push, no unbounded growth. */
export class SampleSeries {
  private readonly values: number[] = [];
  private head = 0;

  constructor(private readonly capacity = 2048) {}

  push(value: number): void {
    if (this.values.length < this.capacity) {
      this.values.push(value);
      return;
    }
    this.values[this.head] = value;
    this.head = (this.head + 1) % this.capacity;
  }

  get size(): number {
    return this.values.length;
  }

  snapshot(): number[] {
    if (this.values.length < this.capacity || this.head === 0) return [...this.values];
    return [...this.values.slice(this.head), ...this.values.slice(0, this.head)];
  }

  stats(): NumericStats {
    return summarize(this.snapshot());
  }

  clear(): void {
    this.values.length = 0;
    this.head = 0;
  }
}

/**
 * Count of events inside a sliding time window. `rate` is
 * `count * 1000 / windowMs`, i.e. events per second.
 */
export class SlidingWindowCounter {
  private timestamps: number[] = [];

  constructor(private readonly windowMs = 1000) {}

  add(now: number): void {
    this.timestamps.push(now);
    this.prune(now);
  }

  private prune(now: number): void {
    const cutoff = now - this.windowMs;
    let drop = 0;
    while (drop < this.timestamps.length && this.timestamps[drop] < cutoff) drop += 1;
    if (drop > 0) this.timestamps.splice(0, drop);
  }

  count(now: number): number {
    this.prune(now);
    return this.timestamps.length;
  }

  rate(now: number): number {
    return (this.count(now) * 1000) / this.windowMs;
  }

  clear(): void {
    this.timestamps = [];
  }
}

/** `PerformanceObserver` for `longtask` entries; degrades to `supported:false`. */
export class LongTaskMonitor {
  private observer: PerformanceObserver | null = null;
  private durations: number[] = [];
  private supported = false;
  private startedAt = 0;

  start(): void {
    this.startedAt = performance.now();
    this.durations = [];
    if (typeof PerformanceObserver === 'undefined') return;
    try {
      this.observer = new PerformanceObserver((list) => {
        for (const entry of list.getEntries()) {
          // `buffered: true` replays tasks from before the monitor existed (page
          // boot, module eval). Those are not the pipeline's doing, so only
          // tasks that started after `start()` are counted.
          if (entry.startTime < this.startedAt) continue;
          this.durations.push(entry.duration);
        }
      });
      this.observer.observe({ type: 'longtask', buffered: true });
      this.supported = true;
    } catch {
      this.supported = false;
    }
  }

  stop(): void {
    this.observer?.disconnect();
    this.observer = null;
  }

  reset(): void {
    this.durations = [];
    // Buffered entries can arrive *after* reset; moving the window origin makes
    // them compare against the reset instant, not the original session start.
    this.startedAt = performance.now();
  }

  snapshot(): LongTaskStats {
    let totalMs = 0;
    let maxMs = 0;
    for (const duration of this.durations) {
      totalMs += duration;
      if (duration > maxMs) maxMs = duration;
    }
    return {
      supported: this.supported,
      count: this.durations.length,
      totalMs,
      maxMs,
      recentMs: this.durations.slice(-50),
    };
  }
}

export function readHeapBytes(): number | null {
  const memory = typeof performance !== 'undefined' ? performance.memory : undefined;
  return memory ? memory.usedJSHeapSize : null;
}

export interface DropTally {
  total: number;
  busy: number;
  notReady: number;
  disposed: number;
}

export function emptyDropTally(): DropTally {
  return { total: 0, busy: 0, notReady: 0, disposed: 0 };
}

export function tallyDrop(tally: DropTally, reason: DropReason): void {
  tally.total += 1;
  if (reason === 'busy') tally.busy += 1;
  else if (reason === 'not-ready') tally.notReady += 1;
  else tally.disposed += 1;
}

/** Everything the HUD shows and the E2E asserts on. */
export interface PipelineStats {
  sentFrames: number;
  results: number;
  drops: DropTally;
  /** Completed inference results per second over a 1 s sliding window. */
  inferenceFps: number;
  /** rAF callbacks per second over a 1 s sliding window. */
  uiFps: number;
  /** P95 of consecutive rAF intervals (ms) while the pipeline is running. */
  uiFrameIntervalP95Ms: number;
  longTasks: LongTaskStats;
  timings: {
    preprocess: NumericStats;
    infer: NumericStats;
    postprocess: NumericStats;
    total: NumericStats;
    endToEnd: NumericStats;
  };
  detections: {
    lastCount: number;
    byClass: Record<string, number>;
    lastFrameId: number | null;
    lastReceivedAt: number | null;
  };
  /** Frames waiting in the Worker's single slot when the last result was made. */
  queueDepth: number;
  heap: {
    beforeBytes: number | null;
    currentBytes: number | null;
    peakBytes: number | null;
  };
  errors: string[];
}

/**
 * Owns the counters behind `window.__PHASE4__.getStats()` and the HUD.
 * One instance per detection session; `reset()` keeps the object identity.
 */
export class StatsCollector {
  private sentFrames = 0;
  private resultCount = 0;
  private drops: DropTally = emptyDropTally();
  private readonly inferenceWindow = new SlidingWindowCounter(1000);
  private readonly uiWindow = new SlidingWindowCounter(1000);
  private readonly uiIntervals = new SampleSeries(1024);
  private readonly preprocess = new SampleSeries();
  private readonly infer = new SampleSeries();
  private readonly postprocess = new SampleSeries();
  private readonly total = new SampleSeries();
  private readonly endToEnd = new SampleSeries();
  private readonly longTasks = new LongTaskMonitor();
  private lastResult: { frameId: number; count: number; byClass: Record<string, number>; at: number } | null = null;
  private lastQueueDepth = 0;
  private heapBefore: number | null = null;
  private heapPeak: number | null = null;
  private errors: string[] = [];
  private lastUiTimestamp: number | null = null;

  start(): void {
    this.longTasks.start();
    this.heapBefore = readHeapBytes();
    this.heapPeak = this.heapBefore;
  }

  stop(): void {
    this.longTasks.stop();
  }

  reset(): void {
    this.sentFrames = 0;
    this.resultCount = 0;
    this.drops = emptyDropTally();
    this.inferenceWindow.clear();
    this.uiWindow.clear();
    this.uiIntervals.clear();
    this.preprocess.clear();
    this.infer.clear();
    this.postprocess.clear();
    this.total.clear();
    this.endToEnd.clear();
    this.longTasks.reset();
    this.lastResult = null;
    this.lastQueueDepth = 0;
    this.heapBefore = readHeapBytes();
    this.heapPeak = this.heapBefore;
    this.errors = [];
    this.lastUiTimestamp = null;
  }

  recordSent(): void {
    this.sentFrames += 1;
  }

  recordResult(message: WorkerResultMessage): void {
    const now = performance.now();
    this.resultCount += 1;
    this.inferenceWindow.add(now);
    this.preprocess.push(message.timings.preprocessMs);
    this.infer.push(message.timings.inferMs);
    this.postprocess.push(message.timings.postprocessMs);
    this.total.push(message.timings.totalMs);
    this.endToEnd.push(Math.max(0, message.completedAt - message.capturedAt));
    const byClass: Record<string, number> = {};
    for (const detection of message.detections) {
      byClass[detection.className] = (byClass[detection.className] ?? 0) + 1;
    }
    this.lastQueueDepth = message.queueDepth;
    this.lastResult = {
      frameId: message.frameId,
      count: message.detections.length,
      byClass,
      at: now,
    };
    this.sampleHeap();
  }

  recordDrop(reason: DropReason): void {
    tallyDrop(this.drops, reason);
  }

  recordError(message: string): void {
    if (this.errors.length < 50) this.errors.push(message);
  }

  /** Called from the overlay's rAF loop, once per rendered frame. */
  recordUiFrame(timestamp: number): void {
    if (this.lastUiTimestamp !== null) {
      const interval = timestamp - this.lastUiTimestamp;
      // Ignore tab-switch / debugger pauses so P95 describes real rendering.
      if (interval > 0 && interval < 1000) this.uiIntervals.push(interval);
    }
    this.lastUiTimestamp = timestamp;
    this.uiWindow.add(timestamp);
  }

  private sampleHeap(): void {
    const current = readHeapBytes();
    if (current === null) return;
    if (this.heapPeak === null || current > this.heapPeak) this.heapPeak = current;
  }

  snapshot(): PipelineStats {
    const now = performance.now();
    return {
      sentFrames: this.sentFrames,
      results: this.resultCount,
      drops: { ...this.drops },
      inferenceFps: this.inferenceWindow.rate(now),
      uiFps: this.uiWindow.rate(now),
      uiFrameIntervalP95Ms: percentile(this.uiIntervals.snapshot(), 95),
      longTasks: this.longTasks.snapshot(),
      timings: {
        preprocess: this.preprocess.stats(),
        infer: this.infer.stats(),
        postprocess: this.postprocess.stats(),
        total: this.total.stats(),
        endToEnd: this.endToEnd.stats(),
      },
      detections: {
        lastCount: this.lastResult?.count ?? 0,
        byClass: this.lastResult?.byClass ?? {},
        lastFrameId: this.lastResult?.frameId ?? null,
        lastReceivedAt: this.lastResult?.at ?? null,
      },
      queueDepth: this.lastQueueDepth,
      heap: {
        beforeBytes: this.heapBefore,
        currentBytes: readHeapBytes(),
        peakBytes: this.heapPeak,
      },
      errors: [...this.errors],
    };
  }
}
