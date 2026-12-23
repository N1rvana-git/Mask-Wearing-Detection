import { describe, expect, it, vi } from 'vitest';
import {
  createHudTicker,
  formatMiB,
  formatNumber,
  renderHud,
  type HudElements,
  type HudTextNode,
} from '../src/app/hud';
import type { PipelineStats } from '../src/app/metrics';
import type { WorkerReadyMessage } from '../src/worker/protocol';

function makeFakeClock() {
  let nextId = 1;
  const timers = new Map<number, { fn: () => void; ms: number }>();
  const setCalls: number[] = [];
  const clearCalls: number[] = [];

  const setIntervalFn = (fn: () => void, ms: number): ReturnType<typeof setInterval> => {
    const id = nextId++;
    timers.set(id, { fn, ms });
    setCalls.push(ms);
    return id as unknown as ReturnType<typeof setInterval>;
  };

  const clearIntervalFn = (handle: ReturnType<typeof setInterval>): void => {
    const id = handle as unknown as number;
    clearCalls.push(id);
    timers.delete(id);
  };

  const fireAll = (): void => {
    for (const entry of [...timers.values()]) {
      entry.fn();
    }
  };

  return { timers, setCalls, clearCalls, setIntervalFn, clearIntervalFn, fireAll };
}

function makeHudElements(): HudElements {
  const node = (): HudTextNode => ({ textContent: '' });
  return {
    backend: node(),
    model: node(),
    init: node(),
    adapter: node(),
    coi: node(),
    threads: node(),
    pre: node(),
    infer: node(),
    post: node(),
    e2e: node(),
    inferFps: node(),
    uiFps: node(),
    rafP95: node(),
    dropped: node(),
    sent: node(),
    results: node(),
    queue: node(),
    longTasks: node(),
    detections: node(),
    heap: node(),
    smoothing: node(),
  };
}

describe('createHudTicker', () => {
  it('pauses when hidden, refreshes once on visible resume, and restores 250ms cadence', () => {
    const clock = makeFakeClock();
    let hidden = false;
    const onTick = vi.fn();

    const ticker = createHudTicker({
      onTick,
      intervalMs: 250,
      isHidden: () => hidden,
      setIntervalFn: clock.setIntervalFn,
      clearIntervalFn: clock.clearIntervalFn,
    });

    ticker.start();
    expect(ticker.isRunning()).toBe(true);
    expect(clock.timers.size).toBe(1);
    expect(clock.setCalls).toEqual([250]);

    clock.fireAll();
    expect(onTick).toHaveBeenCalledTimes(1);

    // Tab goes hidden -> interval is genuinely cleared, no background ticks.
    hidden = true;
    ticker.pause();
    expect(ticker.isRunning()).toBe(false);
    expect(clock.timers.size).toBe(0);
    clock.fireAll();
    expect(onTick).toHaveBeenCalledTimes(1);

    // Calling resume while still hidden keeps timer stopped.
    ticker.resume();
    expect(ticker.isRunning()).toBe(false);
    expect(onTick).toHaveBeenCalledTimes(1);

    // Tab becomes visible -> immediate refresh once + single 250ms interval restored.
    hidden = false;
    ticker.resume();
    expect(onTick).toHaveBeenCalledTimes(2);
    expect(ticker.isRunning()).toBe(true);
    expect(clock.timers.size).toBe(1);

    clock.fireAll();
    expect(onTick).toHaveBeenCalledTimes(3);
  });

  it('does not leak timers after stop() and supports BFCache stop -> start recovery', () => {
    const clock = makeFakeClock();
    let hidden = false;
    const onTick = vi.fn();

    const ticker = createHudTicker({
      onTick,
      isHidden: () => hidden,
      setIntervalFn: clock.setIntervalFn,
      clearIntervalFn: clock.clearIntervalFn,
    });

    ticker.start();
    expect(clock.timers.size).toBe(1);

    // pagehide / beforeunload -> stop() clears timer and prevents resume() without start().
    ticker.stop();
    expect(ticker.isRunning()).toBe(false);
    expect(clock.timers.size).toBe(0);

    ticker.resume();
    expect(ticker.isRunning()).toBe(false);
    expect(onTick).toHaveBeenCalledTimes(0);

    // pageshow (BFCache restore) -> start() re-arms a single interval.
    ticker.start();
    expect(ticker.isRunning()).toBe(true);
    expect(clock.timers.size).toBe(1);
    clock.fireAll();
    expect(onTick).toHaveBeenCalledTimes(1);
  });

  it('is idempotent on repeated start/pause/resume/stop and never stacks intervals', () => {
    const clock = makeFakeClock();
    let hidden = false;
    const onTick = vi.fn();

    const ticker = createHudTicker({
      onTick,
      isHidden: () => hidden,
      setIntervalFn: clock.setIntervalFn,
      clearIntervalFn: clock.clearIntervalFn,
    });

    ticker.start();
    ticker.start();
    ticker.resume();
    ticker.resume();
    expect(clock.timers.size).toBe(1);
    expect(clock.setCalls).toHaveLength(1);
    expect(onTick).toHaveBeenCalledTimes(0);

    ticker.pause();
    ticker.pause();
    expect(clock.timers.size).toBe(0);
    expect(clock.clearCalls).toHaveLength(1);

    ticker.resume();
    ticker.resume();
    expect(clock.timers.size).toBe(1);
    expect(clock.setCalls).toHaveLength(2);
    expect(onTick).toHaveBeenCalledTimes(1);

    ticker.stop();
    ticker.stop();
    expect(clock.timers.size).toBe(0);
    expect(clock.clearCalls).toHaveLength(2);
  });

  it('defers scheduling if started while hidden and arms once visible', () => {
    const clock = makeFakeClock();
    let hidden = true;
    const onTick = vi.fn();

    const ticker = createHudTicker({
      onTick,
      isHidden: () => hidden,
      setIntervalFn: clock.setIntervalFn,
      clearIntervalFn: clock.clearIntervalFn,
    });

    ticker.start();
    expect(ticker.isRunning()).toBe(false);
    expect(clock.timers.size).toBe(0);

    hidden = false;
    ticker.resume();
    expect(ticker.isRunning()).toBe(true);
    expect(clock.timers.size).toBe(1);
    expect(onTick).toHaveBeenCalledTimes(1);
  });
});

describe('HUD formatting and renderHud', () => {
  it('formats numbers and MiB values safely', () => {
    expect(formatNumber(12.345, 1)).toBe('12.3');
    expect(formatNumber(null)).toBe('—');
    expect(formatNumber(Number.NaN)).toBe('—');
    expect(formatMiB(1048576 * 2.5)).toBe('2.50 MiB');
    expect(formatMiB(null)).toBe('—');
  });

  it('renders fallback placeholders when snapshot is null and full metrics when present', () => {
    const hud = makeHudElements();
    renderHud(hud, null, null);
    expect(hud.inferFps.textContent).toBe('—');
    expect(hud.uiFps.textContent).toBe('—');

    const ready: WorkerReadyMessage = {
      type: 'ready',
      backend: 'webgpu',
      model: 'fp16',
      modelFile: 'yolo11n_mask_fp16.onnx',
      modelSource: 'cache',
      modelSha256Verified: true,
      fallbackReason: null,
      initMs: 320,
      engineInitMs: 280,
      sessionMs: 200,
      warmupMs: 80,
      warmupRounds: 2,
      crossOriginIsolated: true,
      hardwareConcurrency: 8,
      wasmThreads: 4,
      smoothingQuality: 'low',
      adapterInfo: 'Test GPU',
    };
    const snapshot: PipelineStats = {
      sentFrames: 30,
      results: 25,
      errors: [],
      queueDepth: 0,
      drops: { total: 5, busy: 5, notReady: 0, disposed: 0 },
      timings: {
        preprocess: { count: 25, mean: 2.1, p50: 2.0, p95: 3.2, min: 1.5, max: 4.0, last: 2.0 },
        infer: { count: 25, mean: 31.4, p50: 31.0, p95: 35.6, min: 28.0, max: 40.0, last: 31.0 },
        postprocess: { count: 25, mean: 0.45, p50: 0.4, p95: 0.7, min: 0.3, max: 1.0, last: 0.4 },
        total: { count: 25, mean: 34.0, p50: 33.5, p95: 38.0, min: 30.0, max: 43.0, last: 33.5 },
        endToEnd: { count: 25, mean: 36.2, p50: 36.0, p95: 41.5, min: 31.0, max: 45.0, last: 36.0 },
      },
      inferenceFps: 25.0,
      uiFps: 60.0,
      uiFrameIntervalP95Ms: 16.72,
      longTasks: { supported: true, count: 0, maxMs: 0, totalMs: 0, recentMs: [] },
      detections: {
        lastCount: 2,
        byClass: { R_mask: 1, N_mask: 1 },
        lastFrameId: 24,
        lastReceivedAt: 1000,
      },
      heap: { beforeBytes: 8 * 1048576, currentBytes: 10 * 1048576, peakBytes: 12 * 1048576 },
    };

    renderHud(hud, ready, snapshot);
    expect(hud.backend.textContent).toBe('WebGPU FP16');
    expect(hud.model.textContent).toBe('yolo11n_mask_fp16.onnx');
    expect(hud.inferFps.textContent).toBe('25.0 fps');
    expect(hud.uiFps.textContent).toBe('60.0 fps');
    expect(hud.detections.textContent).toBe('2（N_mask 1 / R_mask 1）');
    expect(hud.heap.textContent).toBe('10.00 MiB');
  });
});
