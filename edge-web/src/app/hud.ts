/**
 * Phase 4 diagnostics HUD formatting, DOM rendering and visibility-aware ticker.
 */

import type { WorkerReadyMessage } from '../worker/protocol';
import type { PipelineStats } from './metrics';

/** Minimal text-bearing node surface so HUD rendering is testable without a DOM. */
export interface HudTextNode {
  textContent: string | null;
}

export interface HudElements {
  backend: HudTextNode;
  model: HudTextNode;
  init: HudTextNode;
  adapter: HudTextNode;
  coi: HudTextNode;
  threads: HudTextNode;
  pre: HudTextNode;
  infer: HudTextNode;
  post: HudTextNode;
  e2e: HudTextNode;
  inferFps: HudTextNode;
  uiFps: HudTextNode;
  rafP95: HudTextNode;
  dropped: HudTextNode;
  sent: HudTextNode;
  results: HudTextNode;
  queue: HudTextNode;
  longTasks: HudTextNode;
  detections: HudTextNode;
  heap: HudTextNode;
  smoothing: HudTextNode;
}

export function setNodeText(element: HudTextNode, value: string): void {
  if (element.textContent !== value) element.textContent = value;
}

export function formatNumber(value: number | null | undefined, digits = 1): string {
  return value === null || value === undefined || !Number.isFinite(value) ? '—' : value.toFixed(digits);
}

export function formatMiB(bytes: number | null | undefined): string {
  return bytes === null || bytes === undefined ? '—' : `${(bytes / 1048576).toFixed(2)} MiB`;
}

export function renderHud(
  hud: HudElements,
  ready: WorkerReadyMessage | null,
  snapshot: PipelineStats | null,
): void {
  if (ready) {
    setNodeText(hud.backend, ready.backend === 'webgpu' ? 'WebGPU FP16' : 'WASM FP32');
    setNodeText(hud.model, ready.modelFile);
    setNodeText(
      hud.init,
      `${formatNumber(ready.initMs, 0)} ms（会话 ${formatNumber(ready.sessionMs, 0)} / 预热 ${formatNumber(ready.warmupMs, 0)}，${ready.warmupRounds} 轮）`,
    );
    setNodeText(hud.adapter, ready.adapterInfo ?? '—');
    setNodeText(hud.coi, ready.crossOriginIsolated ? 'true' : 'false');
    setNodeText(hud.threads, String(ready.wasmThreads));
    setNodeText(hud.smoothing, `imageSmoothingQuality = ${ready.smoothingQuality}`);
  }
  if (!snapshot) {
    setNodeText(hud.inferFps, '—');
    setNodeText(hud.uiFps, '—');
    return;
  }
  setNodeText(
    hud.pre,
    `${formatNumber(snapshot.timings.preprocess.mean, 1)} ms（p95 ${formatNumber(snapshot.timings.preprocess.p95, 1)}）`,
  );
  setNodeText(
    hud.infer,
    `${formatNumber(snapshot.timings.infer.mean, 1)} ms（p95 ${formatNumber(snapshot.timings.infer.p95, 1)}）`,
  );
  setNodeText(hud.post, `${formatNumber(snapshot.timings.postprocess.mean, 2)} ms`);
  setNodeText(
    hud.e2e,
    `${formatNumber(snapshot.timings.endToEnd.mean, 1)} ms（p95 ${formatNumber(snapshot.timings.endToEnd.p95, 1)}）`,
  );
  setNodeText(hud.inferFps, `${formatNumber(snapshot.inferenceFps, 1)} fps`);
  setNodeText(hud.uiFps, `${formatNumber(snapshot.uiFps, 1)} fps`);
  setNodeText(hud.rafP95, `${formatNumber(snapshot.uiFrameIntervalP95Ms, 2)} ms`);
  setNodeText(
    hud.dropped,
    `${snapshot.drops.total}（busy ${snapshot.drops.busy} / notReady ${snapshot.drops.notReady} / disposed ${snapshot.drops.disposed}）`,
  );
  setNodeText(hud.sent, String(snapshot.sentFrames));
  setNodeText(hud.results, String(snapshot.results));
  setNodeText(hud.queue, `${snapshot.queueDepth} / 1 slot`);
  setNodeText(
    hud.longTasks,
    snapshot.longTasks.supported
      ? `${snapshot.longTasks.count} 次，最长 ${formatNumber(snapshot.longTasks.maxMs, 1)} ms`
      : '不支持 longtask API',
  );
  const byClass = snapshot.detections.byClass;
  const classText = Object.keys(byClass)
    .sort()
    .map((name) => `${name} ${byClass[name]}`)
    .join(' / ');
  setNodeText(hud.detections, `${snapshot.detections.lastCount}${classText ? `（${classText}）` : ''}`);
  setNodeText(hud.heap, formatMiB(snapshot.heap.currentBytes));
}

export interface HudTickerOptions {
  onTick: () => void;
  intervalMs?: number;
  isHidden?: () => boolean;
  setIntervalFn?: (callback: () => void, ms: number) => ReturnType<typeof setInterval>;
  clearIntervalFn?: (handle: ReturnType<typeof setInterval>) => void;
}

export interface HudTicker {
  start(): void;
  pause(): void;
  resume(options?: { immediate?: boolean }): void;
  stop(): void;
  isRunning(): boolean;
}

/**
 * Visibility-aware 4 Hz HUD refresh scheduler.
 *
 * Truly clears the underlying interval when hidden or torn down so background
 * tabs / BFCache pages do not spin statistics snapshots or DOM writes, and
 * guarantees at most one live interval even under repeated start/resume calls.
 */
export function createHudTicker(options: HudTickerOptions): HudTicker {
  const intervalMs = options.intervalMs ?? 250;
  const isHidden = options.isHidden ?? (() => typeof document !== 'undefined' && document.hidden);
  const setIntervalFn =
    options.setIntervalFn ?? ((callback: () => void, ms: number) => globalThis.setInterval(callback, ms));
  const clearIntervalFn =
    options.clearIntervalFn ?? ((handle: ReturnType<typeof setInterval>) => globalThis.clearInterval(handle));

  let active = false;
  let paused = false;
  let timer: ReturnType<typeof setInterval> | null = null;

  const clearTimer = (): void => {
    if (timer !== null) {
      clearIntervalFn(timer);
      timer = null;
    }
  };

  const schedule = (): void => {
    if (timer !== null || !active || paused || isHidden()) return;
    timer = setIntervalFn(() => {
      if (!active || paused || isHidden()) {
        clearTimer();
        return;
      }
      options.onTick();
    }, intervalMs);
  };

  return {
    start(): void {
      active = true;
      paused = false;
      if (isHidden()) {
        clearTimer();
        return;
      }
      schedule();
    },
    pause(): void {
      paused = true;
      clearTimer();
    },
    resume(resumeOptions?: { immediate?: boolean }): void {
      const wasPausedOrCleared = paused || timer === null;
      paused = false;
      if (!active || isHidden()) {
        clearTimer();
        return;
      }
      if (!wasPausedOrCleared) return;
      if (resumeOptions?.immediate !== false) {
        options.onTick();
      }
      schedule();
    },
    stop(): void {
      active = false;
      paused = false;
      clearTimer();
    },
    isRunning(): boolean {
      return timer !== null;
    },
  };
}
