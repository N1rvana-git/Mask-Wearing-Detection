/**
 * Phase 4 interaction layer: dual-source capture, Worker-driven inference,
 * 60 fps overlay and the diagnostics HUD.
 *
 * Threading contract: the main thread never runs inference. It captures at
 * `CAPTURE_FPS` (30 Hz by default), transfers an `ImageBitmap`, and repaints the
 * overlay on every rAF tick from the *latest* result. That is why a 164 ms WASM
 * inference cannot stall the UI.
 *
 * Lifecycle contract: every start/stop pair creates and destroys a Worker.
 * `stopDetection()` stops `MediaStream` tracks, awaits the Worker's own release
 * report (`ImageBitmap.close()` + `session.release()`), then `terminate()`s it,
 * so switching backends really does dispose before rebuilding.
 */

import type { BackendPreference } from '../engine';
import {
  dropReasonLabel,
  type WorkerReadyMessage,
  type WorkerStatusMessage,
} from '../worker/protocol';
import {
  STAGE_LABELS,
  createFrameSource,
  describeError,
  describeSpec,
  queryAppElements,
  setText,
  type ClientAudit,
  type Phase4Api,
  type SourceSpec,
  type StopInfo,
} from './dom';
import { InferenceWorkerClient } from './engineClient';
import { createHudTicker, renderHud } from './hud';
import { StatsCollector, readHeapBytes, type PipelineStats } from './metrics';
import { CLASS_COLORS, OverlayRenderer } from './overlayRenderer';
import {
  runFrameBatch as executeFrameBatch,
  runSampleOnce as executeSampleOnce,
} from './reconcile';
import { describeCameraError, type FrameSource } from './sources';

export type { Phase4Api } from './dom';

/** Capture cadence: 30 Hz is enough for detection and leaves rAF free for 60 fps UI. */
const CAPTURE_FPS = 30;
/** HUD refresh cadence while the page is visible (4 Hz). */
const HUD_REFRESH_MS = 250;

interface Session {
  client: InferenceWorkerClient;
  source: FrameSource;
  ready: WorkerReadyMessage;
  backend: BackendPreference;
  spec: SourceSpec;
  stats: StatsCollector;
  captureTimer: number | null;
  frameId: number;
  capturing: boolean;
  startedAt: number;
}

declare global {
  interface Window {
    __PHASE4__?: Phase4Api;
    __PHASE4_ERROR__?: string;
  }
}

// ---------------------------------------------------------------------------
// DOM & module state
// ---------------------------------------------------------------------------
const els = queryAppElements();

let session: Session | null = null;
let finalStats: PipelineStats | null = null;
let lastClientAudit: ClientAudit | null = null;
let selectedSpec: SourceSpec = { kind: 'camera' };
let busy = false;
let stopPromise: Promise<StopInfo> | null = null;
/** Monotonic start token: a stop/pagehide invalidates an in-flight start. */
let startEpoch = 0;
/** The future session's resources, so Stop can cancel a cold start mid-download. */
let pendingStart: { client: InferenceWorkerClient; source: FrameSource; stats: StatsCollector } | null = null;
/** Set by pagehide; prevents an in-flight start from publishing a session into a hidden/BFCache page. */
let pageUnloading = false;
let statusLog: string[] = [];

/**
 * Lifecycle counters, exposed through `window.__PHASE4__.getState()`.
 * They make the "dispose before rebuild" contract verifiable from the outside:
 * a backend switch must increment `starts`, `stops` and `workersDisposed` by one.
 */
const lifecycle = {
  starts: 0,
  stops: 0,
  workersDisposed: 0,
  workerTerminated: 0,
  sourceStops: 0,
};

const renderer = new OverlayRenderer({
  canvas: els.overlay,
  video: els.video,
  isMirrored: () => isMirrorActive(),
  onFrame: (timestamp) => {
    session?.stats.recordUiFrame(timestamp);
  },
});

// ---------------------------------------------------------------------------
// UI helpers
// ---------------------------------------------------------------------------
function showError(message: string | null): void {
  els.error.hidden = message === null;
  els.error.textContent = message ?? '';
  if (message) window.__PHASE4_ERROR__ = message;
}

function setSourceButtonsEnabled(enabled: boolean): void {
  for (const button of els.sourceButtons) button.disabled = !enabled;
}

function setBusy(next: boolean): void {
  busy = next;
  els.start.disabled = next;
  // Stop only becomes available once a session is live.
  els.stop.disabled = true;
  els.backend.disabled = next;
  // Switching the pixel source mid-session would leave the old source running
  // while the UI labels a different one. Re-enable only after teardown.
  setSourceButtonsEnabled(!next && session === null);
}

function isMirrorActive(): boolean {
  if (!els.mirror.checked) return false;
  // Only video sources are mirrored (front camera / selfie video). A still image
  // has no mirrored counterpart in the DOM, so mirroring it would desync boxes.
  const kind =
    session?.source.kind ??
    (selectedSpec.kind === 'camera' || selectedSpec.kind === 'video-file' ? 'camera' : 'image-file');
  return kind === 'camera' || kind === 'video-file';
}

function setStage(stage: WorkerStatusMessage['stage'], percent: number | null, message?: string): void {
  setText(els.stageName, STAGE_LABELS[stage]);
  els.progress.value = percent ?? 0;
  setText(els.stagePercent, percent === null ? '' : `${percent}%`);
  if (message !== undefined) {
    setText(els.stageMessage, message);
    statusLog.push(`[${stage}] ${message}`);
    if (statusLog.length > 40) statusLog = statusLog.slice(-40);
  }
  els.stageName.dataset.stage = stage;
}

function currentSpecLabel(spec: SourceSpec): string {
  return describeSpec(spec, { facing: els.facing.value, resolution: els.resolution.value });
}

function updatePlaceholder(): void {
  if (session) {
    els.placeholder.hidden = true;
    return;
  }
  els.placeholder.hidden = false;
  setText(els.placeholder, `已选择：${currentSpecLabel(selectedSpec)} · 点击「开始检测」`);
}

function updateHud(): void {
  const snapshot = session?.stats.snapshot() ?? finalStats;
  renderHud(els.hud, session?.ready ?? null, snapshot);
}

const hudTicker = createHudTicker({
  onTick: updateHud,
  intervalMs: HUD_REFRESH_MS,
});

// ---------------------------------------------------------------------------
// Start / stop lifecycle
// ---------------------------------------------------------------------------
async function startDetection(options: { backend: BackendPreference; spec: SourceSpec }): Promise<WorkerReadyMessage> {
  if (session) throw new Error('检测已在运行，请先停止。');
  if (busy) throw new Error('正在初始化，请稍候。');
  setBusy(true);
  showError(null);
  selectedSpec = options.spec;
  lastClientAudit = null;
  const epoch = ++startEpoch;
  setStage('loading-runtime', 0, '准备启动 …');

  const stats = new StatsCollector();
  stats.start();
  let source: FrameSource | null = null;
  let client: InferenceWorkerClient | null = null;

  try {
    source = await createFrameSource(options.spec, els, CAPTURE_FPS);
    if (epoch !== startEpoch) {
      source.stop();
      stats.stop();
      throw new Error('启动已被停止请求取消');
    }
    updatePlaceholder();

    client = new InferenceWorkerClient({
      onStatus: (message) => {
        if (message.stage === 'downloading') {
          const percent =
            message.loaded !== undefined && message.total !== undefined && message.total > 0
              ? Math.round((message.loaded / message.total) * 100)
              : null;
          setStage('downloading', percent, message.message);
          return;
        }
        setStage(message.stage, message.stage === 'ready' ? 100 : null, message.message);
      },
      onResult: (message) => {
        const active = session;
        if (!active) return;
        active.stats.recordResult(message);
        renderer.setResult(message);
      },
      onDropped: (message) => {
        session?.stats.recordDrop(message.reason);
      },
      onError: (message) => {
        session?.stats.recordError(message.message);
        if (message.fatal) showError(message.message);
      },
      onDisposed: () => undefined,
    });

    pendingStart = { client, source, stats };
    const ready = await client.initialize(options.backend, {
      confThreshold: 0.5,
      iouThreshold: 0.45,
    });
    if (epoch !== startEpoch || pageUnloading) {
      pendingStart = null;
      await client.dispose();
      source.stop();
      stats.stop();
      throw new Error(pageUnloading ? '页面已隐藏，启动已取消' : '启动已被停止请求取消');
    }
    pendingStart = null;

    session = {
      client,
      source,
      ready,
      backend: options.backend,
      spec: options.spec,
      stats,
      captureTimer: null,
      frameId: 0,
      capturing: false,
      startedAt: performance.now(),
    };
    renderer.applyMirror();
    renderer.start();
    startCaptureLoop();
    lifecycle.starts += 1;

    setBusy(false);
    els.start.disabled = true;
    els.stop.disabled = false;
    els.backend.disabled = false;
    setSourceButtonsEnabled(false);
    updatePlaceholder();
    updateHud();
    return ready;
  } catch (error) {
    const message =
      error instanceof Error &&
      /^(NotAllowedError|NotFoundError|NotReadableError|OverconstrainedError|SecurityError)$/.test(error.name)
        ? describeCameraError(error)
        : describeError(error);
    showError(message);
    setStage('error', null, message);
    if (pendingStart?.client === client) pendingStart = null;
    try {
      await client?.dispose();
    } catch {
      // already gone
    }
    source?.stop();
    stats.stop();
    setBusy(false);
    els.start.disabled = false;
    els.stop.disabled = true;
    els.backend.disabled = false;
    setSourceButtonsEnabled(true);
    throw error;
  }
}

function startCaptureLoop(): void {
  stopCaptureLoop();
  const active = session;
  if (!active) return;
  if (active.source.kind === 'image-file') {
    void captureFrame(active);
    return;
  }
  active.captureTimer = window.setInterval(() => {
    void captureFrame(active);
  }, Math.round(1000 / CAPTURE_FPS));
}

function stopCaptureLoop(): void {
  const active = session;
  if (active && active.captureTimer !== null) {
    window.clearInterval(active.captureTimer);
    active.captureTimer = null;
  }
}

async function captureFrame(active: Session): Promise<void> {
  if (active.capturing || session !== active) return;
  if (!active.source.isFrameAvailable()) return;
  active.capturing = true;
  try {
    const capturedAt = performance.timeOrigin + performance.now();
    const frameId = active.frameId;
    active.frameId += 1;
    const posted = await active.client.sendFrameFromElement(active.source.element, frameId, capturedAt);
    if (posted) active.stats.recordSent();
  } finally {
    active.capturing = false;
  }
}

async function stopDetection(): Promise<StopInfo> {
  if (stopPromise) return stopPromise;
  stopPromise = runStopDetection();
  try {
    return await stopPromise;
  } finally {
    stopPromise = null;
  }
}

async function runStopDetection(): Promise<StopInfo> {
  busy = true;
  els.start.disabled = true;
  els.stop.disabled = true;
  els.backend.disabled = true;
  setSourceButtonsEnabled(false);

  const pending = pendingStart;
  startEpoch += 1;
  pendingStart = null;
  if (pending) {
    pending.client.terminateNow();
    pending.source.stop();
    pending.stats.stop();
  }

  try {
    const active = session;
    if (!active) {
      const empty: StopInfo = {
        disposed: null,
        heapBytesAfter: readHeapBytes(),
        framesSent: 0,
        results: 0,
        droppedFrames: 0,
      };
      updateHud();
      return empty;
    }
    session = null;
    setStage('ready', null, '正在停止并释放资源 …');
    if (active.captureTimer !== null) {
      window.clearInterval(active.captureTimer);
      active.captureTimer = null;
    }

    active.source.stop();
    lifecycle.sourceStops += 1;
    renderer.clear();
    renderer.stop();

    const disposed = await active.client.dispose();
    lifecycle.stops += 1;
    if (disposed !== null) lifecycle.workersDisposed += 1;
    lastClientAudit = {
      counters: { ...active.client.counters },
      receivedFrameIds: [...active.client.receivedFrameIds],
    };

    active.stats.stop();
    const snapshot = active.stats.snapshot();
    finalStats = snapshot;
    renderHud(els.hud, null, snapshot);

    const info: StopInfo = {
      disposed: disposed
        ? {
            closedBitmaps: disposed.closedBitmaps,
            pendingAtDispose: disposed.pendingAtDispose,
            inFlightAtDispose: disposed.inFlightAtDispose,
            ...(disposed.closeAudit ? { closeAudit: disposed.closeAudit } : {}),
            ...(disposed.maxConcurrentPumps !== undefined
              ? { maxConcurrentPumps: disposed.maxConcurrentPumps }
              : {}),
            ...(disposed.messageAudit ? { messageAudit: disposed.messageAudit } : {}),
          }
        : null,
      heapBytesAfter: readHeapBytes(),
      framesSent: snapshot.sentFrames,
      results: snapshot.results,
      droppedFrames: snapshot.drops.total,
    };

    setStage('ready', null, '已停止，资源已释放');
    updatePlaceholder();
    return info;
  } finally {
    busy = false;
    if (session === null) {
      els.start.disabled = false;
      els.stop.disabled = true;
      els.backend.disabled = false;
      setSourceButtonsEnabled(true);
    }
  }
}

// ---------------------------------------------------------------------------
// UI wiring
// ---------------------------------------------------------------------------
function selectSource(spec: SourceSpec, activeButton: HTMLButtonElement): void {
  selectedSpec = spec;
  for (const button of els.sourceButtons) {
    button.dataset.active = button === activeButton ? 'true' : 'false';
  }
  els.placeholder.hidden = false;
  setText(els.stageMessage, `输入源：${currentSpecLabel(spec)}`);
}

els.start.addEventListener('click', () => {
  void startDetection({ backend: els.backend.value as BackendPreference, spec: selectedSpec }).catch((error) => {
    console.error('[phase4] start failed', error);
  });
});

els.stop.addEventListener('click', () => {
  void stopDetection().catch((error) => {
    console.error('[phase4] stop failed', error);
  });
});

els.backend.addEventListener('change', () => {
  if (!session) return;
  const spec = session.spec;
  const backend = els.backend.value as BackendPreference;
  void (async () => {
    setStage('loading-runtime', 0, `切换后端 → ${backend}：先释放现有 Worker …`);
    await stopDetection();
    try {
      await startDetection({ backend, spec });
    } catch (error) {
      console.error('[phase4] backend switch failed', error);
    }
  })();
});

els.mirror.addEventListener('change', () => {
  renderer.applyMirror();
  updateHud();
});

els.camera.addEventListener('click', () => selectSource({ kind: 'camera' }, els.camera));
els.synthetic.addEventListener('click', () => selectSource({ kind: 'synthetic' }, els.synthetic));
els.sampleImage.addEventListener('click', () => selectSource({ kind: 'sample-image' }, els.sampleImage));
els.pickImage.addEventListener('click', () => els.fileImage.click());
els.pickVideo.addEventListener('click', () => els.fileVideo.click());
els.fileImage.addEventListener('change', () => {
  const file = els.fileImage.files?.[0];
  if (file) selectSource({ kind: 'image-file', file }, els.pickImage);
});
els.fileVideo.addEventListener('change', () => {
  const file = els.fileVideo.files?.[0];
  if (file) selectSource({ kind: 'video-file', file }, els.pickVideo);
});

// ---------------------------------------------------------------------------
// Teardown & visibility throttling
// ---------------------------------------------------------------------------
function teardownNow(): void {
  pageUnloading = true;
  startEpoch += 1;
  hudTicker.stop();
  const pending = pendingStart;
  pendingStart = null;
  if (pending) {
    pending.client.terminateNow();
    pending.source.stop();
    pending.stats.stop();
  }
  const active = session;
  session = null;
  if (active) {
    if (active.captureTimer !== null) window.clearInterval(active.captureTimer);
    active.source.stop();
    lifecycle.sourceStops += 1;
    active.client.terminateNow();
    lifecycle.workerTerminated += 1;
  }
  // BFCache restores the exact DOM intact. Re-enable controls explicitly.
  busy = false;
  stopPromise = null;
  els.start.disabled = false;
  els.stop.disabled = true;
  els.backend.disabled = false;
  setSourceButtonsEnabled(true);
}

function onPageShow(): void {
  pageUnloading = false;
  if (session === null) {
    busy = false;
    els.start.disabled = false;
    els.stop.disabled = true;
    els.backend.disabled = false;
    setSourceButtonsEnabled(true);
  }
  updateHud();
  hudTicker.start();
}

window.addEventListener('beforeunload', teardownNow);
window.addEventListener('pagehide', teardownNow);
window.addEventListener('pageshow', onPageShow);

// Pause both capture and HUD timers while hidden so background tabs do not spin.
document.addEventListener('visibilitychange', () => {
  if (document.hidden) {
    stopCaptureLoop();
    hudTicker.pause();
    return;
  }
  const active = session;
  if (active && active.captureTimer === null) startCaptureLoop();
  hudTicker.resume();
});

// ---------------------------------------------------------------------------
// Test / E2E API
// ---------------------------------------------------------------------------
const api: Phase4Api = {
  version: 1,
  start: async (options = {}) => {
    const spec: SourceSpec =
      options.source === 'synthetic'
        ? { kind: 'synthetic' }
        : options.source === 'face-stream'
          ? { kind: 'face-stream' }
          : options.source === 'sample-image'
            ? { kind: 'sample-image' }
            : { kind: 'camera' };
    return startDetection({ backend: options.backend ?? 'auto', spec });
  },
  stop: () => stopDetection(),
  runSampleOnce: (options) =>
    executeSampleOnce(
      {
        hasSession: () => session !== null,
        isBusy: () => busy,
        setStage,
        onFatalError: (message) => {
          window.__PHASE4_ERROR__ = message;
        },
      },
      options,
    ),
  runFrameBatch: (frames) =>
    executeFrameBatch(
      {
        getSession: () => session,
        resumeCaptureLoop: startCaptureLoop,
      },
      frames,
    ),
  getStats: () => session?.stats.snapshot() ?? finalStats ?? new StatsCollector().snapshot(),
  resetStats: () => {
    session?.stats.reset();
    finalStats = null;
  },
  getState: () => ({
    running: session !== null,
    busy,
    backend: session?.backend ?? null,
    ready: session?.ready ?? null,
    source: session?.source.kind ?? (session ? null : selectedSpec.kind),
    mirror: els.mirror.checked,
    projection: renderer.projection,
    statusLog: [...statusLog],
    lifecycle: { ...lifecycle },
    clientAudit: session
      ? {
          counters: { ...session.client.counters },
          receivedFrameIds: [...session.client.receivedFrameIds],
        }
      : lastClientAudit,
  }),
  setMirror: (mirror: boolean) => {
    els.mirror.checked = mirror;
    renderer.applyMirror();
  },
  measureHeap: () => {
    const gc = (window as unknown as { gc?: () => void }).gc;
    try {
      gc?.();
    } catch {
      // --expose-gc absent: still report the raw reading
    }
    return readHeapBytes();
  },
};

const E2E_ENABLED =
  import.meta.env.DEV || new URLSearchParams(window.location.search).has('e2e');
if (E2E_ENABLED) window.__PHASE4__ = api;

console.log(
  '[phase4] overlay colours:',
  Object.entries(CLASS_COLORS)
    .map(([name, color]) => `${name}=${color}`)
    .join(' '),
);
console.log('[phase4] drop reasons:', (['busy', 'not-ready', 'disposed'] as const).map(dropReasonLabel).join(' | '));

updatePlaceholder();
updateHud();
hudTicker.start();
