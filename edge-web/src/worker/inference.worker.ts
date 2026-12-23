/**
 * Phase 4 inference Worker: dedicated module worker that owns the ONNX Runtime
 * session, the single 640x640 `OffscreenCanvas` and the latest-frame-only slot.
 *
 * Why a Worker at all: WASM FP32 inference is ~164 ms/frame in Phase 3. On the
 * main thread that alone would produce a `longtask` every frame and freeze the
 * UI at ~6 fps. Moving only the inference here lets the capture loop and the
 * overlay keep a 60 fps rAF cadence regardless of inference speed.
 *
 * Memory red lines enforced in this file:
 *   1. exactly one `OffscreenCanvas` (640x640) and one 4.9 MB NCHW buffer,
 *      allocated once at `init` and reused for every frame;
 *   2. `imageSmoothingEnabled/Quality` is applied explicitly before each draw
 *      (`'low'` only - see `engine/modelConfig.ts`);
 *   3. every `ImageBitmap` that enters the Worker leaves through exactly one
 *      `.close()`: processed (`finally`), superseded by the slot, rejected
 *      before ready, or rejected after dispose.
 *
 * Zero-copy: the main thread builds the `ImageBitmap` and transfers it; the
 * Worker never copies pixel data back. Results are small JSON-ish objects.
 */

import { summarizeTensor } from '../compare';
import {
  MaskDetectorEngine,
  WEBGPU_ROUTE,
  WASM_ROUTE,
  WORKER_CANVAS,
  computeLetterbox,
  drawLetterbox,
  applyLetterboxSmoothing,
  probeWebGpuAdapter,
  rgbaToNchwFloat32,
  type ProductionRoute,
  type WebGpuProbe,
} from '../engine';
import { LatestFrameOnlyQueue } from './backpressure';
import type {
  MainToWorkerMessage,
  WorkerDisposedMessage,
  WorkerFrameMessage,
  WorkerInitMessage,
  WorkerReadyMessage,
  WorkerResultMessage,
  WorkerStage,
  WorkerStatusMessage,
  WorkerToMainMessage,
} from './protocol';

// The project compiles against `lib: ["DOM"]` (no `lib.webworker`), so the
// Worker scope is declared structurally instead of pulling in a second, mutually
// conflicting global lib.
interface WorkerScope {
  readonly crossOriginIsolated?: boolean;
  readonly hardwareConcurrency?: number;
  addEventListener(type: 'message', listener: (event: MessageEvent<MainToWorkerMessage>) => void): void;
  postMessage(message: WorkerToMainMessage): void;
}

const scope = self as unknown as WorkerScope;

// ---------------------------------------------------------------------------
// Worker state
// ---------------------------------------------------------------------------
let engine: MaskDetectorEngine | null = null;
let canvas: OffscreenCanvas | null = null;
let ctx: OffscreenCanvasRenderingContext2D | null = null;
let nchwBuffer: Float32Array | null = null;

let ready = false;
let initializing = false;
let disposed = false;
let closedBitmaps = 0;
let initAbortController: AbortController | null = null;
let initPromise: Promise<void> | null = null;
let lastReportedPercent = -1;
let lastReportedBytesBucket = -1;
/** Why auto mode skipped/failed the GPU route (surfaced in `ready`). */
let autoFallbackReason: string | null = null;
let confThreshold = 0.5;
let iouThreshold = 0.45;
let stage: WorkerStage = 'loading-runtime';
/** `imageSmoothingQuality` read back from the canvas after each draw. */
let smoothingQuality: ImageSmoothingQuality = WORKER_CANVAS.smoothingQuality;
let currentPump: Promise<void> | null = null;
let inFlightFrameId: number | null = null;
let activePumps = 0;
let maxActivePumps = 0;

/** Per-path close audit, so the dispose report can prove where each close happened. */
const closeAudit = { processed: 0, superseded: 0, notReady: 0, disposed: 0, guard: 0 };

/** Message-level counters (useful when frames and results do not add up). */
const messageAudit = { framesReceived: 0, resultsPosted: 0, errorsPosted: 0, droppedPosted: 0 };

const queue = new LatestFrameOnlyQueue<WorkerFrameMessage>({
  close: (item) => {
    closeBitmap(item.bitmap);
  },
  onDropped: (frameId, reason) => {
    if (reason === 'busy') closeAudit.superseded += 1;
    else closeAudit.disposed += 1;
    messageAudit.droppedPosted += 1;
    post({ type: 'dropped', frameId, reason });
  },
});

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------
function post(message: WorkerToMainMessage): void {
  scope.postMessage(message);
}

function describeError(error: unknown): string {
  return error instanceof Error ? `${error.name}: ${error.message}` : String(error);
}

/**
 * The single choke point for releasing frame bitmaps. Counting here makes the
 * "every ImageBitmap is closed" claim checkable from the main thread
 * (`disposed.closedBitmaps` + per-frame `dropped` messages).
 */
function closeBitmap(bitmap: ImageBitmap): void {
  try {
    bitmap.close();
  } catch {
    // `ImageBitmap.close()` is specified as idempotent, but Chromium has been
    // observed to throw InvalidStateError on an already-detached bitmap. A
    // duplicate-close must not abort the frame loop or skip the audit counter.
  } finally {
    closedBitmaps += 1;
  }
}

function abortError(): Error {
  const error = new Error('inference.worker: initialization aborted by dispose()');
  error.name = 'AbortError';
  return error;
}

function postStatus(message: Omit<WorkerStatusMessage, 'type'>): void {
  post({ type: 'status', ...message });
}

function workerIsolated(): boolean {
  return scope.crossOriginIsolated === true;
}

function formatAdapter(probe: WebGpuProbe | null): string | null {
  if (!probe || !probe.adapter) return null;
  const { vendor, architecture, device, description } = probe.adapter;
  const label = [vendor, architecture, device, description].filter((part) => part.length > 0).join(':');
  return label.length > 0 ? label : null;
}

/** Create (once) the OffscreenCanvas + NCHW buffer used by every frame. */
function ensureCanvas(): OffscreenCanvasRenderingContext2D {
  if (!canvas) {
    canvas = new OffscreenCanvas(WORKER_CANVAS.width, WORKER_CANVAS.height);
    const context = canvas.getContext('2d', {
      alpha: false,
      willReadFrequently: WORKER_CANVAS.readFrequently,
    });
    if (!context) throw new Error('inference.worker: OffscreenCanvas 2d context unavailable');
    ctx = context;
  }
  if (!nchwBuffer) {
    // 3 * 640 * 640 * 4 B = 4.9 MB, allocated exactly once.
    nchwBuffer = new Float32Array(3 * WORKER_CANVAS.width * WORKER_CANVAS.height);
  }
  const context = ctx;
  if (!context) throw new Error('inference.worker: canvas context lost');
  // Red line: apply smoothing explicitly and read it back, so the `ready`
  // message can prove the Worker is not using the 'high' default.
  smoothingQuality = applyLetterboxSmoothing(context, WORKER_CANVAS.smoothingQuality);
  return context;
}

// ---------------------------------------------------------------------------
// Initialisation
// ---------------------------------------------------------------------------
async function handleInit(message: WorkerInitMessage): Promise<void> {
  if (disposed) {
    post({ type: 'error', message: 'inference.worker: init() after dispose()', fatal: true });
    return;
  }
  if (initializing || ready || engine) {
    post({ type: 'error', message: 'inference.worker: init() called twice', fatal: false });
    return;
  }

  initializing = true;
  const startedAt = performance.now();
  const controller = new AbortController();
  initAbortController = controller;
  autoFallbackReason = null;
  confThreshold = message.confThreshold ?? confThreshold;
  iouThreshold = message.iouThreshold ?? iouThreshold;

  try {
    ensureCanvas();
    const signal = controller.signal;
    const outcome =
      message.preferredBackend === 'wasm'
        ? await initRoute(WASM_ROUTE, message.cacheName, signal)
        : message.preferredBackend === 'webgpu'
          ? await initRoute(WEBGPU_ROUTE, message.cacheName, signal)
          : await initAuto(message.cacheName, signal);

    // A dispose can land while the session download/compile await was pending.
    // Never let this init resurrect a destroyed Worker or retain its session.
    if (disposed) {
      await releaseEngine();
      return;
    }

    const route = outcome.route;
    const diagnostics = outcome.engine.diagnostics;
    if (!diagnostics) throw new Error('inference.worker: engine reported no diagnostics');

    const payload: WorkerReadyMessage = {
      type: 'ready',
      backend: diagnostics.backend,
      model: route.variant,
      modelFile: route.fileName,
      modelSource: diagnostics.model.source,
      modelSha256Verified: diagnostics.model.sha256Verified,
      fallbackReason: diagnostics.fallbackReason ?? autoFallbackReason,
      initMs: performance.now() - startedAt,
      engineInitMs: diagnostics.initMs,
      sessionMs: diagnostics.sessionMs,
      warmupMs: diagnostics.warmupMs,
      warmupRounds: diagnostics.warmupRounds,
      crossOriginIsolated: workerIsolated(),
      wasmThreads: diagnostics.wasm.numThreads,
      hardwareConcurrency: diagnostics.wasm.hardwareConcurrency,
      smoothingQuality,
      adapterInfo: formatAdapter(diagnostics.webgpu ?? outcome.engine.lastWebGpuProbe),
    };
    // Last barrier before publishing `ready`: a dispose that landed while the
    // payload was assembled must win, otherwise handleFrame() would accept
    // frames into a session that is already being released.
    if (disposed) {
      await releaseEngine();
      return;
    }
    ready = true;
    stage = 'ready';
    post({ type: 'status', stage: 'ready', message: `${route.displayName} ready` });
    post(payload);
  } catch (error) {
    ready = false;
    stage = 'error';
    if (!disposed) {
      post({ type: 'status', stage: 'error', message: describeError(error) });
      post({ type: 'error', message: describeError(error), fatal: true });
    }
    await releaseEngine();
  } finally {
    initializing = false;
    if (initAbortController === controller) initAbortController = null;
  }
}

interface InitOutcome {
  engine: MaskDetectorEngine;
  route: ProductionRoute;
}

/** `auto`: WebGPU route first, WASM route only if the GPU route truly fails. */
async function initAuto(cacheName: string | undefined, signal: AbortSignal): Promise<InitOutcome> {
  const probe = await probeWebGpuAdapter();
  if (disposed || signal.aborted) throw abortError();
  autoFallbackReason = probe.available ? null : `WebGPU unavailable: ${probe.error ?? 'unknown reason'}`;
  postStatus({
    stage: 'compiling',
    message: `worker webgpu probe: ${probe.available ? 'adapter ok' : `unavailable (${probe.error ?? 'unknown'})`}`,
  });
  if (probe.available) {
    try {
      return await initRoute(WEBGPU_ROUTE, cacheName, signal);
    } catch (error) {
      // A dispose during the GPU attempt is not a reason to degrade: the Worker
      // is going away, so stop before touching the WASM cache/network.
      if (disposed || signal.aborted) throw abortError();
      autoFallbackReason = `WebGPU route failed: ${describeError(error)}`;
      postStatus({
        stage: 'compiling',
        message: `WebGPU route failed (${describeError(error)}); degrading to WASM FP32_sim`,
      });
      await releaseEngine();
      if (disposed || signal.aborted) throw abortError();
    }
  }
  return initRoute(WASM_ROUTE, cacheName, signal);
}

/** Load + compile + warm-up exactly one frozen route (no silent model swap). */
async function initRoute(
  route: ProductionRoute,
  cacheName: string | undefined,
  signal: AbortSignal,
): Promise<InitOutcome> {
  stage = 'loading-runtime';
  lastReportedPercent = -1;
  lastReportedBytesBucket = -1;
  const startedEngine = new MaskDetectorEngine();
  let backend;
  try {
    backend = await startedEngine.init(
      route.url,
      route.sha256,
      route.backend,
      (loaded, total) => {
        if (total > 0) {
          // 5 % buckets: the stream fires 500-1400 times per model.
          const bucket = Math.floor(Math.round((loaded / total) * 100) / 5) * 5;
          if (bucket === lastReportedPercent) return;
          lastReportedPercent = bucket;
          postStatus({ stage: 'downloading', loaded, total });
          return;
        }
        // No Content-Length: throttle on transferred bytes instead of dropping
        // every update (the UI still needs liveness during a chunked download).
        const byteBucket = Math.floor(loaded / (256 * 1024));
        if (byteBucket === lastReportedBytesBucket) return;
        lastReportedBytesBucket = byteBucket;
        postStatus({ stage: 'downloading', loaded, total: 0 });
      },
      {
        cacheName,
        signal,
        onStatus: (text) => postStatus({ stage, message: text }),
        onStage: (nextStage, detail) => {
          stage = nextStage;
          lastReportedPercent = -1;
          lastReportedBytesBucket = -1;
          postStatus({ stage: nextStage, message: detail });
        },
      },
    );
    if (disposed || signal.aborted) throw abortError();
  } catch (error) {
    // Never leave a half-built session behind: a failed WebGPU route must not
    // keep GPU buffers alive while the WASM route is being loaded.
    try {
      await startedEngine.dispose();
    } catch {
      // release is best-effort here; the original error is what matters
    }
    throw error;
  }
  if (backend !== route.backend) {
    await startedEngine.dispose();
    throw new Error(`inference.worker: requested ${route.backend} but engine reported ${backend}`);
  }
  if (disposed || signal.aborted) {
    await startedEngine.dispose();
    throw abortError();
  }
  engine = startedEngine;
  return { engine: startedEngine, route };
}

async function releaseEngine(): Promise<void> {
  const activeEngine = engine;
  engine = null;
  if (!activeEngine) return;
  try {
    await activeEngine.dispose();
  } catch (error) {
    post({ type: 'error', message: `dispose failed: ${describeError(error)}`, fatal: false });
  }
}

// ---------------------------------------------------------------------------
// Frame pipeline (latest-frame-only, single slot)
// ---------------------------------------------------------------------------
function handleFrame(message: WorkerFrameMessage): void {
  messageAudit.framesReceived += 1;
  if (disposed) {
    closeAudit.disposed += 1;
    messageAudit.droppedPosted += 1;
    closeBitmap(message.bitmap);
    post({ type: 'dropped', frameId: message.frameId, reason: 'disposed' });
    return;
  }
  if (!ready) {
    closeAudit.notReady += 1;
    messageAudit.droppedPosted += 1;
    closeBitmap(message.bitmap);
    post({ type: 'dropped', frameId: message.frameId, reason: 'not-ready' });
    return;
  }
  const action = queue.offer(message);
  if (action === 'run-now') scheduleFlush();
}

let flushScheduled = false;

/**
 * Start inference on the next **macrotask**, not immediately.
 *
 * ORT's WASM call blocks this thread, so frame messages pile up in the Worker's
 * task queue while an inference runs. Starting inference inline on the first
 * frame of a burst would dispatch the remaining frames one-per-inference and the
 * single slot would never see a second frame - no drops and an unbounded
 * backlog. Waiting one macrotask lets every already-queued frame message be
 * dispatched first; they coalesce into the slot (older ones closed + reported as
 * `busy` drops) and only the freshest frame is inferred.
 */
function scheduleFlush(): void {
  if (flushScheduled) return;
  flushScheduled = true;
  setTimeout(() => {
    flushScheduled = false;
    if (disposed || currentPump) return;
    const first = queue.claim();
    if (first === null) return;
    startPump(first);
  }, 0);
}

function startPump(first: WorkerFrameMessage): void {
  if (currentPump) {
    // Defensive: should be unreachable because `offer` only returns `run-now`
    // from the idle state, which implies no pump. Never leak the bitmap anyway.
    closeAudit.guard += 1;
    closeBitmap(first.bitmap);
    post({ type: 'error', message: 'inference.worker: frame pipeline already running', fatal: false });
    queue.finishCurrent();
    return;
  }
  activePumps += 1;
  if (activePumps > maxActivePumps) maxActivePumps = activePumps;
  currentPump = (async () => {
    let current: WorkerFrameMessage | null = first;
    while (current !== null) {
      inFlightFrameId = current.frameId;
      try {
        await processFrame(current);
      } catch (error) {
        // processFrame catches normal inference errors; this is the defensive
        // path for an unexpected throw in its bookkeeping. Its own `finally`
        // has already closed the bitmap, so do not close it a second time
        // (double counting would break `closedBitmaps === framesSent`).
        messageAudit.errorsPosted += 1;
        post({ type: 'error', message: `frame ${current.frameId}: ${describeError(error)}`, fatal: false });
      } finally {
        inFlightFrameId = null;
      }

      // Claim inside its own try: if `finishCurrent()` returns the next frame
      // and anything between there and the next loop iteration throws, that
      // frame must be closed here rather than leaked.
      let next: WorkerFrameMessage | null = null;
      try {
        next = queue.finishCurrent();
      } catch (error) {
        messageAudit.errorsPosted += 1;
        post({ type: 'error', message: `frame queue: ${describeError(error)}`, fatal: false });
        next = null;
      }
      current = next;
    }
  })().finally(() => {
    activePumps -= 1;
    currentPump = null;
    inFlightFrameId = null;
  });
}

async function processFrame(message: WorkerFrameMessage): Promise<void> {
  const bitmap = message.bitmap;
  const startedAt = performance.now();
  try {
    const activeEngine = engine;
    const context = ctx;
    const buffer = nchwBuffer;
    if (!activeEngine || !context || !buffer) throw new Error('inference.worker: not initialised');

    const meta = computeLetterbox(bitmap.width, bitmap.height);
    // Explicit smoothing immediately before `drawImage` (red line #2).
    applyLetterboxSmoothing(context, WORKER_CANVAS.smoothingQuality);
    drawLetterbox(context, bitmap, meta, WORKER_CANVAS.smoothingQuality);
    smoothingQuality = context.imageSmoothingQuality;
    const imageData = context.getImageData(0, 0, WORKER_CANVAS.width, WORKER_CANVAS.height);
    rgbaToNchwFloat32(imageData.data, WORKER_CANVAS.width, WORKER_CANVAS.height, buffer);
    const afterPreprocess = performance.now();

    const run = await activeEngine.runOnTensorBuffer(buffer, meta, {
      postprocess: { confThreshold, iouThreshold },
    });
    const afterInfer = performance.now();

    const result: WorkerResultMessage = {
      type: 'result',
      frameId: message.frameId,
      capturedAt: message.capturedAt,
      completedAt: performance.timeOrigin + performance.now(),
      detections: run.detections,
      timings: {
        preprocessMs: afterPreprocess - startedAt,
        inferMs: run.inferMs,
        postprocessMs: run.postprocessMs,
        totalMs: afterInfer - startedAt,
      },
      width: bitmap.width,
      height: bitmap.height,
      smoothingQuality,
      queueDepth: queue.pendingCount,
      ...(message.captureTensorStats
        ? {
            tensor: (() => {
              const stats = summarizeTensor(buffer);
              return { mean: stats.mean, std: stats.std, min: stats.min, max: stats.max, first10: stats.first10 };
            })(),
          }
        : {}),
    };
    messageAudit.resultsPosted += 1;
    post(result);
  } catch (error) {
    messageAudit.errorsPosted += 1;
    post({ type: 'error', message: `frame ${message.frameId}: ${describeError(error)}`, fatal: false });
  } finally {
    // Iron rule: the bitmap is released on success, on throw, and on dispose.
    closeAudit.processed += 1;
    closeBitmap(bitmap);
  }
}

// ---------------------------------------------------------------------------
// Config / dispose / message pump
// ---------------------------------------------------------------------------
function handleConfig(message: Extract<MainToWorkerMessage, { type: 'config' }>): void {
  if (typeof message.confThreshold === 'number') confThreshold = message.confThreshold;
  if (typeof message.iouThreshold === 'number') iouThreshold = message.iouThreshold;
}

async function handleDispose(): Promise<void> {
  if (disposed) {
    post({ type: 'disposed', closedBitmaps, pendingAtDispose: 0, inFlightAtDispose: 0 });
    return;
  }
  disposed = true;
  ready = false;
  const pendingAtDispose = queue.pendingCount;
  const inFlightAtDispose = inFlightFrameId === null ? 0 : 1;

  // 1. Abort an in-flight model download/compile. `init()` receives this
  //    signal, and its post-await barriers observe `disposed` as well.
  initAbortController?.abort();
  const initializingPromise = initPromise;
  // 2. Release the queued frame (if any) through the slot's single close path.
  //    A scheduled-but-not-yet-started flush sees `disposed` and bails out.
  queue.close();
  // 3. Wait for init to unwind *before* releaseEngine(): init may still be
  //    assigning `engine`, and a release that runs first would miss that
  //    half-built session.
  if (initializingPromise) {
    try {
      await initializingPromise;
    } catch {
      // handleInit already reports/releases its own failures.
    }
  }
  // 4. Let the in-flight frame finish and close its own bitmap.
  if (currentPump) {
    try {
      await currentPump;
    } catch {
      // processFrame already reports its own errors
    }
  }
  // 5. Release the ORT session (WASM heap / GPU buffers).
  await releaseEngine();

  const payload: WorkerDisposedMessage = {
    type: 'disposed',
    closedBitmaps,
    pendingAtDispose,
    inFlightAtDispose,
    closeAudit: { ...closeAudit },
    maxConcurrentPumps: maxActivePumps,
    messageAudit: { ...messageAudit },
  };
  post(payload);
}

scope.addEventListener('message', (event) => {
  const message = event.data;
  switch (message.type) {
    case 'init': {
      const run = handleInit(message).finally(() => {
        if (initPromise === run) initPromise = null;
      });
      initPromise = run;
      void run;
      return;
    }
    case 'frame':
      handleFrame(message);
      return;
    case 'config':
      handleConfig(message);
      return;
    case 'dispose':
      void handleDispose();
      return;
  }
});
