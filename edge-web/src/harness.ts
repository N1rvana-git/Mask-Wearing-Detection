/**
 * Phase 3 golden-vector harness (browser).
 *
 * Runs three end-to-end combinations against `artifacts/golden_v2/expected.json`:
 *   1. WebGPU + yolo11n_mask_fp16.onnx
 *   2. WASM   + yolo11n_mask_fp32_sim.onnx
 *   3. WASM   + yolo11n_mask_int8_qdq.onnx
 *
 * For each: tensor alignment, per-box reconciliation, Cache API cold/hot load,
 * 100-frame stress with a preprocess/infer/postprocess split, and heap readings
 * before / at frame 50 / after frame 100 / after `dispose()`.
 *
 * This module deliberately stays a *harness*: no camera, no Worker, no
 * OffscreenCanvas, no business UI. Results are exposed on
 * `window.__HARNESS_RESULT__` for the Playwright driver, and mirrored into a
 * `<pre>` log so the page is usable by hand.
 */

import { compareDetections, summarizeTensor } from './compare';
import {
  CLASS_NAMES,
  DEFAULT_CACHE_NAME,
  INPUT_SIZE,
  MaskDetectorEngine,
  clearModelCache,
  computeLetterbox,
  drawLetterbox,
  loadModelWithCache,
  postprocessYolo11,
  preprocessImage,
  type Detection,
  type EngineDiagnostics,
  type ExecutionBackend,
  type LetterboxMeta,
  type ModelVariant,
  type WebGpuProbe,
} from './engine';

// ---------------------------------------------------------------------------
// Golden vector types (mirrors artifacts/golden_v2/expected.json)
// ---------------------------------------------------------------------------
interface GoldenDetection {
  bbox: [number, number, number, number];
  confidence: number;
  class_id: number;
  class_name: string;
}

interface GoldenModel {
  file: string;
  sha256: string;
  bytes: number;
  detections: GoldenDetection[];
}

interface GoldenExpected {
  image: { filename: string; width: number; height: number; sha256: string };
  preprocess: {
    mode: string;
    pad_value: number;
    scale: number;
    left: number;
    top: number;
    tensor_mean: number;
    tensor_std: number;
    tensor_first10: number[];
  };
  postprocess: {
    conf_threshold: number;
    iou_threshold: number;
    max_det: number;
    class_agnostic_nms: boolean;
    class_names: string[];
  };
  models: Record<string, GoldenModel>;
}

// ---------------------------------------------------------------------------
// Result types
// ---------------------------------------------------------------------------
interface NumericStats {
  count: number;
  mean: number;
  p50: number;
  p95: number;
  min: number;
  max: number;
}

interface MemorySnapshot {
  label: string;
  atFrame: number | null;
  usedJSHeapSize: number | null;
  totalJSHeapSize: number | null;
  jsHeapSizeLimit: number | null;
  gcForced: boolean;
}

interface CacheRecord {
  cacheAvailable: boolean;
  cleared: boolean;
  cold: { source: string; loadMs: number; bytesLength: number; contentLength: number; sha256Verified: boolean; sha256: string | null; transferSize: number | null };
  hot: { source: string; loadMs: number; bytesLength: number; contentLength: number; sha256Verified: boolean; sha256: string | null; transferSize: number | null };
  progressSamples: number;
  progressFirst: { loaded: number; total: number } | null;
  progressLast: { loaded: number; total: number } | null;
}

interface ThresholdAuditRow {
  confThreshold: number;
  total: number;
  perClass: Record<string, number>;
  nMaskBoxes: Array<{ bbox: [number, number, number, number]; confidence: number }>;
}

interface ThresholdAudit {
  maxConfidenceByClass: Record<string, number>;
  rows: ThresholdAuditRow[];
}

interface ComboResult {
  id: string;
  status: 'ok' | 'unavailable' | 'error';
  error: string | null;
  backendRequested: ExecutionBackend;
  backendActual: ExecutionBackend | null;
  model: ModelVariant;
  file: string;
  sha256Expected: string;
  statusLines: string[];
  diagnostics: EngineDiagnostics | null;
  webgpuProbe: WebGpuProbe | null;
  cache: CacheRecord | null;
  tensor: {
    golden: { mean: number; std: number; first10: number[] };
    measured: { mean: number; std: number; first10: number[]; min: number; max: number };
    deltaMean: number;
    deltaStd: number;
    first10MaxAbsDiff: number;
  } | null;
  accuracy: {
    detections: Detection[];
    timings: { preprocessMs: number; inferMs: number; postprocessMs: number; totalMs: number };
    comparison: ReturnType<typeof compareDetections>;
  } | null;
  thresholdAudit: ThresholdAudit | null;
  stress: {
    frames: number;
    preprocess: NumericStats;
    infer: NumericStats;
    postprocess: NumericStats;
    total: NumericStats;
    wallMs: number;
    fps: number;
    detectionCounts: number[];
    detectionCountStable: boolean;
  } | null;
  memory: {
    supported: boolean;
    snapshots: MemorySnapshot[];
    heapGrowthBytes: number | null;
    heapGrowthAfterDisposeBytes: number | null;
  } | null;
  releaseVerified: boolean | null;
}

interface HarnessResult {
  schemaVersion: 1;
  startedAt: string;
  finishedAt: string | null;
  durationMs: number | null;
  done: boolean;
  error: string | null;
  environment: {
    href: string;
    userAgent: string;
    crossOriginIsolated: boolean;
    hardwareConcurrency: number;
    webgpuApiAvailable: boolean;
    cacheApiAvailable: boolean;
    secureContext: boolean;
    devicePixelRatio: number;
  };
  image: {
    width: number;
    height: number;
    sha256: string | null;
    shaMatches: boolean;
    byteLength: number;
    letterbox: LetterboxMeta;
  };
  golden: {
    scale: number;
    left: number;
    top: number;
    padValue: number;
    tensorMean: number;
    tensorStd: number;
    confThreshold: number;
    iouThreshold: number;
    maxDet: number;
    classNames: string[];
  };
  combos: ComboResult[];
}

declare global {
  interface Window {
    __HARNESS_RESULT__?: HarnessResult;
    __HARNESS_ERROR__?: string;
    runHarness: () => Promise<HarnessResult>;
  }
}

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------
// Overridable from the URL (?frames=N) so a hang can be bisected quickly.
let stressFrames = 100;
const MATCH_IOU = 0.5; // Phase 2 `match_detections` default
const THRESHOLD_SWEEP = [0.4, 0.45, 0.5, 0.55, 0.6] as const;

interface ComboSpec {
  id: string;
  backend: ExecutionBackend;
  model: ModelVariant;
  file: string;
}

const COMBOS: readonly ComboSpec[] = [
  { id: 'combo1-webgpu-fp16', backend: 'webgpu', model: 'fp16', file: 'yolo11n_mask_fp16.onnx' },
  { id: 'combo2-wasm-fp32_sim', backend: 'wasm', model: 'fp32_sim', file: 'yolo11n_mask_fp32_sim.onnx' },
  { id: 'combo3-wasm-int8_qdq', backend: 'wasm', model: 'int8_qdq', file: 'yolo11n_mask_int8_qdq.onnx' },
];

// ---------------------------------------------------------------------------
// DOM / logging
// ---------------------------------------------------------------------------
const statusEl = typeof document !== 'undefined' ? document.getElementById('status') : null;
const logEl = typeof document !== 'undefined' ? document.getElementById('log') : null;

function log(message: string): void {
  // eslint-disable-next-line no-console
  console.log(message);
  if (logEl) {
    logEl.textContent = `${logEl.textContent ?? ''}${message}\n`;
    logEl.scrollTop = logEl.scrollHeight;
  }
}

function setStatus(text: string, kind: 'idle' | 'ok' | 'bad' = 'idle'): void {
  if (!statusEl) return;
  statusEl.textContent = text;
  statusEl.className = kind === 'idle' ? '' : kind;
}

function describeError(error: unknown): string {
  return error instanceof Error ? `${error.name}: ${error.message}` : String(error);
}

// ---------------------------------------------------------------------------
// Small numeric / environment helpers
// ---------------------------------------------------------------------------
function stats(values: readonly number[]): NumericStats {
  if (values.length === 0) {
    return { count: 0, mean: 0, p50: 0, p95: 0, min: 0, max: 0 };
  }
  const sorted = [...values].sort((a, b) => a - b);
  const sum = values.reduce((acc, value) => acc + value, 0);
  const rank = (percentile: number): number => {
    const index = Math.min(sorted.length - 1, Math.max(0, Math.ceil((percentile / 100) * sorted.length) - 1));
    return sorted[index];
  };
  return {
    count: values.length,
    mean: sum / values.length,
    p50: rank(50),
    p95: rank(95),
    min: sorted[0],
    max: sorted[sorted.length - 1],
  };
}

async function sha256Hex(buffer: ArrayBuffer): Promise<string | null> {
  if (typeof crypto === 'undefined' || !crypto.subtle) return null;
  const digest = await crypto.subtle.digest('SHA-256', buffer);
  return Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, '0')).join('');
}

function readMemory(label: string, atFrame: number | null): MemorySnapshot {
  const gcFn = (window as unknown as { gc?: () => void }).gc;
  const gcForced = typeof gcFn === 'function';
  try {
    if (gcForced) gcFn();
  } catch {
    // ignore: measurement must never abort the run
  }
  const memory = performance.memory;
  return {
    label,
    atFrame,
    usedJSHeapSize: memory ? memory.usedJSHeapSize : null,
    totalJSHeapSize: memory ? memory.totalJSHeapSize : null,
    jsHeapSizeLimit: memory ? memory.jsHeapSizeLimit : null,
    gcForced,
  };
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => {
    setTimeout(resolve, ms);
  });
}

function resourceTransferSize(url: string): number | null {
  try {
    const absolute = new URL(url, location.href).href;
    const entries = performance.getEntriesByName(absolute) as PerformanceResourceTiming[];
    const last = entries[entries.length - 1];
    return last && typeof last.transferSize === 'number' ? last.transferSize : null;
  } catch {
    return null;
  }
}

function fmt(value: number | null | undefined, digits = 2): string {
  return value === null || value === undefined || !Number.isFinite(value) ? '-' : value.toFixed(digits);
}

// ---------------------------------------------------------------------------
// Golden data / image loading
// ---------------------------------------------------------------------------
async function loadGolden(): Promise<GoldenExpected> {
  const response = await fetch('/golden/expected.json', { cache: 'no-store' });
  if (!response.ok) throw new Error(`cannot load expected.json: HTTP ${response.status}`);
  return (await response.json()) as GoldenExpected;
}

async function loadSample(): Promise<{ bitmap: ImageBitmap; width: number; height: number; byteLength: number; sha256: string | null }> {
  const response = await fetch('/golden/sample.jpg', { cache: 'no-store' });
  if (!response.ok) throw new Error(`cannot load sample.jpg: HTTP ${response.status}`);
  const buffer = await response.arrayBuffer();
  const digest = await sha256Hex(buffer);
  const blob = new Blob([buffer], { type: 'image/jpeg' });
  // `colorSpaceConversion: 'none'` keeps Chrome from applying an ICC transform:
  // the Python reference decodes raw BGR, so both sides must see identical pixels.
  const bitmap = await createImageBitmap(blob, {
    imageOrientation: 'none',
    premultiplyAlpha: 'none',
    colorSpaceConversion: 'none',
  });
  return { bitmap, width: bitmap.width, height: bitmap.height, byteLength: buffer.byteLength, sha256: digest };
}

// ---------------------------------------------------------------------------
// Threshold audit (uses the captured raw output, no extra inference)
// ---------------------------------------------------------------------------
function auditThresholds(raw: Float32Array, meta: LetterboxMeta): ThresholdAudit {
  const numAnchors = 8400;
  const numClasses = 3;
  const maxConfidenceByClass: Record<string, number> = {};
  for (let c = 0; c < numClasses; c += 1) {
    let max = -Infinity;
    const offset = (4 + c) * numAnchors;
    for (let i = 0; i < numAnchors; i += 1) {
      const score = raw[offset + i];
      if (score > max) max = score;
    }
    maxConfidenceByClass[CLASS_NAMES[c]] = Number.isFinite(max) ? max : 0;
  }

  const rows: ThresholdAuditRow[] = THRESHOLD_SWEEP.map((confThreshold) => {
    const detections = postprocessYolo11(raw, meta, { confThreshold });
    const perClass: Record<string, number> = {};
    for (const name of CLASS_NAMES) perClass[name] = 0;
    for (const detection of detections) perClass[detection.className] += 1;
    return {
      confThreshold,
      total: detections.length,
      perClass,
      nMaskBoxes: detections
        .filter((detection) => detection.className === 'N_mask')
        .map((detection) => ({ bbox: detection.bbox, confidence: detection.confidence })),
    };
  });

  return { maxConfidenceByClass, rows };
}

// ---------------------------------------------------------------------------
// Cache measurement
// ---------------------------------------------------------------------------
async function measureCache(modelUrl: string, sha256: string): Promise<CacheRecord> {
  const cacheAvailable = typeof caches !== 'undefined';
  const cleared = await clearModelCache(DEFAULT_CACHE_NAME);
  const progress: Array<{ loaded: number; total: number }> = [];
  const cold = await loadModelWithCache(modelUrl, sha256, {
    onProgress: (loaded, total) => {
      progress.push({ loaded, total });
    },
  });
  const coldTransfer = resourceTransferSize(modelUrl);
  const hot = await loadModelWithCache(modelUrl, sha256);
  const hotTransfer = resourceTransferSize(modelUrl);
  return {
    cacheAvailable,
    cleared,
    cold: {
      source: cold.source,
      loadMs: cold.loadMs,
      bytesLength: cold.bytesLength,
      contentLength: cold.contentLength,
      sha256Verified: cold.sha256Verified,
      sha256: cold.sha256,
      transferSize: coldTransfer,
    },
    hot: {
      source: hot.source,
      loadMs: hot.loadMs,
      bytesLength: hot.bytesLength,
      contentLength: hot.contentLength,
      sha256Verified: hot.sha256Verified,
      sha256: hot.sha256,
      transferSize: hotTransfer,
    },
    progressSamples: progress.length,
    progressFirst: progress.length > 0 ? progress[0] : null,
    progressLast: progress.length > 0 ? progress[progress.length - 1] : null,
  };
}

// ---------------------------------------------------------------------------
// 100-frame stress
// ---------------------------------------------------------------------------
async function runStress(
  engine: MaskDetectorEngine,
  ctx: CanvasRenderingContext2D,
  image: { bitmap: ImageBitmap; width: number; height: number },
  nchwBuffer: Float32Array,
): Promise<{
  stats: NonNullable<ComboResult['stress']>;
  memory: NonNullable<ComboResult['memory']>;
  releaseVerified: boolean;
  memoryAfterDispose: MemorySnapshot;
}> {
  const preprocessMs: number[] = [];
  const inferMs: number[] = [];
  const postprocessMs: number[] = [];
  const totalMs: number[] = [];
  const detectionCounts: number[] = [];

  const snapshots: MemorySnapshot[] = [readMemory('before', null)];
  let memoryAt50: MemorySnapshot | null = null;

  const wallStart = performance.now();
  try {
    for (let frame = 0; frame < stressFrames; frame += 1) {
      const t0 = performance.now();
      const meta = preprocessImage(ctx, image.bitmap, image.width, image.height, nchwBuffer);
      const t1 = performance.now();
      const run = await engine.runOnTensorBuffer(nchwBuffer, meta);
      const t2 = performance.now();

      preprocessMs.push(t1 - t0);
      inferMs.push(run.inferMs);
      postprocessMs.push(run.postprocessMs);
      totalMs.push(t2 - t0);
      detectionCounts.push(run.detections.length);

      if (frame === 49) memoryAt50 = readMemory('frame50', 50);
      if (frame === 99) snapshots.push(readMemory('frame100', 100));
      if (frame % 20 === 19) setStatus(`stress ${frame + 1}/${stressFrames}`);
    }
  } finally {
    // Release the session even if a frame threw: a dangling WebGPU/WASM session
    // would otherwise survive until the tab is closed.
    await engine.dispose();
  }
  const wallMs = performance.now() - wallStart;

  if (memoryAt50) snapshots.splice(1, 0, memoryAt50);

  const releaseVerified = !engine.isReady && engine.backend === null;
  await sleep(300);
  const memoryAfterDispose = readMemory('afterDispose', null);

  const before = snapshots[0].usedJSHeapSize;
  const at100 = snapshots[snapshots.length - 1].usedJSHeapSize;
  const afterDispose = memoryAfterDispose.usedJSHeapSize;

  const uniqueCounts = Array.from(new Set(detectionCounts));
  const statsOut: NonNullable<ComboResult['stress']> = {
    frames: stressFrames,
    preprocess: stats(preprocessMs),
    infer: stats(inferMs),
    postprocess: stats(postprocessMs),
    total: stats(totalMs),
    wallMs,
    fps: stats(totalMs).mean > 0 ? 1000 / stats(totalMs).mean : 0,
    detectionCounts: uniqueCounts,
    detectionCountStable: uniqueCounts.length === 1,
  };

  return {
    stats: statsOut,
    memory: {
      supported: snapshots.some((snapshot) => snapshot.usedJSHeapSize !== null),
      snapshots: [...snapshots, memoryAfterDispose],
      heapGrowthBytes: before !== null && at100 !== null ? at100 - before : null,
      heapGrowthAfterDisposeBytes: before !== null && afterDispose !== null ? afterDispose - before : null,
    },
    releaseVerified,
    memoryAfterDispose,
  };
}

// ---------------------------------------------------------------------------
// One combination
// ---------------------------------------------------------------------------
async function runCombo(
  spec: ComboSpec,
  golden: GoldenExpected,
  ctx: CanvasRenderingContext2D,
  image: { bitmap: ImageBitmap; width: number; height: number },
  nchwBuffer: Float32Array,
): Promise<ComboResult> {
  const entry = golden.models[spec.model];
  if (!entry) throw new Error(`golden/models/${spec.model} missing in expected.json`);
  const modelUrl = `/models/${spec.file}`;

  const base: ComboResult = {
    id: spec.id,
    status: 'error',
    error: null,
    backendRequested: spec.backend,
    backendActual: null,
    model: spec.model,
    file: spec.file,
    sha256Expected: entry.sha256,
    statusLines: [],
    diagnostics: null,
    webgpuProbe: null,
    cache: null,
    tensor: null,
    accuracy: null,
    thresholdAudit: null,
    stress: null,
    memory: null,
    releaseVerified: null,
  };

  log(`\n=== ${spec.id} : ${spec.backend} + ${spec.file} ===`);

  // 1. Cache API cold vs hot ------------------------------------------------
  log('[cache] evicting cache, measuring cold network load ...');
  base.cache = await measureCache(modelUrl, entry.sha256);
  log(
    `[cache] available=${base.cache.cacheAvailable} cold=${base.cache.cold.source}/` +
      `${fmt(base.cache.cold.loadMs, 1)}ms transfer=${base.cache.cold.transferSize} B ` +
      `hot=${base.cache.hot.source}/${fmt(base.cache.hot.loadMs, 2)}ms ` +
      `progressSamples=${base.cache.progressSamples} sha(cold)=${base.cache.cold.sha256Verified}`,
  );

  // 2. Engine init ----------------------------------------------------------
  log(`[init] probing backend and creating session (${spec.backend}) ...`);
  const engine = new MaskDetectorEngine();
  try {
    base.backendActual = await engine.init(modelUrl, entry.sha256, spec.backend, undefined, {
      onStatus: (message) => {
        base.statusLines.push(message);
        log(`[init] ${message}`);
      },
    });
    base.diagnostics = engine.diagnostics;
    base.webgpuProbe = engine.diagnostics?.webgpu ?? engine.lastWebGpuProbe;
  } catch (error) {
    base.status = spec.backend === 'webgpu' ? 'unavailable' : 'error';
    base.error = describeError(error);
    base.webgpuProbe = engine.lastWebGpuProbe;
    log(`[init] FAILED: ${base.error}`);
    if (spec.backend === 'webgpu') {
      log('[init] 记录为 WebGPU 不可用，不伪造任何数据');
    }
    try {
      await engine.dispose();
    } catch {
      // already released
    }
    return base;
  }

  if (base.diagnostics) {
    log(
      `[init] backend=${base.diagnostics.backend} session=${fmt(base.diagnostics.sessionMs, 1)}ms ` +
        `warmup=${fmt(base.diagnostics.warmupMs, 1)}ms/${base.diagnostics.warmupRounds} rounds ` +
        `wasmThreads=${base.diagnostics.wasm.numThreads} simd=${String(base.diagnostics.wasm.simd)} ` +
        `coi=${base.diagnostics.wasm.crossOriginIsolated} modelSource=${base.diagnostics.model.source}`,
    );
  }

  // 3. Golden accuracy (single shot, contract entry point) ------------------
  const meta = computeLetterbox(image.width, image.height);
  drawLetterbox(ctx, image.bitmap, meta);
  const imageData = ctx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE);
  const accuracy = await engine.detectFromRgba(imageData.data, image.width, image.height, meta, {
    captureRaw: true,
  });
  const tensorStats = summarizeTensor(engine.inputTensorBuffer);
  const first10Diff = Math.max(
    ...tensorStats.first10.map((value, index) => Math.abs(value - golden.preprocess.tensor_first10[index])),
  );
  base.tensor = {
    golden: {
      mean: golden.preprocess.tensor_mean,
      std: golden.preprocess.tensor_std,
      first10: golden.preprocess.tensor_first10,
    },
    measured: {
      mean: tensorStats.mean,
      std: tensorStats.std,
      first10: tensorStats.first10,
      min: tensorStats.min,
      max: tensorStats.max,
    },
    deltaMean: tensorStats.mean - golden.preprocess.tensor_mean,
    deltaStd: tensorStats.std - golden.preprocess.tensor_std,
    first10MaxAbsDiff: first10Diff,
  };

  const reference: Detection[] = entry.detections.map((detection) => ({
    bbox: detection.bbox,
    confidence: detection.confidence,
    classId: detection.class_id,
    className: detection.class_name as Detection['className'],
  }));
  base.accuracy = {
    detections: accuracy.detections,
    timings: accuracy.timings,
    comparison: compareDetections(reference, accuracy.detections, MATCH_IOU),
  };
  base.thresholdAudit = accuracy.rawOutput ? auditThresholds(accuracy.rawOutput, meta) : null;

  const summary = base.accuracy.comparison.summary;
  log(
    `[golden] detections=${accuracy.detections.length}/${reference.length} matched=${summary.matched} ` +
      `maxCoordDev=${fmt(summary.maxCoordDevPx, 3)}px maxConfDev=${fmt(summary.maxConfDev, 4)} ` +
      `meanIoU=${fmt(summary.meanIou, 4)} classMismatch=${summary.classMismatch}`,
  );
  log(
    `[tensor] mean=${fmt(tensorStats.mean, 8)} (Δ${fmt(base.tensor.deltaMean, 8)}) ` +
      `std=${fmt(tensorStats.std, 8)} (Δ${fmt(base.tensor.deltaStd, 8)}) first10Δmax=${fmt(first10Diff, 8)}`,
  );
  if (base.thresholdAudit) {
    const maxN = base.thresholdAudit.maxConfidenceByClass['N_mask'];
    log(`[threshold] max score by class: ${JSON.stringify(base.thresholdAudit.maxConfidenceByClass)} (N_mask max=${fmt(maxN, 6)})`);
  }

  // 4. 100-frame stress ----------------------------------------------------
  log(`[stress] ${stressFrames} frames ...`);
  const stress = await runStress(engine, ctx, image, nchwBuffer);
  log(`[stress] done in ${fmt(stress.stats.wallMs, 1)} ms`);
  base.stress = stress.stats;
  base.memory = stress.memory;
  base.releaseVerified = stress.releaseVerified;
  base.status = 'ok';

  log(
    `[stress] pre=${fmt(stress.stats.preprocess.mean)}ms p95=${fmt(stress.stats.preprocess.p95)}ms | ` +
      `infer=${fmt(stress.stats.infer.mean)}ms p95=${fmt(stress.stats.infer.p95)}ms | ` +
      `post=${fmt(stress.stats.postprocess.mean)}ms p95=${fmt(stress.stats.postprocess.p95)}ms | ` +
      `total=${fmt(stress.stats.total.mean)}ms fps=${fmt(stress.stats.fps, 1)}`,
  );
  log(
    `[memory] ${stress.memory.snapshots
      .map((snapshot) => `${snapshot.label}=${snapshot.usedJSHeapSize === null ? '-' : `${(snapshot.usedJSHeapSize / 1048576).toFixed(2)}MiB`}`)
      .join(' ')} releaseVerified=${String(stress.releaseVerified)}`,
  );

  return base;
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------
export async function runHarness(): Promise<HarnessResult> {
  const startedAt = new Date();
  const started = performance.now();
  setStatus('loading golden vector ...');
  log('Phase 3 harness start');
  log(`crossOriginIsolated=${String(self.crossOriginIsolated)} hardwareConcurrency=${navigator.hardwareConcurrency}`);
  log(`navigator.gpu=${String('gpu' in navigator)} caches=${String(typeof caches !== 'undefined')}`);

  // Debug switches (URL only, never used for the recorded benchmark):
  //   ?only=combo1-webgpu-fp16   run a subset
  //   ?frames=3                  shorten the stress loop
  const params = new URLSearchParams(location.search);
  const framesParam = Number.parseInt(params.get('frames') ?? '', 10);
  if (Number.isFinite(framesParam) && framesParam > 0) stressFrames = framesParam;
  const onlyParam = params.get('only');
  const specs = onlyParam
    ? COMBOS.filter((combo) => onlyParam.split(',').map((id) => id.trim()).includes(combo.id))
    : COMBOS;
  log(`combos=${specs.map((combo) => combo.id).join(',')} stressFrames=${stressFrames}`);

  const golden = await loadGolden();
  const sample = await loadSample();
  const letterbox = computeLetterbox(sample.width, sample.height);

  const result: HarnessResult = {
    schemaVersion: 1,
    startedAt: startedAt.toISOString(),
    finishedAt: null,
    durationMs: null,
    done: false,
    error: null,
    environment: {
      href: location.href,
      userAgent: navigator.userAgent,
      crossOriginIsolated: self.crossOriginIsolated === true,
      hardwareConcurrency: navigator.hardwareConcurrency || 1,
      webgpuApiAvailable: 'gpu' in navigator,
      cacheApiAvailable: typeof caches !== 'undefined',
      secureContext: self.isSecureContext === true,
      devicePixelRatio: window.devicePixelRatio || 1,
    },
    image: {
      width: sample.width,
      height: sample.height,
      sha256: sample.sha256,
      shaMatches: sample.sha256 === golden.image.sha256,
      byteLength: sample.byteLength,
      letterbox,
    },
    golden: {
      scale: golden.preprocess.scale,
      left: golden.preprocess.left,
      top: golden.preprocess.top,
      padValue: golden.preprocess.pad_value,
      tensorMean: golden.preprocess.tensor_mean,
      tensorStd: golden.preprocess.tensor_std,
      confThreshold: golden.postprocess.conf_threshold,
      iouThreshold: golden.postprocess.iou_threshold,
      maxDet: golden.postprocess.max_det,
      classNames: golden.postprocess.class_names,
    },
    combos: [],
  };
  window.__HARNESS_RESULT__ = result;

  log(
    `image ${sample.width}x${sample.height} sha=${sample.sha256?.slice(0, 16)}… matches=${String(result.image.shaMatches)} ` +
      `letterbox scale=${letterbox.scale} left=${letterbox.left} top=${letterbox.top} pad=${letterbox.padValue}`,
  );

  const canvas = document.createElement('canvas');
  canvas.width = INPUT_SIZE;
  canvas.height = INPUT_SIZE;
  const ctx = canvas.getContext('2d', { alpha: false, willReadFrequently: true });
  if (!ctx) throw new Error('harness: 2D canvas context unavailable');

  // Caller-owned NCHW buffer, reused by all 100-frame loops (zero per-frame allocation).
  const nchwBuffer = new Float32Array(3 * INPUT_SIZE * INPUT_SIZE);

  for (const spec of specs) {
    setStatus(`running ${spec.id} ...`);
    try {
      const combo = await runCombo(spec, golden, ctx, sample, nchwBuffer);
      result.combos.push(combo);
    } catch (error) {
      const message = describeError(error);
      log(`[combo] ${spec.id} crashed: ${message}`);
      result.combos.push({
        id: spec.id,
        status: 'error',
        error: message,
        backendRequested: spec.backend,
        backendActual: null,
        model: spec.model,
        file: spec.file,
        sha256Expected: golden.models[spec.model]?.sha256 ?? '',
        statusLines: [],
        diagnostics: null,
        webgpuProbe: null,
        cache: null,
        tensor: null,
        accuracy: null,
        thresholdAudit: null,
        stress: null,
        memory: null,
        releaseVerified: null,
      });
    }
    window.__HARNESS_RESULT__ = result;
  }

  result.finishedAt = new Date().toISOString();
  result.durationMs = performance.now() - started;
  result.done = true;
  window.__HARNESS_RESULT__ = result;

  const failed = result.combos.filter((combo) => combo.status !== 'ok').length;
  setStatus(`done: ${result.combos.length - failed}/${result.combos.length} ok in ${fmt(result.durationMs / 1000, 1)}s`, failed === 0 ? 'ok' : 'bad');
  log(`\nharness done: ${result.combos.length - failed}/${result.combos.length} combinations ok`);
  return result;
}

// ---------------------------------------------------------------------------
// DOM wiring (autorun with ?autorun=1, otherwise wait for the button)
// ---------------------------------------------------------------------------
async function main(): Promise<void> {
  window.runHarness = runHarness;
  const button = typeof document !== 'undefined' ? document.getElementById('run') : null;
  if (button) {
    button.addEventListener('click', () => {
      void runHarness().catch((error: unknown) => {
        window.__HARNESS_ERROR__ = describeError(error);
        log(`HARNESS ERROR: ${window.__HARNESS_ERROR__}`);
        setStatus('error', 'bad');
      });
    });
  }
  if (new URLSearchParams(location.search).get('autorun') === '1') {
    try {
      await runHarness();
    } catch (error) {
      window.__HARNESS_ERROR__ = describeError(error);
      log(`HARNESS ERROR: ${window.__HARNESS_ERROR__}`);
      setStatus('error', 'bad');
    }
  }
}

if (typeof document !== 'undefined') {
  void main();
}
