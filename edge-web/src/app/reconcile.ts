/**
 * Golden sample reconciliation (OffscreenCanvas Worker vs expected.json) and
 * E2E deterministic stress-frame batch injection.
 */

import { compareDetections } from '../compare';
import type { BackendPreference, Detection } from '../engine';
import type { WorkerStatusMessage } from '../worker/protocol';
import { InferenceWorkerClient } from './engineClient';
import type { StatsCollector } from './metrics';

/** E2E-only frame injection contract for the malformed-frame/resolution storm. */
export interface StressFrameSpec {
  width: number;
  height: number;
  kind: 'black' | 'noise' | 'gradient' | 'sample-image';
}

export interface StressFrameResult {
  index: number;
  width: number;
  height: number;
  detectionCount: number;
  detections: Detection[];
  timings: { inferMs: number; postprocessMs: number; totalMs: number };
  finite: boolean;
}

export interface ReconcileResult {
  backend: string;
  model: string;
  modelFile: string;
  modelSource: 'cache' | 'network';
  modelSha256Verified: boolean;
  initMs: number;
  engineInitMs: number;
  crossOriginIsolated: boolean;
  wasmThreads: number;
  smoothingQuality: string;
  adapterInfo: string | null;
  detections: Detection[];
  timings: { preprocessMs: number; inferMs: number; postprocessMs: number; totalMs: number };
  tensor: { mean: number; std: number; min: number; max: number; first10: number[] } | null;
  tensorDelta: { mean: number; std: number; first10MaxAbsDiff: number } | null;
  comparison: ReturnType<typeof compareDetections>;
  expected: { detections: number; tensorMean: number; tensorStd: number; tensorFirst10: number[] };
  image: { width: number; height: number; sha256: string | null; shaMatches: boolean };
}

interface GoldenExpected {
  image: { width: number; height: number; sha256: string };
  preprocess: { tensor_mean: number; tensor_std: number; tensor_first10: number[] };
  models: Record<
    string,
    {
      file: string;
      sha256: string;
      detections: Array<{
        bbox: [number, number, number, number];
        confidence: number;
        class_id: number;
        class_name: string;
      }>;
    }
  >;
}

export interface RunSampleOnceDeps {
  hasSession: () => boolean;
  isBusy: () => boolean;
  setStage: (stage: WorkerStatusMessage['stage'], percent: number | null, message?: string) => void;
  onFatalError: (message: string) => void;
}

export interface BatchSessionLike {
  client: InferenceWorkerClient;
  stats: StatsCollector;
  captureTimer: number | null;
  frameId: number;
}

export interface RunFrameBatchDeps<S extends BatchSessionLike> {
  getSession: () => S | null;
  resumeCaptureLoop: () => void;
}

export async function sha256Hex(buffer: ArrayBuffer): Promise<string | null> {
  if (typeof crypto === 'undefined' || !crypto.subtle) return null;
  try {
    const digest = await crypto.subtle.digest('SHA-256', buffer);
    return Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, '0')).join('');
  } catch {
    return null;
  }
}

async function loadGolden(): Promise<GoldenExpected> {
  const response = await fetch('/golden/expected.json', { cache: 'no-store' });
  if (!response.ok) throw new Error(`cannot load expected.json: HTTP ${response.status}`);
  return (await response.json()) as GoldenExpected;
}

export async function runSampleOnce(
  deps: RunSampleOnceDeps,
  options: { backend?: BackendPreference } = {},
): Promise<ReconcileResult> {
  if (deps.hasSession()) throw new Error('runSampleOnce: stop the live session first');
  if (deps.isBusy()) throw new Error('runSampleOnce: start/stop is in progress');
  const backend = options.backend ?? 'auto';
  const golden = await loadGolden();
  const client = new InferenceWorkerClient({
    onStatus: (message) => {
      if (message.stage === 'downloading' && message.loaded !== undefined && message.total) {
        deps.setStage('downloading', Math.round((message.loaded / message.total) * 100), message.message);
        return;
      }
      deps.setStage(message.stage, message.stage === 'ready' ? 100 : null, message.message);
    },
    onError: (message) => {
      if (message.fatal) deps.onFatalError(message.message);
    },
  });

  try {
    const ready = await client.initialize(backend);
    const response = await fetch('/golden/sample.jpg', { cache: 'no-store' });
    if (!response.ok) throw new Error(`cannot load sample.jpg: HTTP ${response.status}`);
    const bytes = await response.arrayBuffer();
    const sha = await sha256Hex(bytes);
    // Same decode options as the Phase 3 harness: no ICC transform, no
    // premultiply, no orientation - the pixel pipeline must be identical.
    const bitmap = await createImageBitmap(new Blob([bytes], { type: 'image/jpeg' }), {
      imageOrientation: 'none',
      premultiplyAlpha: 'none',
      colorSpaceConversion: 'none',
    });
    // Capture the size before the bitmap is transferred (a transferred
    // ImageBitmap is neutered and reports width/height 0).
    const imageWidth = bitmap.width;
    const imageHeight = bitmap.height;

    const frameId = 1;
    const waiter = client.waitForResult(frameId, 180_000);
    const posted = client.sendBitmap(bitmap, frameId, performance.timeOrigin + performance.now(), {
      captureTensorStats: true,
    });
    if (!posted) throw new Error('runSampleOnce: failed to post the sample frame');
    const result = await waiter;

    const entry = golden.models[ready.model];
    if (!entry) throw new Error(`expected.json has no entry for ${ready.model}`);
    const reference: Detection[] = entry.detections.map((detection) => ({
      bbox: detection.bbox,
      confidence: detection.confidence,
      classId: detection.class_id,
      className: detection.class_name as Detection['className'],
    }));
    const comparison = compareDetections(reference, result.detections, 0.5);
    const tensor = result.tensor ?? null;
    const tensorDelta = tensor
      ? {
          mean: tensor.mean - golden.preprocess.tensor_mean,
          std: tensor.std - golden.preprocess.tensor_std,
          first10MaxAbsDiff: Math.max(
            ...tensor.first10.map((value, index) => Math.abs(value - golden.preprocess.tensor_first10[index])),
          ),
        }
      : null;

    return {
      backend: ready.backend,
      model: ready.model,
      modelFile: ready.modelFile,
      modelSource: ready.modelSource,
      modelSha256Verified: ready.modelSha256Verified,
      initMs: ready.initMs,
      engineInitMs: ready.engineInitMs,
      crossOriginIsolated: ready.crossOriginIsolated,
      wasmThreads: ready.wasmThreads,
      smoothingQuality: ready.smoothingQuality,
      adapterInfo: ready.adapterInfo,
      detections: result.detections,
      timings: result.timings,
      tensor,
      tensorDelta,
      comparison,
      expected: {
        detections: reference.length,
        tensorMean: golden.preprocess.tensor_mean,
        tensorStd: golden.preprocess.tensor_std,
        tensorFirst10: golden.preprocess.tensor_first10,
      },
      image: {
        width: imageWidth,
        height: imageHeight,
        sha256: sha,
        shaMatches: sha === golden.image.sha256,
      },
    };
  } finally {
    await client.dispose();
  }
}

/**
 * E2E-only: inject a deterministic sequence of frames into the *live* Worker
 * and await each result. Used by the malformed-frame/resolution storm; the
 * normal capture loop is paused so frame ids remain attributable.
 */
export async function runFrameBatch<S extends BatchSessionLike>(
  deps: RunFrameBatchDeps<S>,
  frames: StressFrameSpec[],
): Promise<StressFrameResult[]> {
  const active = deps.getSession();
  if (!active) throw new Error('runFrameBatch: start a session first');
  if (active.captureTimer !== null) {
    window.clearInterval(active.captureTimer);
    active.captureTimer = null;
  }

  const canvas = document.createElement('canvas');
  const context = canvas.getContext('2d', { alpha: false });
  if (!context) throw new Error('runFrameBatch: 2d canvas unavailable');
  const results: StressFrameResult[] = [];
  let sampleBitmap: ImageBitmap | null = null;

  try {
    for (let index = 0; index < frames.length; index += 1) {
      const spec = frames[index];
      canvas.width = spec.width;
      canvas.height = spec.height;
      context.setTransform(1, 0, 0, 1, 0, 0);
      context.fillStyle = '#000000';
      context.fillRect(0, 0, spec.width, spec.height);

      if (spec.kind === 'black') {
        // covered by the fill above
      } else if (spec.kind === 'noise') {
        const image = context.createImageData(spec.width, spec.height);
        let seed = 0x9e3779b9;
        for (let i = 0; i < image.data.length; i += 4) {
          seed = (seed * 1664525 + 1013904223) >>> 0;
          const value = seed & 0xff;
          image.data[i] = value;
          image.data[i + 1] = (value * 3) & 0xff;
          image.data[i + 2] = (value * 7) & 0xff;
          image.data[i + 3] = 255;
        }
        context.putImageData(image, 0, 0);
      } else if (spec.kind === 'gradient') {
        const gradient = context.createLinearGradient(0, 0, spec.width, spec.height);
        gradient.addColorStop(0, '#0b1220');
        gradient.addColorStop(0.5, '#64748b');
        gradient.addColorStop(1, '#f8fafc');
        context.fillStyle = gradient;
        context.fillRect(0, 0, spec.width, spec.height);
      } else if (spec.kind === 'sample-image') {
        if (!sampleBitmap) {
          const response = await fetch('/golden/sample.jpg', { cache: 'no-store' });
          if (!response.ok) throw new Error(`runFrameBatch: sample.jpg HTTP ${response.status}`);
          sampleBitmap = await createImageBitmap(await response.blob(), {
            imageOrientation: 'none',
            premultiplyAlpha: 'none',
            colorSpaceConversion: 'none',
          });
        }
        canvas.width = sampleBitmap.width;
        canvas.height = sampleBitmap.height;
        context.drawImage(sampleBitmap, 0, 0);
      }

      const frameId = active.frameId;
      active.frameId += 1;
      const waiter = active.client.waitForResult(frameId, 120_000);
      const posted = await active.client.sendFrameFromElement(
        canvas,
        frameId,
        performance.timeOrigin + performance.now(),
      );
      if (!posted) throw new Error(`runFrameBatch: frame ${index} was not posted`);
      active.stats.recordSent();
      const result = await waiter;
      const finite =
        result.detections.every(
          (detection) =>
            detection.bbox.every((value) => Number.isFinite(value)) &&
            Number.isFinite(detection.confidence),
        ) &&
        Number.isFinite(result.timings.inferMs) &&
        Number.isFinite(result.timings.postprocessMs) &&
        Number.isFinite(result.timings.totalMs);
      results.push({
        index,
        width: result.width,
        height: result.height,
        detectionCount: result.detections.length,
        detections: result.detections,
        timings: {
          inferMs: result.timings.inferMs,
          postprocessMs: result.timings.postprocessMs,
          totalMs: result.timings.totalMs,
        },
        finite,
      });
    }
    return results;
  } finally {
    if (sampleBitmap) sampleBitmap.close();
    // Resume the live stream only if this exact session is still current.
    if (deps.getSession() === active) deps.resumeCaptureLoop();
  }
}
