/**
 * Phase 4 Worker message contract (main thread <-> inference Worker).
 *
 * Design rules:
 *   - every message is a plain, structured-cloneable object tagged by `type`;
 *   - the only transferable is the frame `ImageBitmap` (zero-copy hand-off);
 *   - the Worker never sends an `ImageBitmap` back, so ownership is one-way and
 *     auditable: whoever allocates the bitmap closes it (see §4 of the report).
 *
 * This module is intentionally dependency-free at runtime (`import type` only),
 * which lets the unit tests pin the contract in a plain Node environment.
 */

import type {
  BackendPreference,
  Detection,
  ExecutionBackend,
  InferenceTimings,
  ProductionModelVariant,
} from '../engine';

/** Why the Worker refused / discarded a frame. */
export type DropReason = 'busy' | 'not-ready' | 'disposed';

/**
 * Coarse cold-start phases plus terminal states, mirrored by the HUD.
 * `downloading` carries byte progress; `compiling` / `warming-up` are opaque.
 */
export type WorkerStage =
  | 'loading-runtime'
  | 'downloading'
  | 'compiling'
  | 'warming-up'
  | 'ready'
  | 'error';

export interface WorkerInitMessage {
  type: 'init';
  /** `auto` = WebGPU route first, then the WASM route. */
  preferredBackend: BackendPreference;
  /** Optional prefix override; defaults to the frozen `/models/` mount. */
  modelBaseUrl?: string;
  confThreshold?: number;
  iouThreshold?: number;
  cacheName?: string;
}

export interface WorkerFrameMessage {
  type: 'frame';
  frameId: number;
  /** `performance.timeOrigin + performance.now()` of the capture, for latency. */
  capturedAt: number;
  /** Full-resolution frame, already transferred into the Worker. */
  bitmap: ImageBitmap;
  /** Golden reconcile only: return tensor statistics alongside the detections. */
  captureTensorStats?: boolean;
}

export interface WorkerConfigMessage {
  type: 'config';
  confThreshold?: number;
  iouThreshold?: number;
}

export interface WorkerDisposeMessage {
  type: 'dispose';
}

export type MainToWorkerMessage =
  | WorkerInitMessage
  | WorkerFrameMessage
  | WorkerConfigMessage
  | WorkerDisposeMessage;

/** Message types that must be transferred (not copied) by the sender. */
export interface TensorSummary {
  mean: number;
  std: number;
  min: number;
  max: number;
  first10: number[];
}

export interface WorkerStatusMessage {
  type: 'status';
  stage: WorkerStage;
  /** Present for `stage === 'downloading'`. */
  loaded?: number;
  total?: number;
  message?: string;
}

export interface WorkerReadyMessage {
  type: 'ready';
  /** Backend actually in use (never a guess). */
  backend: ExecutionBackend;
  /** Frozen variant that backend maps to. */
  model: ProductionModelVariant;
  modelFile: string;
  /** Where the frozen bytes came from this init (`cache` proof or fresh `network`). */
  modelSource: 'cache' | 'network';
  modelSha256Verified: boolean;
  /** Why auto mode did not use WebGPU (null when it did). */
  fallbackReason: string | null;
  /** Worker-measured total init time (route probe + load + compile + warm-up). */
  initMs: number;
  /** `MaskDetectorEngine` internal init measurement, for the report. */
  engineInitMs: number;
  sessionMs: number;
  warmupMs: number;
  warmupRounds: number;
  /** `self.crossOriginIsolated` **inside the Worker**. */
  crossOriginIsolated: boolean;
  /** `ort.env.wasm.numThreads` inside the Worker (1 when not isolated). */
  wasmThreads: number;
  hardwareConcurrency: number;
  /** `imageSmoothingQuality` read back from the Worker's OffscreenCanvas. */
  smoothingQuality: ImageSmoothingQuality;
  adapterInfo: string | null;
}

export interface WorkerResultMessage {
  type: 'result';
  frameId: number;
  capturedAt: number;
  /** `performance.timeOrigin + performance.now()` when the result was posted. */
  completedAt: number;
  detections: Detection[];
  timings: InferenceTimings;
  /** Source (bitmap) size, so the overlay can map boxes without guessing. */
  width: number;
  height: number;
  smoothingQuality: ImageSmoothingQuality;
  /** Frames still queued when this result was produced (0 in steady state). */
  queueDepth: number;
  tensor?: TensorSummary;
}

export interface WorkerDroppedMessage {
  type: 'dropped';
  frameId: number;
  reason: DropReason;
}

export interface WorkerDisposedMessage {
  type: 'disposed';
  /** Every `ImageBitmap.close()` the Worker performed over its lifetime. */
  closedBitmaps: number;
  /** Frames still in the single slot when `dispose` arrived. */
  pendingAtDispose: number;
  /** Frames that were being inferred when `dispose` arrived (0 or 1). */
  inFlightAtDispose: number;
  /** Per-path close audit: the sum equals `closedBitmaps`. */
  closeAudit?: {
    processed: number;
    superseded: number;
    notReady: number;
    disposed: number;
    guard: number;
  };
  /** Highest number of concurrently running pump loops (must stay 1). */
  maxConcurrentPumps?: number;
  /** Message-level accounting, so frames and results can be reconciled. */
  messageAudit?: {
    framesReceived: number;
    resultsPosted: number;
    errorsPosted: number;
    droppedPosted: number;
  };
}

export interface WorkerErrorMessage {
  type: 'error';
  message: string;
  /** Fatal = the Worker cannot continue (init failed, engine unusable). */
  fatal: boolean;
}

export type WorkerToMainMessage =
  | WorkerStatusMessage
  | WorkerReadyMessage
  | WorkerResultMessage
  | WorkerDroppedMessage
  | WorkerDisposedMessage
  | WorkerErrorMessage;

// ---------------------------------------------------------------------------
// Pure helpers (unit-tested)
// ---------------------------------------------------------------------------

/** Build a `frame` message plus the transfer list to pass to `postMessage`. */
export function createFrameMessage(
  frameId: number,
  capturedAt: number,
  bitmap: ImageBitmap,
  options: { captureTensorStats?: boolean } = {},
): { message: WorkerFrameMessage; transfer: Transferable[] } {
  if (!Number.isInteger(frameId) || frameId < 0) {
    throw new Error(`createFrameMessage: frameId must be a non-negative integer, got ${frameId}`);
  }
  if (!Number.isFinite(capturedAt) || capturedAt < 0) {
    throw new Error(`createFrameMessage: capturedAt must be a finite timestamp, got ${capturedAt}`);
  }
  const message: WorkerFrameMessage = {
    type: 'frame',
    frameId,
    capturedAt,
    bitmap,
    ...(options.captureTensorStats ? { captureTensorStats: true } : {}),
  };
  // The bitmap is *transferred*, never cloned: no 640x480x4 copy, and the main
  // thread is left holding a neutered reference that cannot be reused by mistake.
  return { message, transfer: [bitmap] };
}

export function isReadyMessage(message: WorkerToMainMessage): message is WorkerReadyMessage {
  return message.type === 'ready';
}

export function isResultMessage(message: WorkerToMainMessage): message is WorkerResultMessage {
  return message.type === 'result';
}

export function isDroppedMessage(message: WorkerToMainMessage): message is WorkerDroppedMessage {
  return message.type === 'dropped';
}

export function isDisposedMessage(message: WorkerToMainMessage): message is WorkerDisposedMessage {
  return message.type === 'disposed';
}

export function isStatusMessage(message: WorkerToMainMessage): message is WorkerStatusMessage {
  return message.type === 'status';
}

export function isErrorMessage(message: WorkerToMainMessage): message is WorkerErrorMessage {
  return message.type === 'error';
}

/** HUD-friendly label for a drop reason. */
export function dropReasonLabel(reason: DropReason): string {
  switch (reason) {
    case 'busy':
      return 'superseded (latest-frame-only)';
    case 'not-ready':
      return 'dropped before ready';
    case 'disposed':
      return 'dropped after dispose';
  }
}

/** 0-100 integer download progress; `total <= 0` means "length unknown". */
export function downloadPercent(loaded: number | undefined, total: number | undefined): number | null {
  if (loaded === undefined || total === undefined || !Number.isFinite(loaded) || !Number.isFinite(total)) {
    return null;
  }
  if (total <= 0) return null;
  return Math.max(0, Math.min(100, Math.round((loaded / total) * 100)));
}
