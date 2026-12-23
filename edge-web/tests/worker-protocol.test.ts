import { describe, expect, it } from 'vitest';

import {
  createFrameMessage,
  downloadPercent,
  dropReasonLabel,
  isDisposedMessage,
  isDroppedMessage,
  isErrorMessage,
  isReadyMessage,
  isResultMessage,
  isStatusMessage,
  type WorkerToMainMessage,
} from '../src/worker/protocol';

function fakeBitmap(): ImageBitmap {
  let closed = false;
  const bitmap = {
    width: 640,
    height: 480,
    close: () => {
      closed = true;
    },
    get closed() {
      return closed;
    },
  };
  return bitmap as unknown as ImageBitmap;
}

describe('worker protocol: main -> worker frames', () => {
  it('transfers the ImageBitmap instead of cloning it (zero copy)', () => {
    const bitmap = fakeBitmap();
    const { message, transfer } = createFrameMessage(7, 1234.5, bitmap);
    expect(message).toEqual({ type: 'frame', frameId: 7, capturedAt: 1234.5, bitmap });
    // The transfer list must contain exactly the bitmap: that is what makes the
    // hand-off zero-copy (and what makes the main-thread handle unusable after).
    expect(transfer).toHaveLength(1);
    expect(transfer[0]).toBe(bitmap);
  });

  it('carries the optional tensor-statistics request only when asked', () => {
    const plain = createFrameMessage(1, 1, fakeBitmap()).message;
    expect(plain.captureTensorStats).toBeUndefined();
    const withStats = createFrameMessage(1, 1, fakeBitmap(), { captureTensorStats: true }).message;
    expect(withStats.captureTensorStats).toBe(true);
  });

  it('rejects invalid frame identities instead of posting garbage', () => {
    expect(() => createFrameMessage(-1, 0, fakeBitmap())).toThrow(/frameId/);
    expect(() => createFrameMessage(1.5, 0, fakeBitmap())).toThrow(/frameId/);
    expect(() => createFrameMessage(1, Number.NaN, fakeBitmap())).toThrow(/capturedAt/);
    expect(() => createFrameMessage(1, -5, fakeBitmap())).toThrow(/capturedAt/);
  });
});

describe('worker protocol: worker -> main guards', () => {
  const status: WorkerToMainMessage = { type: 'status', stage: 'downloading', loaded: 5, total: 10 };
  const ready: WorkerToMainMessage = {
    type: 'ready',
    backend: 'webgpu',
    model: 'fp16',
    modelFile: 'yolo11n_mask_fp16.onnx',
    modelSource: 'cache',
    modelSha256Verified: true,
    fallbackReason: null,
    initMs: 4200,
    engineInitMs: 4000,
    sessionMs: 900,
    warmupMs: 120,
    warmupRounds: 2,
    crossOriginIsolated: true,
    wasmThreads: 4,
    hardwareConcurrency: 16,
    smoothingQuality: 'low',
    adapterInfo: 'nvidia:ampere',
  };
  const result: WorkerToMainMessage = {
    type: 'result',
    frameId: 3,
    capturedAt: 10,
    completedAt: 60,
    detections: [],
    timings: { preprocessMs: 1, inferMs: 40, postprocessMs: 0.2, totalMs: 41.2 },
    width: 640,
    height: 480,
    smoothingQuality: 'low',
    queueDepth: 0,
  };
  const dropped: WorkerToMainMessage = { type: 'dropped', frameId: 4, reason: 'busy' };
  const disposed: WorkerToMainMessage = {
    type: 'disposed',
    closedBitmaps: 12,
    pendingAtDispose: 1,
    inFlightAtDispose: 1,
    closeAudit: { processed: 10, superseded: 1, notReady: 0, disposed: 1, guard: 0 },
    maxConcurrentPumps: 1,
  };
  const error: WorkerToMainMessage = { type: 'error', message: 'boom', fatal: false };

  it('narrows each message type exactly once', () => {
    const messages: WorkerToMainMessage[] = [status, ready, result, dropped, disposed, error];
    const flags = messages.map((message) => [
      isStatusMessage(message),
      isReadyMessage(message),
      isResultMessage(message),
      isDroppedMessage(message),
      isDisposedMessage(message),
      isErrorMessage(message),
    ]);
    // Identity matrix: each message matches its own guard and nothing else.
    expect(flags).toEqual([
      [true, false, false, false, false, false],
      [false, true, false, false, false, false],
      [false, false, true, false, false, false],
      [false, false, false, true, false, false],
      [false, false, false, false, true, false],
      [false, false, false, false, false, true],
    ]);
  });
});

describe('worker protocol: HUD helpers', () => {
  it('computes integer download percentages and tolerates unknown totals', () => {
    expect(downloadPercent(0, 100)).toBe(0);
    expect(downloadPercent(50, 100)).toBe(50);
    expect(downloadPercent(100, 100)).toBe(100);
    expect(downloadPercent(200, 100)).toBe(100); // clamped
    expect(downloadPercent(5, 0)).toBeNull(); // unknown length
    expect(downloadPercent(undefined, 100)).toBeNull();
    expect(downloadPercent(10, undefined)).toBeNull();
  });

  it('labels every drop reason (no silent drop path)', () => {
    expect(dropReasonLabel('busy')).toMatch(/superseded/);
    expect(dropReasonLabel('not-ready')).toMatch(/before ready/);
    expect(dropReasonLabel('disposed')).toMatch(/after dispose/);
  });
});
