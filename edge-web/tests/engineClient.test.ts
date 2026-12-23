import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { InferenceWorkerClient } from '../src/app/engineClient';
import type { WorkerReadyMessage, WorkerToMainMessage } from '../src/worker/protocol';

type Listener = (event: Event | MessageEvent<WorkerToMainMessage>) => void;

class FakeWorker {
  static instances: FakeWorker[] = [];

  readonly posted: unknown[] = [];
  terminated = false;
  private readonly listeners = new Map<string, Set<Listener>>();

  constructor() {
    FakeWorker.instances.push(this);
  }

  addEventListener(type: string, listener: Listener): void {
    const set = this.listeners.get(type) ?? new Set<Listener>();
    set.add(listener);
    this.listeners.set(type, set);
  }

  removeEventListener(type: string, listener: Listener): void {
    this.listeners.get(type)?.delete(listener);
  }

  postMessage(message: unknown): void {
    this.posted.push(message);
  }

  terminate(): void {
    this.terminated = true;
  }

  emit(type: 'message', message: WorkerToMainMessage): void {
    for (const listener of this.listeners.get(type) ?? []) {
      listener({ data: message } as MessageEvent<WorkerToMainMessage>);
    }
  }

  emitError(message: string): void {
    for (const listener of this.listeners.get('error') ?? []) {
      listener({ message } as ErrorEvent);
    }
  }
}

function readyMessage(): WorkerReadyMessage {
  return {
    type: 'ready',
    backend: 'wasm',
    model: 'fp32_sim',
    modelFile: 'yolo11n_mask_fp32_sim.onnx',
    modelSource: 'network',
    modelSha256Verified: true,
    fallbackReason: null,
    initMs: 10,
    engineInitMs: 9,
    sessionMs: 5,
    warmupMs: 2,
    warmupRounds: 1,
    crossOriginIsolated: true,
    wasmThreads: 4,
    hardwareConcurrency: 8,
    smoothingQuality: 'low',
    adapterInfo: null,
  };
}

beforeEach(() => {
  vi.useFakeTimers();
  FakeWorker.instances = [];
  vi.stubGlobal('window', globalThis);
  vi.stubGlobal('Worker', FakeWorker);
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe('InferenceWorkerClient initialize re-entry', () => {
  it('posts init once and returns the exact same promise on a concurrent call', async () => {
    const client = new InferenceWorkerClient();
    const first = client.initialize('wasm');
    const second = client.initialize('wasm');
    expect(second).toBe(first);

    const worker = FakeWorker.instances[0];
    expect(worker.posted.filter((message) => (message as { type: string }).type === 'init')).toHaveLength(1);

    worker.emit('message', readyMessage());
    await expect(first).resolves.toMatchObject({ type: 'ready', backend: 'wasm' });
    expect(client.isInitialized).toBe(true);
  });
});

describe('InferenceWorkerClient dispose', () => {
  it('is a shared 3 s-bounded teardown that terminates exactly once', async () => {
    const client = new InferenceWorkerClient();
    const init = client.initialize('wasm');
    const worker = FakeWorker.instances[0];
    worker.emit('message', readyMessage());
    await init;

    const first = client.dispose();
    const second = client.dispose();
    expect(second).toBe(first);
    expect(worker.posted.some((message) => (message as { type: string }).type === 'dispose')).toBe(true);

    await vi.advanceTimersByTimeAsync(3_000);
    await expect(first).resolves.toBeNull();
    expect(worker.terminated).toBe(true);
    expect(client.readyInfo).toBeNull();
  });

  it('terminates a crashed worker immediately instead of waiting for the timeout', async () => {
    const client = new InferenceWorkerClient();
    const init = client.initialize('wasm');
    const worker = FakeWorker.instances[0];
    worker.emitError('renderer crashed');
    await expect(init).rejects.toThrow(/worker error/);

    const startedAt = Date.now();
    await expect(client.dispose()).resolves.toBeNull();
    expect(worker.terminated).toBe(true);
    // No 3 s wait was necessary; fake timers would still read the same clock.
    expect(Date.now() - startedAt).toBe(0);
  });
});

describe('InferenceWorkerClient dropped/error result waiters', () => {
  it('rejects a frame waiter immediately on a dropped message', async () => {
    const client = new InferenceWorkerClient();
    const init = client.initialize('wasm');
    const worker = FakeWorker.instances[0];
    worker.emit('message', readyMessage());
    await init;

    const waiter = client.waitForResult(41, 180_000);
    worker.emit('message', { type: 'dropped', frameId: 41, reason: 'busy' });

    await expect(waiter).rejects.toThrow(/frame 41 dropped \(busy\)/);
  });

  it('rejects the matching waiter on a non-fatal frame error instead of hanging 180 s', async () => {
    const client = new InferenceWorkerClient();
    const init = client.initialize('wasm');
    const worker = FakeWorker.instances[0];
    worker.emit('message', readyMessage());
    await init;

    const waiter = client.waitForResult(7, 180_000);
    worker.emit('message', { type: 'error', message: 'frame 7: inference exploded', fatal: false });

    await expect(waiter).rejects.toThrow(/inference exploded/);
  });
});
