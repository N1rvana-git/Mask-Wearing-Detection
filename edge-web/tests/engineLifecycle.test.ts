import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import {
  MaskDetectorEngine,
  __setOrtRuntimeLoaderForTests,
  loadOrtRuntime,
} from '../src/engine/MaskDetectorEngine';
import type { ModelLoadResult } from '../src/engine/modelCache';

vi.mock('../src/engine/modelCache', () => ({
  loadModelWithCache: vi.fn(),
}));

import { loadModelWithCache } from '../src/engine/modelCache';

interface FakeSession {
  inputNames: string[];
  outputNames: string[];
  inputMetadata: Array<{ isTensor: boolean; shape: number[] }>;
  outputMetadata: Array<{ isTensor: boolean; shape: number[] }>;
  run: ReturnType<typeof vi.fn>;
  release: ReturnType<typeof vi.fn>;
}

function makeSession(options: { warmupThrows?: boolean } = {}): FakeSession {
  return {
    inputNames: ['images'],
    outputNames: ['output0'],
    inputMetadata: [{ isTensor: true, shape: [1, 3, 640, 640] }],
    outputMetadata: [{ isTensor: true, shape: [1, 7, 8400] }],
    run: vi.fn(async () => {
      if (options.warmupThrows) throw new Error('warmup exploded');
      return {};
    }),
    release: vi.fn(async () => undefined),
  };
}

function makeRuntime(session: FakeSession): unknown {
  class FakeTensor {
    constructor(
      readonly type: string,
      readonly data: unknown,
      readonly dims: number[],
    ) {}
    dispose(): void {
      // no-op: the lifecycle test only cares that session.release is called
    }
  }
  return {
    env: {
      wasm: { simd: true, numThreads: 1, proxy: false, wasmPaths: '/ort/' },
      logLevel: 'error',
    },
    Tensor: FakeTensor,
    InferenceSession: {
      create: vi.fn(async () => session),
    },
  };
}

function modelResult(): ModelLoadResult {
  return {
    bytes: new ArrayBuffer(16),
    source: 'network',
    loadMs: 1,
    bytesLength: 16,
    contentLength: 16,
    cacheKey: 'https://mask-edge.test/__cache__/model.onnx?sha256=abc',
    sha256: 'abc',
    sha256Verified: true,
    cached: true,
  };
}

beforeEach(() => {
  __setOrtRuntimeLoaderForTests(null);
  vi.mocked(loadModelWithCache).mockReset();
});

afterEach(() => {
  __setOrtRuntimeLoaderForTests(null);
});

describe('loadOrtRuntime singleton retry', () => {
  it('clears a rejected runtime promise so the next init can retry', async () => {
    const runtime = makeRuntime(makeSession());
    const loader = vi
      .fn<() => Promise<unknown>>()
      .mockRejectedValueOnce(new Error('transient chunk 404'))
      .mockResolvedValueOnce(runtime);
    __setOrtRuntimeLoaderForTests(loader as never);

    await expect(loadOrtRuntime()).rejects.toThrow(/transient chunk 404/);
    // The old implementation cached the rejected promise forever ("bricked").
    await expect(loadOrtRuntime()).resolves.toBe(runtime);
    expect(loader).toHaveBeenCalledTimes(2);
  });
});

describe('MaskDetectorEngine.init lifecycle', () => {
  it('rejects a concurrent init instead of building two sessions', async () => {
    const engine = new MaskDetectorEngine();
    (engine as unknown as { initializing: boolean }).initializing = true;
    await expect(engine.init('/models/m.onnx', 'sha', 'wasm')).rejects.toThrow(/re-entered/);
  });

  it('releases the session when warmup throws, leaving no half-built engine', async () => {
    const session = makeSession({ warmupThrows: true });
    const runtime = makeRuntime(session);
    __setOrtRuntimeLoaderForTests((() => Promise.resolve(runtime)) as never);
    vi.mocked(loadModelWithCache).mockResolvedValue(modelResult());

    const engine = new MaskDetectorEngine();
    await expect(engine.init('/models/m.onnx', 'abc', 'wasm')).rejects.toThrow(/warmup exploded/);

    expect(session.release).toHaveBeenCalledTimes(1);
    expect(engine.isReady).toBe(false);
    expect((engine as unknown as { session: unknown }).session).toBeNull();
    expect((engine as unknown as { initializing: boolean }).initializing).toBe(false);
  });

  it('aborts after an in-flight dispose instead of publishing a zombie session', async () => {
    const session = makeSession();
    const runtime = makeRuntime(session);
    __setOrtRuntimeLoaderForTests((() => Promise.resolve(runtime)) as never);

    let resolveModel: ((value: ModelLoadResult) => void) | null = null;
    vi.mocked(loadModelWithCache).mockImplementation(
      () =>
        new Promise<ModelLoadResult>((resolve) => {
          resolveModel = resolve;
        }),
    );

    const engine = new MaskDetectorEngine();
    const init = engine.init('/models/m.onnx', 'abc', 'wasm');
    await vi.waitFor(() => expect(resolveModel).not.toBeNull());

    const dispose = engine.dispose();
    await expect(dispose).resolves.toBeUndefined();
    resolveModel!(modelResult());

    await expect(init).rejects.toThrow(/interrupted by dispose/);
    expect((engine as unknown as { session: unknown }).session).toBeNull();
    expect(session.release).not.toHaveBeenCalled();
  });
});

describe('MaskDetectorEngine.dispose ordering', () => {
  it('detaches state first, waits for the in-flight run, then releases once', async () => {
    const engine = new MaskDetectorEngine();
    let resolveRun: (() => void) | null = null;
    const run = new Promise<void>((resolve) => {
      resolveRun = resolve;
    });
    const release = vi.fn(async () => {
      expect((engine as unknown as { session: unknown }).session).toBeNull();
      expect((engine as unknown as { activeBackend: unknown }).activeBackend).toBeNull();
    });
    (engine as unknown as { session: unknown }).session = { release };
    (engine as unknown as { activeBackend: unknown }).activeBackend = 'wasm';
    (engine as unknown as { activeRunPromise: Promise<unknown> }).activeRunPromise = run;

    const first = engine.dispose();
    const second = engine.dispose();
    expect(second).toBe(first);
    expect((engine as unknown as { disposed: boolean }).disposed).toBe(true);
    expect((engine as unknown as { session: unknown }).session).toBeNull();
    expect(release).not.toHaveBeenCalled();

    resolveRun!();
    await first;
    expect(release).toHaveBeenCalledTimes(1);
  });

  it('does not wedge when session.release() throws; state stays detached', async () => {
    const engine = new MaskDetectorEngine();
    const release = vi.fn(async () => {
      throw new Error('GPU device already lost');
    });
    (engine as unknown as { session: unknown }).session = { release };
    (engine as unknown as { activeBackend: unknown }).activeBackend = 'webgpu';
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined);

    await expect(engine.dispose()).resolves.toBeUndefined();
    expect(release).toHaveBeenCalledTimes(1);
    expect((engine as unknown as { session: unknown }).session).toBeNull();
    expect((engine as unknown as { activeBackend: unknown }).activeBackend).toBeNull();
    expect(warn).toHaveBeenCalledWith(expect.stringContaining('session.release() failed'));
    warn.mockRestore();
  });
});
