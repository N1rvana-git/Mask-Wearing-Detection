/**
 * Browser-side YOLO11 mask-detection inference kernel.
 *
 * Backend policy: WebGPU first, graceful degradation to WASM (SIMD + worker
 * threads when the page is cross-origin isolated).
 *
 * Runtime hosting: ONNX Runtime Web itself is loaded as a **static ES module**
 * from `/ort/ort.webgpu.min.mjs` (copied there by `scripts/sync-ort.mjs`), not
 * from the npm bare specifier. Reason: when Vite serves the npm ESM bundle it
 * rewrites ONNX Runtime's internal dynamic import of
 * `ort-wasm-simd-threaded.<variant>.mjs` into `...?import`, and the dev server
 * then refuses to serve it (the module lives under `publicDir`) - WebGPU/WASM
 * init fails with a 500. Loading the same bundle as a plain static file keeps
 * `wasmPaths = '/ort/'` verbatim and both backends initialise.
 *
 * Resource discipline (the "GPU memory" red line):
 *   - the 4.9 MB input `Float32Array` is allocated once per engine and reused;
 *   - every `ort.Tensor` created for a run is disposed in a `finally` block,
 *     on success *and* on failure;
 *   - `session.release()` frees the WASM heap / GPU buffers backing the model.
 *
 * No camera capture, no Web Worker, no OffscreenCanvas - those belong to Phase 4.
 */

import type { InferenceSession, Tensor } from 'onnxruntime-web/webgpu';

import { loadModelWithCache } from './modelCache';
import { WARMUP_ROUNDS } from './modelConfig';
import { INPUT_SIZE, rgbaToNchwFloat32, type LetterboxMeta } from './preprocess';
import { postprocessYolo11, type Detection, type PostprocessOptions } from './postprocess';

export type ExecutionBackend = 'webgpu' | 'wasm';
export type ModelVariant = 'fp16' | 'fp32_sim' | 'int8_qdq';

/** Compile-time view of the runtime module; the value is loaded from `/ort/`. */
type OrtRuntime = typeof import('onnxruntime-web/webgpu');

/** Self-hosted runtime location (no CDN, no bare-specifier bundling). */
export const ORT_RUNTIME_URL = '/ort/ort.webgpu.min.mjs';
export const ORT_WASM_PATH_PREFIX = '/ort/';

let ortRuntimePromise: Promise<OrtRuntime> | null = null;
/** Test seam: the real loader is a dynamic import of the self-hosted bundle. */
let ortRuntimeLoader: (() => Promise<OrtRuntime>) | null = null;

/** Load (once) the self-hosted ONNX Runtime Web bundle. */
export async function loadOrtRuntime(): Promise<OrtRuntime> {
  if (!ortRuntimePromise) {
    const attempt = ortRuntimeLoader
      ? ortRuntimeLoader()
      : (import(/* @vite-ignore */ ORT_RUNTIME_URL) as Promise<OrtRuntime>);
    ortRuntimePromise = attempt;
    // A failed dynamic import must not become a permanently rejected singleton:
    // one transient network/chunk failure would otherwise brick this page until
    // reload. Clear the cache so the next init() gets a fresh attempt.
    attempt.catch(() => {
      if (ortRuntimePromise === attempt) ortRuntimePromise = null;
    });
  }
  return ortRuntimePromise;
}

/** Unit-test hook: replace the dynamic-import loader and reset the singleton. */
export function __setOrtRuntimeLoaderForTests(loader: (() => Promise<OrtRuntime>) | null): void {
  ortRuntimeLoader = loader;
  ortRuntimePromise = null;
}

export interface InferenceTimings {
  preprocessMs: number;
  inferMs: number;
  postprocessMs: number;
  totalMs: number;
}

export interface DetectOptions {
  /** Overrides for the frozen postprocess contract (used only for threshold audits). */
  postprocess?: PostprocessOptions;
  /** Keep a CPU copy of the raw `[1,7,8400]` output (235 KB) for offline analysis. */
  captureRaw?: boolean;
}

export interface DetectResult {
  detections: Detection[];
  timings: InferenceTimings;
  /** Present only when `captureRaw` is set; a caller-owned CPU copy of `[1,7,8400]`. */
  rawOutput: Float32Array | null;
}

export interface TensorBufferRunResult {
  detections: Detection[];
  inferMs: number;
  postprocessMs: number;
  /** Present only when `captureRaw` is set; always a copy owned by the caller. */
  rawOutput: Float32Array | null;
}

export interface WebGpuProbe {
  available: boolean;
  adapter: { vendor: string; architecture: string; device: string; description: string } | null;
  error: string | null;
}

export interface EngineDiagnostics {
  backend: ExecutionBackend;
  preferredBackend: 'auto' | ExecutionBackend;
  fallbackReason: string | null;
  webgpu: WebGpuProbe;
  wasm: {
    crossOriginIsolated: boolean;
    simd: boolean | 'fixed' | 'relaxed';
    numThreads: number;
    proxy: boolean;
    wasmPaths: string;
    hardwareConcurrency: number;
  };
  model: {
    fileName: string;
    source: 'cache' | 'network';
    loadMs: number;
    bytes: number;
    sha256: string | null;
    sha256Verified: boolean;
  };
  sessionMs: number;
  warmupMs: number;
  warmupRounds: number;
  initMs: number;
  inputName: string;
  outputName: string;
  inputShape: ReadonlyArray<number | string>;
  outputShape: ReadonlyArray<number | string>;
  ortRuntimeUrl: string;
}

export interface EngineInitOptions {
  cacheName?: string;
  /** Abort a cold start while the runtime/model download or compilation is in flight. */
  signal?: AbortSignal;
  onStatus?: (message: string) => void;
  /**
   * Coarse phase callback for the Phase 4 Worker → main thread progress UI.
   * Fired *before* the work of each phase starts, so the UI can render a
   * staged progress bar (4-5 s cold start) instead of an opaque spinner.
   */
  onStage?: (stage: EngineInitStage, detail?: string) => void;
}

/** Staged cold-start phases surfaced to the interaction UI. */
export type EngineInitStage = 'loading-runtime' | 'downloading' | 'compiling' | 'warming-up';

function describeError(error: unknown): string {
  if (error instanceof Error) return `${error.name}: ${error.message}`;
  return String(error);
}

/**
 * Standalone WebGPU availability probe.
 *
 * Exported because the Phase 4 Worker has to choose the *model file* before it
 * can create a session (`auto` must know whether the FP16/WebGPU or the
 * FP32/WASM route applies), and because the UI wants to show the adapter
 * without instantiating an engine. `MaskDetectorEngine.init()` uses the very
 * same function, so there is exactly one probe implementation.
 */
export async function probeWebGpuAdapter(): Promise<WebGpuProbe> {
  if (typeof navigator === 'undefined' || !navigator.gpu) {
    return { available: false, adapter: null, error: 'navigator.gpu is undefined' };
  }
  try {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) return { available: false, adapter: null, error: 'requestAdapter() returned null' };
    let info = adapter.info ?? null;
    if (!info && typeof adapter.requestAdapterInfo === 'function') {
      try {
        info = await adapter.requestAdapterInfo();
      } catch {
        info = null;
      }
    }
    return {
      available: true,
      adapter: info
        ? {
            vendor: info.vendor ?? '',
            architecture: info.architecture ?? '',
            device: info.device ?? '',
            description: info.description ?? '',
          }
        : null,
      error: null,
    };
  } catch (error) {
    return { available: false, adapter: null, error: describeError(error) };
  }
}

export class MaskDetectorEngine {
  private ort: OrtRuntime | null = null;
  private session: InferenceSession | null = null;
  private activeBackend: ExecutionBackend | null = null;
  private lastDiagnostics: EngineDiagnostics | null = null;
  /** Last WebGPU probe result, retained even when session creation throws. */
  lastWebGpuProbe: WebGpuProbe | null = null;
  private inputName = 'images';
  private outputName = 'output0';
  private disposed = false;
  /** Re-entrancy guard: concurrent init() calls must never build two sessions. */
  private initializing = false;
  /** Idempotent dispose: every caller sees the same teardown promise. */
  private disposePromise: Promise<void> | null = null;
  /** In-flight inference, awaited by dispose() before releasing the session. */
  private activeRunPromise: Promise<unknown> | null = null;

  private readonly inputSize = INPUT_SIZE;
  /** Allocated once, reused by every frame: 3 * 640 * 640 * 4 B = 4.9 MB. */
  private readonly inputBuffer = new Float32Array(3 * INPUT_SIZE * INPUT_SIZE);

  get backend(): ExecutionBackend | null {
    return this.activeBackend;
  }

  get diagnostics(): EngineDiagnostics | null {
    return this.lastDiagnostics;
  }

  get isReady(): boolean {
    return this.session !== null && !this.disposed;
  }

  /** The caller-owned NCHW buffer (exposed for tensor-statistics audits). */
  get inputTensorBuffer(): Float32Array {
    return this.inputBuffer;
  }

  /**
   * Load (through the Cache API) and compile the model, then warm up.
   * Returns the backend that is actually in use, matching the alignment sketch.
   */
  async init(
    modelUrl: string,
    expectedSha256: string,
    preferredBackend: 'auto' | ExecutionBackend = 'auto',
    onProgress?: (loaded: number, total: number) => void,
    options: EngineInitOptions = {},
  ): Promise<ExecutionBackend> {
    if (this.disposed) throw new Error('MaskDetectorEngine: init() called after dispose()');
    if (this.initializing) throw new Error('MaskDetectorEngine: init() re-entered while initializing');
    if (this.session) throw new Error('MaskDetectorEngine: init() called twice without dispose()');

    this.initializing = true;
    try {
      return await this.initializeInternal(modelUrl, expectedSha256, preferredBackend, onProgress, options);
    } catch (error) {
      // Any failed mid-init path (including a dispose that landed during an
      // await) must release a half-built session instead of leaking GPU/WASM
      // memory for the lifetime of the Worker.
      await this.releaseSession();
      throw error;
    } finally {
      this.initializing = false;
    }
  }

  private async initializeInternal(
    modelUrl: string,
    expectedSha256: string,
    preferredBackend: 'auto' | ExecutionBackend,
    onProgress: ((loaded: number, total: number) => void) | undefined,
    options: EngineInitOptions,
  ): Promise<ExecutionBackend> {
    const onStatus = options.onStatus ?? ((): void => undefined);
    const onStage = options.onStage ?? ((): void => undefined);
    const initStart = performance.now();

    this.throwIfInterrupted(options.signal);
    onStage('loading-runtime', ORT_RUNTIME_URL);
    onStatus('loading self-hosted ONNX Runtime ...');
    const ort = await loadOrtRuntime();
    this.throwIfInterrupted(options.signal);
    this.ort = ort;
    this.applyWasmEnv(ort);
    onStatus(`ORT runtime ready (${Object.keys(ort).length} exports)`);

    const webgpu = await probeWebGpuAdapter();
    this.throwIfInterrupted(options.signal);
    this.lastWebGpuProbe = webgpu;
    onStatus(`webgpu probe: ${webgpu.available ? 'adapter ok' : `unavailable (${webgpu.error ?? 'unknown'})`}`);

    onStage('downloading', modelUrl);
    onStatus(`loading model ${modelUrl}`);
    const modelStart = performance.now();
    const model = await loadModelWithCache(modelUrl, expectedSha256, {
      cacheName: options.cacheName,
      ...(options.signal ? { signal: options.signal } : {}),
      onProgress,
    });
    this.throwIfInterrupted(options.signal);
    const modelLoadMs = performance.now() - modelStart;
    onStatus(
      `model ${model.source} in ${modelLoadMs.toFixed(1)} ms (${model.bytesLength} B, sha256 ${
        model.sha256Verified ? 'verified' : 'unverified'
      })`,
    );

    let fallbackReason: string | null = null;
    let sessionMs = 0;
    let warmupMs = 0;
    let warmupRounds = 0;

    if (preferredBackend !== 'wasm') {
      if (webgpu.available) {
        const sessionStart = performance.now();
        onStage('compiling', 'webgpu');
        onStatus('creating webgpu session ...');
        try {
          this.session = await ort.InferenceSession.create(model.bytes, {
            executionProviders: ['webgpu'],
            graphOptimizationLevel: 'all',
          });
          this.throwIfInterrupted(options.signal);
          sessionMs = performance.now() - sessionStart;
          this.activeBackend = 'webgpu';
          onStatus(`webgpu session ready in ${sessionMs.toFixed(1)} ms`);
        } catch (error) {
          const interrupted = this.interruptedError(options.signal);
          if (interrupted) throw interrupted;
          this.session = null;
          fallbackReason = `WebGPU session creation failed: ${describeError(error)}`;
          console.warn(`[MaskDetectorEngine] ${fallbackReason}`);
          if (preferredBackend === 'webgpu') {
            throw new Error(`MaskDetectorEngine: ${fallbackReason}`);
          }
        }
      } else {
        fallbackReason = `WebGPU unavailable: ${webgpu.error ?? 'unknown reason'}`;
        console.warn(`[MaskDetectorEngine] ${fallbackReason}, falling back to WASM`);
        if (preferredBackend === 'webgpu') {
          throw new Error(`MaskDetectorEngine: ${fallbackReason}`);
        }
      }
    }

    if (!this.session) {
      const sessionStart = performance.now();
      onStage('compiling', 'wasm');
      this.session = await ort.InferenceSession.create(model.bytes, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      });
      this.throwIfInterrupted(options.signal);
      sessionMs = performance.now() - sessionStart;
      this.activeBackend = 'wasm';
      onStatus(`wasm session ready in ${sessionMs.toFixed(1)} ms`);
    }

    const backend = this.activeBackend;
    if (backend === null) throw new Error('MaskDetectorEngine: backend selection produced no session');

    this.inputName = this.session.inputNames[0] ?? 'images';
    this.outputName = this.session.outputNames[0] ?? 'output0';
    const inputMeta = this.session.inputMetadata[0];
    const outputMeta = this.session.outputMetadata[0];
    const inputShape = inputMeta && inputMeta.isTensor ? inputMeta.shape : [];
    const outputShape = outputMeta && outputMeta.isTensor ? outputMeta.shape : [];

    warmupRounds = WARMUP_ROUNDS[backend];
    onStage('warming-up', String(warmupRounds));
    const warmupStart = performance.now();
    await this.warmup(warmupRounds);
    this.throwIfInterrupted(options.signal);
    warmupMs = performance.now() - warmupStart;

    this.lastDiagnostics = {
      backend,
      preferredBackend,
      fallbackReason,
      webgpu,
      wasm: {
        crossOriginIsolated: typeof self !== 'undefined' && self.crossOriginIsolated === true,
        simd: ort.env.wasm.simd ?? false,
        numThreads: ort.env.wasm.numThreads ?? 1,
        proxy: ort.env.wasm.proxy ?? false,
        wasmPaths: String(ort.env.wasm.wasmPaths ?? ''),
        hardwareConcurrency: typeof navigator !== 'undefined' ? navigator.hardwareConcurrency || 1 : 1,
      },
      model: {
        fileName: model.cacheKey.split('/').pop() ?? modelUrl,
        source: model.source,
        loadMs: model.loadMs,
        bytes: model.bytesLength,
        sha256: model.sha256,
        sha256Verified: model.sha256Verified,
      },
      sessionMs,
      warmupMs,
      warmupRounds,
      initMs: performance.now() - initStart,
      inputName: this.inputName,
      outputName: this.outputName,
      inputShape,
      outputShape,
      ortRuntimeUrl: ORT_RUNTIME_URL,
    };

    return backend;
  }

  /** Throw a named AbortError when dispose() or the caller's signal interrupted init. */
  private interruptedError(signal?: AbortSignal): Error | null {
    if (this.disposed) return new Error('MaskDetectorEngine: init interrupted by dispose()');
    if (signal?.aborted) {
      const error = new Error('MaskDetectorEngine: init aborted');
      error.name = 'AbortError';
      return error;
    }
    return null;
  }

  private throwIfInterrupted(signal?: AbortSignal): void {
    const error = this.interruptedError(signal);
    if (error) throw error;
  }

  /**
   * Inference from the letterboxed 640x640 canvas RGBA read-back.
   * Contract-compatible entry point: the exact timings split is returned.
   */
  async detectFromRgba(
    rgba: Uint8ClampedArray,
    origWidth: number,
    origHeight: number,
    meta: LetterboxMeta,
    options: DetectOptions = {},
  ): Promise<DetectResult> {
    this.assertReady();
    if (meta.origWidth !== origWidth || meta.origHeight !== origHeight) {
      throw new Error(
        `detectFromRgba: meta size ${meta.origWidth}x${meta.origHeight} disagrees with ${origWidth}x${origHeight}`,
      );
    }

    const t0 = performance.now();
    rgbaToNchwFloat32(rgba, meta.inputSize, meta.inputSize, this.inputBuffer);
    const t1 = performance.now();

    const run = await this.inferAndDecode(this.inputBuffer, meta, options);
    const t3 = performance.now();
    return {
      detections: run.detections,
      timings: {
        preprocessMs: t1 - t0,
        inferMs: run.inferMs,
        postprocessMs: run.postprocessMs,
        totalMs: t3 - t0,
      },
      rawOutput: run.rawOutput,
    };
  }

  /**
   * Inference on a caller-owned, already-filled NCHW buffer.
   * Lets the harness time `preprocessImage()` itself and reuse its own buffer,
   * which is exactly the zero-allocation steady-state path Phase 4 will use.
   */
  async runOnTensorBuffer(
    buffer: Float32Array,
    meta: LetterboxMeta,
    options: DetectOptions = {},
  ): Promise<TensorBufferRunResult> {
    this.assertReady();
    if (buffer.length !== 3 * this.inputSize * this.inputSize) {
      throw new Error(
        `runOnTensorBuffer: expected ${3 * this.inputSize * this.inputSize} floats, got ${buffer.length}`,
      );
    }
    return this.inferAndDecode(buffer, meta, options);
  }

  private async inferAndDecode(
    buffer: Float32Array,
    meta: LetterboxMeta,
    options: DetectOptions,
  ): Promise<TensorBufferRunResult> {
    const run = this.executeInferAndDecode(buffer, meta, options);
    this.activeRunPromise = run;
    try {
      return await run;
    } finally {
      if (this.activeRunPromise === run) this.activeRunPromise = null;
    }
  }

  private async executeInferAndDecode(
    buffer: Float32Array,
    meta: LetterboxMeta,
    options: DetectOptions,
  ): Promise<TensorBufferRunResult> {
    const ort = this.ort;
    const session = this.session;
    if (!ort || !session) throw new Error('MaskDetectorEngine: not initialized');

    const t1 = performance.now();
    const inputTensor = new ort.Tensor('float32', buffer, [1, 3, this.inputSize, this.inputSize]);
    let outputs: InferenceSession.ReturnType | null = null;

    try {
      outputs = await session.run({ [this.inputName]: inputTensor });
      const outputValue = outputs[this.outputName];
      if (!isTensor(ort, outputValue)) {
        throw new Error(`MaskDetectorEngine: missing output tensor '${this.outputName}'`);
      }
      // For WebGPU this awaits the GPU -> CPU readback, which is part of inference cost.
      const raw = (await outputValue.getData()) as Float32Array;
      const t2 = performance.now();

      if (raw.length !== 7 * 8400) {
        throw new Error(`MaskDetectorEngine: unexpected raw output length ${raw.length} (expected 58800)`);
      }
      const detections = postprocessYolo11(raw, meta, options.postprocess);
      const t3 = performance.now();

      return {
        detections,
        inferMs: t2 - t1,
        postprocessMs: t3 - t2,
        rawOutput: options.captureRaw ? Float32Array.from(raw) : null,
      };
    } finally {
      // Iron rule: every tensor created for this run is released here, whether
      // the run succeeded, threw, or was aborted. Skipping this leaks GPU memory
      // that only a page reload can reclaim.
      inputTensor.dispose();
      if (outputs) {
        for (const value of Object.values(outputs)) {
          if (isTensor(ort, value)) value.dispose();
        }
      }
    }
  }

  private applyWasmEnv(ort: OrtRuntime): void {
    // Self-hosted runtime: no CDN, and the loader .mjs/.wasm live next to it.
    ort.env.wasm.wasmPaths = ORT_WASM_PATH_PREFIX;
    // The proxy would move execution into an ORT-owned worker; the harness measures
    // the in-page path, and disabling it keeps the thread model explicit.
    ort.env.wasm.proxy = false;
    ort.env.wasm.simd = true;
    // ORT logs C-level early warnings (e.g. "Unknown CPU vendor" on headless
    // Chrome) through `console.error`, which pollutes the app's error stream and
    // makes "zero console errors" unverifiable. Only real errors are surfaced.
    ort.env.logLevel = 'error';
    const isolated = typeof self !== 'undefined' && self.crossOriginIsolated === true;
    const cores = typeof navigator !== 'undefined' ? navigator.hardwareConcurrency || 1 : 1;
    // Without SharedArrayBuffer (no COOP/COEP) ORT cannot spawn threads.
    ort.env.wasm.numThreads = isolated ? Math.min(4, cores) : 1;
  }

  private async warmup(rounds: number): Promise<void> {
    const ort = this.ort;
    const session = this.session;
    if (!ort || !session) return;
    const dummy = new ort.Tensor('float32', this.inputBuffer, [1, 3, this.inputSize, this.inputSize]);
    try {
      for (let i = 0; i < rounds; i += 1) {
        const outputs = await session.run({ [this.inputName]: dummy });
        for (const value of Object.values(outputs)) {
          if (isTensor(ort, value)) value.dispose();
        }
      }
    } finally {
      dummy.dispose();
    }
  }

  private assertReady(): void {
    if (this.disposed) throw new Error('MaskDetectorEngine: already disposed');
    if (!this.session) throw new Error('MaskDetectorEngine: not initialized');
  }

  /**
   * Release the ORT session (WASM heap + GPU buffers). Idempotent and re-entrant:
   * callers share one teardown promise, so a second Stop click cannot race the
   * first release. State is detached *before* awaiting anything, so an ORT
   * release exception cannot leave the engine looking half-alive.
   */
  dispose(): Promise<void> {
    if (!this.disposePromise) this.disposePromise = this.performDispose();
    return this.disposePromise;
  }

  private async performDispose(): Promise<void> {
    this.disposed = true;
    const session = this.session;
    const run = this.activeRunPromise;
    this.session = null;
    this.activeBackend = null;

    // Let an in-flight inference finish before freeing the backing buffers;
    // releasing underneath a running WebGPU command queue is undefined.
    if (run) {
      try {
        await run;
      } catch {
        // The caller owns the run's error; dispose must still release memory.
      }
    }
    if (session) {
      try {
        await session.release();
      } catch (error) {
        // State is already detached, so a release failure cannot wedge dispose.
        console.warn(`[MaskDetectorEngine] session.release() failed: ${describeError(error)}`);
      }
    }
  }

  /** Detach and release a session created during a failed/interrupted init. */
  private async releaseSession(): Promise<void> {
    const session = this.session;
    this.session = null;
    this.activeBackend = null;
    if (!session) return;
    try {
      await session.release();
    } catch (error) {
      console.warn(`[MaskDetectorEngine] half-built session.release() failed: ${describeError(error)}`);
    }
  }
}

/**
 * `OnnxValue` is a union (`Tensor` | `Map` | sequence); only tensors own memory.
 * The runtime constructor comes from the dynamically loaded module, so the check
 * cannot be a static `instanceof Tensor` import.
 */
function isTensor(ort: OrtRuntime, value: unknown): value is Tensor {
  return typeof ort.Tensor === 'function' && value instanceof (ort.Tensor as unknown as new (...args: never[]) => Tensor);
}
