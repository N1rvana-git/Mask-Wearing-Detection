/**
 * Main-thread client for the inference Worker.
 *
 * Responsibilities kept here (and nowhere else):
 *   - create/destroy the Worker (`new Worker(new URL(...), { type: 'module' })`);
 *   - turn a DOM frame source into a transferable `ImageBitmap` (the only place
 *     the main thread allocates one - and therefore the only place that must
 *     close one if the hand-off races a dispose);
 *   - own the init handshake and the dispose handshake;
 *   - forward everything else to the UI.
 *
 * The client never awaits inference. `sendFrameFromElement()` resolves as soon
 * as the message is posted, so a 164 ms WASM inference cannot block the capture
 * loop or the rAF overlay.
 */

import type { BackendPreference } from '../engine';
import {
  createFrameMessage,
  type WorkerDisposedMessage,
  type WorkerDroppedMessage,
  type WorkerErrorMessage,
  type WorkerFrameMessage,
  type WorkerInitMessage,
  type WorkerReadyMessage,
  type WorkerResultMessage,
  type WorkerStatusMessage,
  type WorkerToMainMessage,
} from '../worker/protocol';

export interface WorkerClientEvents {
  onStatus?: (message: WorkerStatusMessage) => void;
  onReady?: (message: WorkerReadyMessage) => void;
  onResult?: (message: WorkerResultMessage) => void;
  onDropped?: (message: WorkerDroppedMessage) => void;
  onError?: (message: WorkerErrorMessage) => void;
  onDisposed?: (message: WorkerDisposedMessage) => void;
}

export interface InitializeOptions {
  confThreshold?: number;
  iouThreshold?: number;
  cacheName?: string;
  timeoutMs?: number;
}

export interface FrameOptions {
  /** Golden reconcile only: ask the Worker to return tensor statistics. */
  captureTensorStats?: boolean;
}

const DEFAULT_INIT_TIMEOUT_MS = 180_000;
const DEFAULT_DISPOSE_TIMEOUT_MS = 3_000;

export class InferenceWorkerClient {
  /** Message-level audit (visible through `window.__PHASE4__.getState()`). */
  readonly counters = { results: 0, dropped: 0, errors: 0, status: 0, ready: 0, disposed: 0 };
  readonly receivedFrameIds: number[] = [];
  private worker: Worker | null = null;
  private disposed = false;
  /** Bumped on every dispose: stale `createImageBitmap` results close themselves. */
  private generation = 0;
  private initSettler: { resolve: (value: WorkerReadyMessage) => void; reject: (error: Error) => void } | null = null;
  private initTimer: number | null = null;
  /** One init promise per client; a re-entrant initialize() must reuse it. */
  private initPromise: Promise<WorkerReadyMessage> | null = null;
  /** One teardown promise per client; Stop can be clicked repeatedly. */
  private disposePromise: Promise<WorkerDisposedMessage | null> | null = null;
  /** Set by the Worker `error` event: terminate instead of waiting 3 s. */
  private workerErrored = false;
  private disposeResolver: ((value: WorkerDisposedMessage | null) => void) | null = null;
  private readonly resultWaiters = new Map<
    number,
    { resolve: (message: WorkerResultMessage) => void; reject: (error: Error) => void; timer: number }
  >();
  private readonly handleMessage = (event: MessageEvent<WorkerToMainMessage>): void => {
    this.onMessage(event.data);
  };

  constructor(private readonly events: WorkerClientEvents = {}) {}

  get isInitialized(): boolean {
    return this.worker !== null && !this.disposed && this.initSettler === null && this.ready !== null;
  }

  private ready: WorkerReadyMessage | null = null;

  get readyInfo(): WorkerReadyMessage | null {
    return this.ready;
  }

  /** Spawn the module Worker. Idempotent while alive. */
  private ensureWorker(): Worker {
    if (this.worker) return this.worker;
    this.disposed = false;
    this.generation += 1;
    const worker = new Worker(new URL('../worker/inference.worker.ts', import.meta.url), {
      type: 'module',
      name: 'mask-inference-worker',
    });
    worker.addEventListener('message', this.handleMessage);
    worker.addEventListener('error', (event) => {
      this.workerErrored = true;
      this.events.onError?.({
        type: 'error',
        message: `worker error: ${event.message || 'unknown worker error'}`,
        fatal: true,
      });
      this.rejectInit(new Error(`worker error: ${event.message}`));
      this.rejectResultWaiters(new Error(`worker error: ${event.message || 'unknown worker error'}`));
    });
    worker.addEventListener('messageerror', () => {
      this.events.onError?.({ type: 'error', message: 'worker messageerror (structured clone failed)', fatal: false });
    });
    this.worker = worker;
    return worker;
  }

  /** Post `init` and resolve once the Worker reports `ready`. */
  initialize(preference: BackendPreference, options: InitializeOptions = {}): Promise<WorkerReadyMessage> {
    if (this.disposed) throw new Error('inference worker: initialize() called after dispose()');
    if (this.ready) return Promise.resolve(this.ready);
    // Re-entrancy guard: do NOT overwrite an existing initSettler/initTimer.
    // A second click (or an auto-start racing a manual start) must join the
    // original handshake instead of orphaning its promise forever.
    if (this.initPromise) return this.initPromise;

    const worker = this.ensureWorker();
    const timeoutMs = options.timeoutMs ?? DEFAULT_INIT_TIMEOUT_MS;
    this.initPromise = new Promise<WorkerReadyMessage>((resolve, reject) => {
      this.initSettler = { resolve, reject };
      this.initTimer = window.setTimeout(() => {
        this.rejectInit(new Error(`inference worker init timed out after ${timeoutMs} ms`));
      }, timeoutMs);
      const message: WorkerInitMessage = {
        type: 'init',
        preferredBackend: preference,
        ...(options.confThreshold !== undefined ? { confThreshold: options.confThreshold } : {}),
        ...(options.iouThreshold !== undefined ? { iouThreshold: options.iouThreshold } : {}),
        ...(options.cacheName !== undefined ? { cacheName: options.cacheName } : {}),
      };
      worker.postMessage(message);
    });
    return this.initPromise;
  }

  /** Update thresholds without rebuilding the session. */
  setConfig(config: { confThreshold?: number; iouThreshold?: number }): void {
    if (!this.worker) return;
    this.worker.postMessage({ type: 'config', ...config });
  }

  /**
   * Resolve with the `result` message for a specific frame (golden reconcile).
   * Ordinary streaming does not use this - it is a one-shot await, not a queue.
   */
  waitForResult(frameId: number, timeoutMs = 120_000): Promise<WorkerResultMessage> {
    return new Promise<WorkerResultMessage>((resolve, reject) => {
      const timer = window.setTimeout(() => {
        this.resultWaiters.delete(frameId);
        reject(new Error(`inference worker: timed out waiting for frame ${frameId}`));
      }, timeoutMs);
      this.resultWaiters.set(frameId, { resolve, reject, timer });
    });
  }

  /**
   * Create an `ImageBitmap` from a DOM source and transfer it.
   * Resolves `true` when the frame was posted, `false` when it was skipped.
   */
  async sendFrameFromElement(
    source: CanvasImageSource,
    frameId: number,
    capturedAt: number,
    options: FrameOptions = {},
  ): Promise<boolean> {
    const worker = this.worker;
    if (!worker || this.disposed) return false;
    const generation = this.generation;
    let bitmap: ImageBitmap;
    try {
      // `colorSpaceConversion: 'none'` keeps Chrome from applying an ICC
      // transform: the Python reference decodes raw BGR, so both sides must see
      // identical pixels (same options as the Phase 3 harness).
      bitmap = await createImageBitmap(source, {
        imageOrientation: 'none',
        premultiplyAlpha: 'none',
        colorSpaceConversion: 'none',
      });
    } catch (error) {
      this.events.onError?.({
        type: 'error',
        message: `createImageBitmap failed: ${error instanceof Error ? error.message : String(error)}`,
        fatal: false,
      });
      return false;
    }
    return this.transferBitmap(bitmap, generation, frameId, capturedAt, options);
  }

  /** Same as above but for a caller-owned bitmap (golden reconcile path). */
  sendBitmap(
    bitmap: ImageBitmap,
    frameId: number,
    capturedAt: number,
    options: FrameOptions = {},
  ): boolean {
    return this.transferBitmap(bitmap, this.generation, frameId, capturedAt, options);
  }

  private transferBitmap(
    bitmap: ImageBitmap,
    generation: number,
    frameId: number,
    capturedAt: number,
    options: FrameOptions,
  ): boolean {
    // A dispose can land while `createImageBitmap` is awaiting: the bitmap must
    // be closed here rather than transferred into a terminated Worker.
    if (generation !== this.generation || this.disposed || !this.worker) {
      bitmap.close();
      return false;
    }
    let message: WorkerFrameMessage;
    let transfer: Transferable[];
    try {
      ({ message, transfer } = createFrameMessage(frameId, capturedAt, bitmap, options));
    } catch (error) {
      bitmap.close();
      this.events.onError?.({
        type: 'error',
        message: error instanceof Error ? error.message : String(error),
        fatal: false,
      });
      return false;
    }
    this.worker.postMessage(message, transfer);
    return true;
  }

  /**
   * Post `dispose`, wait for the Worker's release report, then terminate.
   * Idempotent: every concurrent/repeated caller shares one teardown promise.
   */
  dispose(timeoutMs: number = DEFAULT_DISPOSE_TIMEOUT_MS): Promise<WorkerDisposedMessage | null> {
    if (!this.disposePromise) this.disposePromise = this.performDispose(timeoutMs);
    return this.disposePromise;
  }

  private async performDispose(timeoutMs: number): Promise<WorkerDisposedMessage | null> {
    const worker = this.worker;
    const errored = this.workerErrored;
    this.disposed = true;
    this.generation += 1;
    this.rejectInit(new Error('inference worker disposed during init'));
    this.rejectResultWaiters(new Error('inference worker disposed while a result was awaited'));
    if (!worker) return null;

    // A crashed Worker will never answer `dispose`; waiting the full timeout is
    // pure dead time and leaves a zombie Worker alive meanwhile.
    if (errored) {
      this.teardownWorker(worker);
      return null;
    }

    let timer: number | null = null;
    try {
      const reported = new Promise<WorkerDisposedMessage | null>((resolve) => {
        this.disposeResolver = resolve;
      });
      const timeout = new Promise<null>((resolve) => {
        timer = window.setTimeout(() => resolve(null), timeoutMs);
      });
      worker.postMessage({ type: 'dispose' });
      return await Promise.race([reported, timeout]);
    } finally {
      if (timer !== null) window.clearTimeout(timer);
      this.disposeResolver = null;
      this.teardownWorker(worker);
    }
  }

  private teardownWorker(worker: Worker): void {
    worker.removeEventListener('message', this.handleMessage);
    worker.terminate();
    if (this.worker === worker) this.worker = null;
    this.ready = null;
    this.initPromise = null;
  }

  /**
   * Synchronous last-resort teardown for `beforeunload` / `pagehide`:
   * `terminate()` cannot wait, but it does free the Worker and its GPU session.
   */
  terminateNow(): void {
    this.disposed = true;
    this.generation += 1;
    this.rejectInit(new Error('inference worker terminated'));
    this.rejectResultWaiters(new Error('inference worker terminated'));
    const worker = this.worker;
    this.worker = null;
    this.ready = null;
    this.initPromise = null;
    if (worker) {
      worker.removeEventListener('message', this.handleMessage);
      worker.terminate();
    }
    // A later dispose() must not hang waiting for a worker that is gone.
    if (!this.disposePromise) this.disposePromise = Promise.resolve(null);
  }

  private rejectInit(error: Error): void {
    if (this.initTimer !== null) {
      window.clearTimeout(this.initTimer);
      this.initTimer = null;
    }
    const settler = this.initSettler;
    this.initSettler = null;
    this.initPromise = null;
    settler?.reject(error);
  }

  private settleResult(message: WorkerResultMessage): void {
    const waiter = this.resultWaiters.get(message.frameId);
    if (!waiter) return;
    this.resultWaiters.delete(message.frameId);
    window.clearTimeout(waiter.timer);
    waiter.resolve(message);
  }

  private rejectResultWaiter(frameId: number, error: Error): boolean {
    const waiter = this.resultWaiters.get(frameId);
    if (!waiter) return false;
    this.resultWaiters.delete(frameId);
    window.clearTimeout(waiter.timer);
    waiter.reject(error);
    return true;
  }

  private rejectResultWaiters(error: Error): void {
    for (const [frameId, waiter] of this.resultWaiters) {
      window.clearTimeout(waiter.timer);
      waiter.reject(error);
      this.resultWaiters.delete(frameId);
    }
  }

  private onMessage(message: WorkerToMainMessage): void {
    if (message.type === 'result') {
      this.counters.results += 1;
      if (this.receivedFrameIds.length < 500) this.receivedFrameIds.push(message.frameId);
    } else if (message.type === 'dropped') {
      this.counters.dropped += 1;
    } else if (message.type === 'error') {
      this.counters.errors += 1;
    } else if (message.type === 'status') {
      this.counters.status += 1;
    } else if (message.type === 'ready') {
      this.counters.ready += 1;
    } else if (message.type === 'disposed') {
      this.counters.disposed += 1;
    }
    switch (message.type) {
      case 'status':
        this.events.onStatus?.(message);
        return;
      case 'ready': {
        this.ready = message;
        if (this.initTimer !== null) {
          window.clearTimeout(this.initTimer);
          this.initTimer = null;
        }
        const settler = this.initSettler;
        this.initSettler = null;
        this.initPromise = null;
        settler?.resolve(message);
        this.events.onReady?.(message);
        return;
      }
      case 'result':
        this.settleResult(message);
        this.events.onResult?.(message);
        return;
      case 'dropped':
        // The Worker has already released this frame and will never send a
        // result for it. Reject the matching awaiter immediately instead of
        // letting a golden-reconcile call block for its full 180 s timeout.
        this.rejectResultWaiter(
          message.frameId,
          new Error(`inference worker: frame ${message.frameId} dropped (${message.reason})`),
        );
        this.events.onDropped?.(message);
        return;
      case 'error': {
        this.events.onError?.(message);
        const error = new Error(message.message);
        if (message.fatal) {
          this.rejectInit(error);
          this.rejectResultWaiters(error);
        } else {
          // Worker frame errors are formatted as `frame <id>: ...`; settle that
          // one waiter now. If exactly one single-shot await is pending and the
          // id cannot be parsed, it is still safer to fail it than to hang.
          const match = /^frame (\d+):/.exec(message.message);
          if (match) {
            this.rejectResultWaiter(Number.parseInt(match[1], 10), error);
          } else if (this.resultWaiters.size === 1) {
            const [frameId] = this.resultWaiters.keys();
            this.rejectResultWaiter(frameId, error);
          }
        }
        return;
      }
      case 'disposed':
        this.events.onDisposed?.(message);
        this.disposeResolver?.(message);
        return;
    }
  }
}
