/**
 * Latest-Frame-Only backpressure slot (single slot, no queue).
 *
 * The Worker must never build a backlog: if inference is slower than capture
 * (WASM FP32 is ~200 ms/frame, i.e. ~5 fps while the camera offers 30), a FIFO
 * queue would grow without bound and the UI would show stale boxes seconds
 * later. Instead there is exactly **one** pending slot.
 *
 * Why `offer()` does not hand the item back directly
 * -------------------------------------------------
 * Frame messages queue up as *tasks* in the Worker's event loop while an
 * inference runs (ORT's WASM call blocks the thread). If the first frame of a
 * burst started inference immediately, every following task would be dispatched
 * one-per-inference and the slot would always look empty - no drops, unbounded
 * backlog, exactly the bug this class exists to prevent. So `offer()` only
 * stores the newest frame and reports `run-now`; the Worker then waits one
 * **macrotask** (`setTimeout(0)`) before calling `claim()`. By then every frame
 * message already queued has been dispatched, and all the older ones have been
 * superseded (closed + reported) - leaving only the freshest frame to infer.
 *
 *   idle  --offer(A)--> busy, slot=A, "run-now"      schedule flush
 *   busy  --offer(B)--> slot=B                       (A closed, dropped busy)
 *   busy  --offer(C)--> slot=C                       (B closed, dropped busy)
 *   flush --claim()---> busy, slot empty             inference starts on C
 *   ...   --finishCurrent()--> slot=D | idle
 *   close -----------> slot closed                   (queued frame closed here)
 *
 * Every discarded item is released through the injected hook, which is how the
 * "100 % of ImageBitmaps are closed" red line stays auditable: one slot, four
 * discard paths (superseded, disposed-queued, disposed-late, not-ready) and each
 * of them goes through `close`.
 */

import type { DropReason } from './protocol';

export interface FrameSlotItem {
  readonly frameId: number;
}

export type OfferResult = 'run-now' | 'queued' | 'rejected';

export interface BackpressureHooks<T extends FrameSlotItem> {
  /** Release the underlying resource (for frames: `bitmap.close()`). */
  close: (item: T) => void;
  /** Report the drop to the main thread so `droppedFrames` is never silent. */
  onDropped: (frameId: number, reason: DropReason) => void;
}

export interface BackpressureStats {
  /** Frames superseded in the slot while the Worker was busy. */
  droppedBusy: number;
  /** Frames still queued when `close()` was called. */
  droppedDisposed: number;
  /** Frames offered after the slot was closed (each one is closed immediately). */
  rejectedDisposed: number;
  /** Items released through `hooks.close` (frames -> `ImageBitmap.close()`). */
  closed: number;
}

export type SlotState = 'idle' | 'busy' | 'closed';

export class LatestFrameOnlyQueue<T extends FrameSlotItem> {
  private state: SlotState = 'idle';
  private pending: T | null = null;
  private readonly counters: BackpressureStats = {
    droppedBusy: 0,
    droppedDisposed: 0,
    rejectedDisposed: 0,
    closed: 0,
  };

  constructor(private readonly hooks: BackpressureHooks<T>) {}

  get currentState(): SlotState {
    return this.state;
  }

  get pendingItem(): T | null {
    return this.pending;
  }

  /** 0 or 1 by construction - the proof that no backlog can exist. */
  get pendingCount(): number {
    return this.pending === null ? 0 : 1;
  }

  get isBusy(): boolean {
    return this.state === 'busy';
  }

  get stats(): Readonly<BackpressureStats> {
    return this.counters;
  }

  /**
   * Store a newly arrived frame.
   *
   * - `run-now`: the slot was idle and this frame is now the slot's content. The
   *   caller must schedule a flush and later `claim()` it (not process it
   *   inline, or the coalescing window would be lost).
   * - `queued`: the Worker is busy; this frame replaced the previously waiting
   *   one, which has already been closed and reported.
   * - `rejected`: the slot is closed; the frame has already been closed.
   */
  offer(item: T): OfferResult {
    if (this.state === 'closed') {
      this.release(item);
      this.counters.rejectedDisposed += 1;
      this.hooks.onDropped(item.frameId, 'disposed');
      return 'rejected';
    }
    if (this.pending !== null) {
      const superseded = this.pending;
      this.pending = null;
      this.release(superseded);
      this.counters.droppedBusy += 1;
      this.hooks.onDropped(superseded.frameId, 'busy');
    }
    this.pending = item;
    if (this.state === 'idle') {
      this.state = 'busy';
      return 'run-now';
    }
    return 'queued';
  }

  /**
   * Take the frame to infer. Only called by the flush macrotask, after the
   * coalescing window closed. Returns `null` if the slot was closed meanwhile.
   */
  claim(): T | null {
    if (this.state === 'closed') return null;
    const item = this.pending;
    this.pending = null;
    return item;
  }

  /**
   * Mark the claimed frame as finished and claim the next one, if any.
   * Returns `null` when the Worker becomes idle (or the slot was closed).
   */
  finishCurrent(): T | null {
    if (this.state === 'closed') return null;
    const next = this.pending;
    if (next === null) {
      this.state = 'idle';
      return null;
    }
    this.pending = null;
    // State stays `busy`: the caller now owns `next`.
    return next;
  }

  /**
   * Close the slot. The queued frame (if any) is released here; the in-flight
   * frame belongs to the processing loop and is released by its own `finally`.
   */
  close(): { closedQueued: number; pendingAtClose: number } {
    const pendingAtClose = this.pendingCount;
    if (this.state === 'closed') return { closedQueued: 0, pendingAtClose };
    this.state = 'closed';
    if (this.pending !== null) {
      const queued = this.pending;
      this.pending = null;
      this.release(queued);
      this.counters.droppedDisposed += 1;
      this.hooks.onDropped(queued.frameId, 'disposed');
      return { closedQueued: 1, pendingAtClose };
    }
    return { closedQueued: 0, pendingAtClose };
  }

  private release(item: T): void {
    this.counters.closed += 1;
    this.hooks.close(item);
  }
}
