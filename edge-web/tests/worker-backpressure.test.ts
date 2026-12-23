import { describe, expect, it } from 'vitest';

import { LatestFrameOnlyQueue } from '../src/worker/backpressure';
import type { DropReason } from '../src/worker/protocol';

interface TestFrame {
  frameId: number;
  closedTimes: number;
}

interface HarnessState {
  queue: LatestFrameOnlyQueue<TestFrame>;
  drops: Array<{ frameId: number; reason: DropReason }>;
}

function createHarness(): HarnessState {
  const drops: Array<{ frameId: number; reason: DropReason }> = [];
  const queue = new LatestFrameOnlyQueue<TestFrame>({
    close: (frame) => {
      frame.closedTimes += 1;
    },
    onDropped: (frameId, reason) => {
      drops.push({ frameId, reason });
    },
  });
  return { queue, drops };
}

function frame(frameId: number): TestFrame {
  return { frameId, closedTimes: 0 };
}

describe('LatestFrameOnlyQueue (single-slot backpressure)', () => {
  it('stores the first frame and reports run-now without handing it over', () => {
    const { queue } = createHarness();
    const first = frame(1);
    expect(queue.offer(first)).toBe('run-now');
    // The flush macrotask must claim it later; that window is what lets the
    // burst of already-queued frame messages coalesce.
    expect(queue.pendingItem).toBe(first);
    expect(queue.isBusy).toBe(true);
    expect(queue.claim()).toBe(first);
    expect(queue.pendingItem).toBeNull();
  });

  it('keeps exactly one pending frame while busy', () => {
    const { queue, drops } = createHarness();
    queue.offer(frame(1));
    queue.claim();
    expect(queue.offer(frame(2))).toBe('queued');
    expect(queue.pendingCount).toBe(1);
    expect(queue.offer(frame(3))).toBe('queued');
    expect(queue.pendingCount).toBe(1);
    expect(queue.pendingItem?.frameId).toBe(3);
    expect(drops).toEqual([{ frameId: 2, reason: 'busy' }]);
    expect(queue.stats.droppedBusy).toBe(1);
  });

  it('closes the superseded frame but never the accepted one', () => {
    const { queue } = createHarness();
    const first = frame(1);
    const second = frame(2);
    const third = frame(3);
    queue.offer(first);
    queue.claim();
    queue.offer(second);
    queue.offer(third);
    queue.offer(frame(4));

    expect(second.closedTimes).toBe(1); // superseded when 3 arrived
    expect(third.closedTimes).toBe(1); // superseded when 4 arrived
    expect(first.closedTimes).toBe(0); // still in flight
    expect(queue.pendingItem?.frameId).toBe(4);
  });

  it('drains the queued frame through finishCurrent, then goes idle', () => {
    const { queue } = createHarness();
    queue.offer(frame(1));
    const claimed = queue.claim();
    expect(claimed?.frameId).toBe(1);
    const queued = frame(2);
    queue.offer(queued);

    const next = queue.finishCurrent();
    expect(next).toBe(queued);
    expect(queue.isBusy).toBe(true); // processing `next`
    expect(queue.finishCurrent()).toBeNull();
    expect(queue.currentState).toBe('idle');
    expect(queue.pendingCount).toBe(0);
  });

  it('closes the queued frame on dispose and reports it as disposed', () => {
    const { queue, drops } = createHarness();
    queue.offer(frame(1));
    queue.claim();
    const queued = frame(2);
    queue.offer(queued);

    const result = queue.close();
    expect(result).toEqual({ closedQueued: 1, pendingAtClose: 1 });
    expect(queued.closedTimes).toBe(1);
    expect(drops).toEqual([{ frameId: 2, reason: 'disposed' }]);
    expect(queue.currentState).toBe('closed');
    // The in-flight frame is owned by the processing loop, not by the queue.
    expect(queue.finishCurrent()).toBeNull();
    expect(queue.claim()).toBeNull();
  });

  it('closes a frame that was stored but never claimed when dispose lands first', () => {
    const { queue, drops } = createHarness();
    const stored = frame(5);
    expect(queue.offer(stored)).toBe('run-now'); // flush still scheduled
    const result = queue.close();
    expect(result.closedQueued).toBe(1);
    expect(stored.closedTimes).toBe(1);
    expect(drops).toEqual([{ frameId: 5, reason: 'disposed' }]);
    expect(queue.claim()).toBeNull();
  });

  it('closes and rejects every frame offered after dispose', () => {
    const { queue, drops } = createHarness();
    queue.close();
    const late = frame(7);
    expect(queue.offer(late)).toBe('rejected');
    expect(late.closedTimes).toBe(1);
    expect(drops).toEqual([{ frameId: 7, reason: 'disposed' }]);
    expect(queue.stats.rejectedDisposed).toBe(1);
  });

  it('never holds more than one pending frame and never re-closes', () => {
    const { queue, drops } = createHarness();
    const seen = new Map<number, TestFrame>();
    let processing: TestFrame | null = null;
    let processedCount = 0;
    let nextId = 0;
    let offers = 0;

    // Deterministic pseudo-random mix of offers and completions. A 200 ms WASM
    // inference against a 30 fps source means far more offers than completions.
    let seed = 42;
    const random = (): number => {
      seed = (seed * 1664525 + 1013904223) % 4294967296;
      return seed / 4294967296;
    };

    for (let step = 0; step < 500; step += 1) {
      if (random() < 0.7) {
        const item = frame(nextId);
        seen.set(nextId, item);
        nextId += 1;
        offers += 1;
        const result = queue.offer(item);
        expect(queue.pendingCount).toBeLessThanOrEqual(1);
        if (result === 'run-now') {
          // The flush macrotask claims immediately in this simulation.
          expect(queue.claim()).toBe(item);
          processing = item;
        }
      } else if (processing !== null) {
        // Simulate the Worker's per-frame `finally { bitmap.close() }`.
        processing.closedTimes += 1;
        processedCount += 1;
        processing = queue.finishCurrent();
      }
    }

    // Dispose ordering used by the Worker: close the slot first (queued frame is
    // released), then let the in-flight frame finish and close itself.
    queue.close();
    if (processing !== null) {
      (processing as TestFrame).closedTimes += 1;
      processedCount += 1;
      processing = null;
    }

    // Iron rule: every offered frame was closed exactly once - no leak, no double close.
    for (const item of seen.values()) {
      expect(item.closedTimes).toBe(1);
    }
    // Conservation: frames closed by the slot + frames closed by the pipeline == offered.
    expect(queue.stats.closed).toBe(seen.size - processedCount);
    expect(drops.length).toBe(
      queue.stats.droppedBusy + queue.stats.droppedDisposed + queue.stats.rejectedDisposed,
    );
    expect(processedCount).toBeGreaterThan(20);
    expect(seen.size).toBe(offers);
    expect(offers).toBeGreaterThan(250);
  });
});
