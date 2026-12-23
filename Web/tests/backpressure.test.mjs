/**
 * Unit tests for Web/utils/backpressure.js
 *
 * Run: node --test Web/tests/backpressure.test.mjs
 * Uses only Node built-ins (node:test, node:assert/strict, node:module).
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

// Load the mini-program CommonJS module the same way Web/pages/realtime/realtime.js does.
const require = createRequire(import.meta.url);
const { createBackpressureGate } = require('../utils/backpressure.js');

function makeGate(timeoutMs = 3000) {
  let clock = 0;
  const gate = createBackpressureGate({
    timeoutMs,
    now: () => clock
  });
  return {
    gate,
    setClock(value) {
      clock = value;
    }
  };
}

test('normal acquire -> release unlocks (accepted=1, dropped=0)', () => {
  const { gate, setClock } = makeGate();

  assert.equal(gate.tryAcquire(0), true);
  let snap = gate.snapshot();
  assert.equal(snap.inFlight, true);
  assert.equal(snap.inFlightStartedAt, 0);
  assert.equal(snap.acceptedFrames, 1);
  assert.equal(snap.droppedFrames, 0);

  setClock(250);
  assert.equal(gate.snapshot().msInFlight, 250);

  gate.release();
  snap = gate.snapshot();
  assert.equal(snap.inFlight, false);
  assert.equal(snap.inFlightStartedAt, 0);
  assert.equal(snap.msInFlight, 0);
  assert.equal(snap.acceptedFrames, 1);
  assert.equal(snap.droppedFrames, 0);
  assert.equal(snap.timedOutUnlocks, 0);
  assert.equal(snap.resets, 0);

  // release is idempotent and stays unlocked
  gate.release();
  snap = gate.snapshot();
  assert.equal(snap.inFlight, false);
  assert.equal(snap.acceptedFrames, 1);
});

test('busy gate rejects a second acquire and counts it as dropped', () => {
  const { gate } = makeGate();

  assert.equal(gate.tryAcquire(0), true);
  assert.equal(gate.tryAcquire(1000), false);
  assert.equal(gate.tryAcquire(2999), false);

  const snap = gate.snapshot();
  assert.equal(snap.inFlight, true);
  assert.equal(snap.inFlightStartedAt, 0, 'rejected acquire must not extend the deadline');
  assert.equal(snap.acceptedFrames, 1);
  assert.equal(snap.droppedFrames, 2);
  assert.equal(snap.timedOutUnlocks, 0);
});

test('timeout auto-fuse: acquire at t=0, tryAcquire at t=3001 succeeds', () => {
  const { gate } = makeGate();

  assert.equal(gate.tryAcquire(0), true);
  assert.equal(gate.tryAcquire(3001), true);

  const snap = gate.snapshot();
  assert.equal(snap.inFlight, true);
  assert.equal(snap.inFlightStartedAt, 3001);
  assert.equal(snap.acceptedFrames, 2);
  assert.equal(snap.droppedFrames, 0);
  assert.equal(snap.timedOutUnlocks, 1);
});

test('deadline boundary: elapsed < timeout drops, elapsed >= timeout fuses', () => {
  const { gate } = makeGate();

  assert.equal(gate.tryAcquire(0), true);
  assert.equal(gate.tryAcquire(2999), false);
  assert.equal(gate.tryAcquire(3000), true);
  assert.equal(gate.snapshot().timedOutUnlocks, 1);
  assert.equal(gate.snapshot().inFlightStartedAt, 3000);
});

test('sweep() only force-unlocks a stale lock and is idempotent', () => {
  const { gate } = makeGate();

  assert.equal(gate.tryAcquire(0), true);
  assert.equal(gate.sweep(2999), false, 'fresh lock must survive the watchdog');
  assert.equal(gate.snapshot().inFlight, true);

  assert.equal(gate.sweep(3000), true);
  let snap = gate.snapshot();
  assert.equal(snap.inFlight, false);
  assert.equal(snap.inFlightStartedAt, 0);
  assert.equal(snap.timedOutUnlocks, 1);
  assert.equal(snap.resets, 0);

  assert.equal(gate.sweep(9999), false, 'second sweep has nothing to unlock');
  assert.equal(gate.snapshot().timedOutUnlocks, 1);
});

test('disconnect reset clears the lock and a subsequent acquire succeeds', () => {
  const { gate } = makeGate();

  assert.equal(gate.tryAcquire(0), true);
  gate.reset('socket-close');

  let snap = gate.snapshot();
  assert.equal(snap.inFlight, false);
  assert.equal(snap.inFlightStartedAt, 0);
  assert.equal(snap.resets, 1);

  assert.equal(gate.tryAcquire(100), true);
  snap = gate.snapshot();
  assert.equal(snap.inFlight, true);
  assert.equal(snap.inFlightStartedAt, 100);
  assert.equal(snap.resets, 1);
  assert.equal(snap.timedOutUnlocks, 0);
});

test('stale sweep after reset cannot unlock a reacquired lock', () => {
  const { gate } = makeGate();

  assert.equal(gate.tryAcquire(0), true);
  const staleEpoch = gate.getEpoch();

  gate.reset('reconnect');
  assert.equal(gate.tryAcquire(100), true);

  // A watchdog armed for the pre-reset acquisition fires late with a stale token.
  assert.equal(gate.sweep(9000, staleEpoch), false);
  const snap = gate.snapshot();
  assert.equal(snap.inFlight, true);
  assert.equal(snap.inFlightStartedAt, 100);
  assert.equal(snap.timedOutUnlocks, 0);

  // The current acquisition's own watchdog still works at its real deadline.
  assert.equal(gate.sweep(3100, gate.getEpoch()), true);
  assert.equal(gate.snapshot().inFlight, false);
  assert.equal(gate.snapshot().timedOutUnlocks, 1);
});

test('stale watchdog token cannot unlock a newer request after release/reacquire', () => {
  const { gate } = makeGate();

  assert.equal(gate.tryAcquire(0), true);
  const token = gate.getEpoch();

  gate.release();
  assert.equal(gate.tryAcquire(1500), true);

  assert.equal(gate.sweep(3000, token), false, 'old timer must be a no-op');
  const snap = gate.snapshot();
  assert.equal(snap.inFlight, true);
  assert.equal(snap.inFlightStartedAt, 1500);

  // An un-tokened sweep is time-based only and fires at the real deadline.
  assert.equal(gate.sweep(4500), true);
  assert.equal(gate.snapshot().inFlight, false);
});

test('default timeout is 3000ms and default clock is Date.now', () => {
  const gate = createBackpressureGate();

  assert.equal(gate.tryAcquire(0), true);
  assert.equal(gate.sweep(2999), false);
  assert.equal(gate.sweep(3000), true);

  const snap = gate.snapshot();
  assert.equal(snap.timedOutUnlocks, 1);
  assert.equal(snap.resets, 0);
});

/**
 * Deterministic 32-bit PRNG so the fuzz sequence is reproducible in CI.
 * @param {number} seed
 * @returns {() => number}
 */
function mulberry32(seed) {
  let state = seed >>> 0;
  return function next() {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

test('1000-step deterministic fuzz preserves backpressure accounting', () => {
  const TIMEOUT_MS = 3000;
  let clock = 0;
  const gate = createBackpressureGate({
    timeoutMs: TIMEOUT_MS,
    now: () => clock
  });
  const rng = mulberry32(0x5eed1234);

  let accepted = 0;
  let effectiveReleases = 0;
  let effectiveResets = 0;
  let totalResets = 0;
  let inFlight = false;

  function checkInvariant(step, operation) {
    const snap = gate.snapshot();
    assert.equal(typeof snap.inFlight, 'boolean');
    assert.equal(snap.inFlight, inFlight, `step ${step} ${operation}: in-flight drift`);
    assert.equal(snap.acceptedFrames, accepted, `step ${step} ${operation}: accepted drift`);
    assert.equal(snap.resets, totalResets, `step ${step} ${operation}: reset counter drift`);
    assert.ok(snap.droppedFrames >= 0);
    assert.ok(snap.timedOutUnlocks >= 0);
    if (snap.inFlight) {
      assert.ok(snap.inFlightStartedAt <= clock, `step ${step} ${operation}: future start time`);
      assert.ok(clock - snap.inFlightStartedAt >= 0);
    } else {
      assert.equal(snap.inFlightStartedAt, 0, `step ${step} ${operation}: stale start time`);
    }

    // Every accepted frame is resolved exactly once by release, timeout or
    // reset; at most one frame may remain in flight.
    const outstanding =
      snap.acceptedFrames - effectiveReleases - effectiveResets - snap.timedOutUnlocks;
    assert.ok(
      outstanding === 0 || outstanding === 1,
      `step ${step} ${operation}: ${outstanding} unresolved frames`
    );
    assert.equal(
      outstanding,
      snap.inFlight ? 1 : 0,
      `step ${step} ${operation}: lock and accounting disagree`
    );
  }

  for (let step = 0; step < 1000; step += 1) {
    // Advance the virtual clock a little before every action.
    clock += Math.floor(rng() * 400);
    const roll = rng();
    let operation;

    if (roll < 0.34) {
      operation = 'acquire';
      const acquired = gate.tryAcquire(clock);
      if (acquired) {
        accepted += 1;
        inFlight = true;
      }
    } else if (roll < 0.48) {
      operation = 'release';
      const wasInFlight = inFlight;
      gate.release();
      if (wasInFlight) {
        effectiveReleases += 1;
        inFlight = false;
      }
    } else if (roll < 0.60) {
      operation = 'sweep-current';
      const fired = gate.sweep(clock, gate.getEpoch());
      if (fired) {
        assert.ok(inFlight, 'sweep-current fired without an in-flight frame');
        inFlight = false;
      }
    } else if (roll < 0.70) {
      operation = 'sweep-stale-token';
      const staleToken = gate.getEpoch() - 1;
      const fired = gate.sweep(clock, staleToken);
      assert.equal(fired, false, `step ${step}: a stale token must never unlock`);
    } else if (roll < 0.80) {
      operation = 'reset';
      const wasInFlight = inFlight;
      gate.reset('fuzz-reset');
      totalResets += 1;
      if (wasInFlight) {
        effectiveResets += 1;
        inFlight = false;
      }
    } else if (roll < 0.90) {
      operation = 'timeout';
      clock += TIMEOUT_MS + 1 + Math.floor(rng() * 1000);
      const fired = gate.sweep(clock, gate.getEpoch());
      if (fired) {
        assert.ok(inFlight, 'timeout sweep fired without an in-flight frame');
        inFlight = false;
      }
    } else {
      operation = 'reconnect';
      const wasInFlight = inFlight;
      gate.reset('fuzz-reconnect');
      totalResets += 1;
      if (wasInFlight) {
        effectiveResets += 1;
        inFlight = false;
      }
      if (gate.tryAcquire(clock)) {
        accepted += 1;
        inFlight = true;
      }
    }

    checkInvariant(step, operation);
  }

  // The fuzz must actually have exercised both transitions and idling.
  assert.ok(accepted > 0, 'fuzz never admitted a frame');
  assert.ok(totalResets > 0, 'fuzz never reset the gate');
  assert.ok(gate.snapshot().timedOutUnlocks > 0, 'fuzz never timed out a frame');
  assert.equal(gate.snapshot().inFlight, inFlight);
});
