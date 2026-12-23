#!/usr/bin/env node
/**
 * 1,000-iteration randomized fuzz for the mini-program in-flight backpressure
 * gate. Exercises out-of-order release, stale watchdog sweeps, hard timeouts,
 * socket-close resets and reconnect re-acquisition.
 *
 * Run: node Web/tests/backpressure-fuzz.mjs
 * Exit code 0 only when every invariant held for all 1,000 operations.
 */
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { createBackpressureGate } = require('../utils/backpressure.js');

let seed = 0x5eed1234;
function random() {
  seed = (seed * 1664525 + 1013904223) >>> 0;
  return seed / 4294967296;
}
function pick(values) {
  return values[Math.floor(random() * values.length)];
}

const ITERATIONS = 1000;
const TIMEOUT_MS = 3000;
let clock = 0;
const gate = createBackpressureGate({ timeoutMs: TIMEOUT_MS, now: () => clock });

let acquired = 0;
let released = 0;
let timedOut = 0;
let resets = 0;
let sweeps = 0;
let staleSweepsIgnored = 0;
let maxInFlightObservations = 0;
const failures = [];

function fail(index, message, snapshot) {
  failures.push({ index, message, snapshot });
}

for (let i = 0; i < ITERATIONS; i += 1) {
  clock += Math.floor(random() * 700);
  const op = pick(['acquire', 'acquire', 'release', 'sweep', 'sweep', 'reset']);
  const before = gate.snapshot();

  if (op === 'acquire') {
    const token = gate.getEpoch();
    const ok = gate.tryAcquire(clock);
    if (ok) {
      acquired += 1;
      if (before.inFlight) timedOut += 1; // stale lock auto-fused by tryAcquire
      if (gate.getEpoch() <= token) fail(i, 'acquire did not change the epoch', gate.snapshot());
    } else if (!before.inFlight) {
      fail(i, 'fresh idle gate rejected an acquire', before);
    }
  } else if (op === 'release') {
    const was = gate.snapshot().inFlight;
    gate.release();
    if (was) released += 1;
    if (gate.snapshot().inFlight) fail(i, 'release left the lock held', gate.snapshot());
  } else if (op === 'sweep') {
    const token = random() < 0.5 ? gate.getEpoch() : Math.max(0, gate.getEpoch() - 1 - Math.floor(random() * 3));
    const ok = gate.sweep(clock, token);
    if (ok) {
      sweeps += 1;
      timedOut += 1;
    } else if (token !== gate.getEpoch() && before.inFlight) {
      staleSweepsIgnored += 1;
    }
  } else {
    gate.reset(`fuzz-${i}`);
    resets += 1;
    if (gate.snapshot().inFlight) fail(i, 'reset left the lock held', gate.snapshot());
  }

  const snap = gate.snapshot();
  if (snap.inFlight && snap.inFlightStartedAt > clock) fail(i, 'inFlightStartedAt is in the future', snap);
  if (!snap.inFlight && snap.inFlightStartedAt !== 0) fail(i, 'idle lock kept a timestamp', snap);
  if (!Number.isFinite(snap.msInFlight) || snap.msInFlight < 0) fail(i, 'invalid msInFlight', snap);
  if (snap.acceptedFrames !== acquired) fail(i, 'acceptedFrames counter drifted', snap);
  if (snap.resets !== resets) fail(i, 'reset counter drifted', snap);
  if (snap.timedOutUnlocks !== timedOut) fail(i, 'timedOutUnlocks counter drifted', snap);
  if (snap.inFlight) maxInFlightObservations = Math.max(maxInFlightObservations, 1);
}

// Recovery: after all the chaos, a fresh acquire must still succeed.
gate.reset('final');
const finalAcquire = gate.tryAcquire(clock + 1);
if (!finalAcquire) failures.push({ index: ITERATIONS, message: 'gate did not recover after fuzz' });
if (gate.snapshot().acceptedFrames !== acquired + 1) {
  failures.push({ index: ITERATIONS, message: 'post-recovery acceptedFrames drifted', snapshot: gate.snapshot() });
}

const summary = {
  iterations: ITERATIONS,
  seed: '0x5eed1234',
  acquired,
  released,
  timedOut,
  resets,
  sweeps,
  staleSweepsIgnored,
  maxInFlightObservations,
  finalSnapshot: gate.snapshot(),
  failures,
  passed: failures.length === 0,
};

console.log(JSON.stringify(summary, null, 2));
process.exitCode = summary.passed ? 0 : 1;
