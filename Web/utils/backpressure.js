/**
 * In-flight backpressure gate for the realtime frame pipeline.
 *
 * Pure, dependency-free CommonJS state machine shared by the WeChat
 * mini-program page (`require('../../utils/backpressure.js')`) and Node tests.
 * It admits at most one frame per request/response round trip: while a frame is
 * in flight every further frame is dropped instead of being encoded/queued.
 *
 * Timeout semantics:
 *  - A lock is stale once `now - inFlightStartedAt >= timeoutMs`.
 *  - `tryAcquire()` auto-fuses a stale lock (counts `timedOutUnlocks`) and then
 *    admits the new frame, so a lost server reply can never deadlock the page.
 *  - `sweep()` is the watchdog entry point; it force-unlocks a stale lock.
 *  - Every admitted acquisition gets a new `epoch`. A watchdog captures the
 *    epoch when it is armed and passes it to `sweep(at, epoch)`; if the lock was
 *    released/reset and re-acquired meanwhile, the epoch no longer matches and
 *    the stale timer is a no-op, so it can never unlock a newer request.
 *
 * @module utils/backpressure
 */

/**
 * @typedef {Object} BackpressureSnapshot
 * @property {boolean} inFlight          Whether a frame currently holds the lock.
 * @property {number}  inFlightStartedAt Timestamp of the admitted frame (0 when idle).
 * @property {number}  msInFlight        Milliseconds the current frame has held the lock.
 * @property {number}  droppedFrames     Frames rejected while a fresh lock was held.
 * @property {number}  acceptedFrames    Frames admitted by `tryAcquire`.
 * @property {number}  timedOutUnlocks   Locks force-fused by timeout (`tryAcquire`/`sweep`).
 * @property {number}  resets            `reset()` calls (close/error/stop/unload).
 */

/**
 * @param {Object} [options]
 * @param {number} [options.timeoutMs=3000] Max time a frame may stay in flight.
 * @param {() => number} [options.now=Date.now] Clock injection for tests.
 * @returns {{
 *   tryAcquire: (at?: number) => boolean,
 *   release: () => void,
 *   sweep: (at?: number, epoch?: number) => boolean,
 *   reset: (reason?: string) => void,
 *   snapshot: () => BackpressureSnapshot,
 *   getEpoch: () => number
 * }}
 */
function createBackpressureGate(options) {
  const opts = options || {};
  const timeoutMs =
    typeof opts.timeoutMs === 'number' && opts.timeoutMs > 0
      ? opts.timeoutMs
      : 3000;
  const now = typeof opts.now === 'function' ? opts.now : Date.now;

  let inFlight = false;
  let inFlightStartedAt = 0;
  // Incremented on every transition that invalidates previously armed timers.
  let epoch = 0;
  let acceptedFrames = 0;
  let droppedFrames = 0;
  let timedOutUnlocks = 0;
  let resets = 0;

  function clearLock() {
    inFlight = false;
    inFlightStartedAt = 0;
  }

  function isStale(at) {
    return inFlight && at - inFlightStartedAt >= timeoutMs;
  }

  function readAt(at) {
    return typeof at === 'number' && isFinite(at) ? at : now();
  }

  /**
   * Try to take the single in-flight slot.
   * A rejected call does NOT touch the lock, so it cannot extend the deadline.
   * @param {number} [at] Timestamp override (tests).
   * @returns {boolean} true when the caller may encode/send a frame.
   */
  function tryAcquire(at) {
    const ts = readAt(at);
    if (inFlight) {
      if (!isStale(ts)) {
        droppedFrames += 1;
        return false;
      }
      // Stale lock: fuse it and admit the new frame.
      timedOutUnlocks += 1;
      clearLock();
      epoch += 1;
    }
    inFlight = true;
    inFlightStartedAt = ts;
    acceptedFrames += 1;
    epoch += 1;
    return true;
  }

  /**
   * Normal completion path (server result/error). Idempotent: no-op when idle.
   */
  function release() {
    if (!inFlight) return;
    clearLock();
    epoch += 1;
  }

  /**
   * Watchdog timeout check. Unlocks only a stale lock.
   * @param {number} [at] Timestamp override (tests).
   * @param {number} [epochToken] Epoch captured when the watchdog was armed.
   *   When provided and no longer current, the sweep is ignored.
   * @returns {boolean} true when a stale lock was force-unlocked.
   */
  function sweep(at, epochToken) {
    const ts = readAt(at);
    if (typeof epochToken === 'number' && epochToken !== epoch) return false;
    if (!isStale(ts)) return false;
    clearLock();
    epoch += 1;
    timedOutUnlocks += 1;
    return true;
  }

  /**
   * Unconditional recovery path: socket close/error/reconnect, stop, unload.
   * @param {string} [reason] Diagnostic only.
   */
  function reset(reason) {
    clearLock();
    epoch += 1;
    resets += 1;
  }

  /**
   * @returns {BackpressureSnapshot} Immutable copy of the gate state.
   */
  function snapshot() {
    return {
      inFlight: inFlight,
      inFlightStartedAt: inFlightStartedAt,
      msInFlight: inFlight ? Math.max(0, now() - inFlightStartedAt) : 0,
      droppedFrames: droppedFrames,
      acceptedFrames: acceptedFrames,
      timedOutUnlocks: timedOutUnlocks,
      resets: resets
    };
  }

  /**
   * @returns {number} Current epoch; capture it before arming a watchdog timer.
   */
  function getEpoch() {
    return epoch;
  }

  return {
    tryAcquire: tryAcquire,
    release: release,
    sweep: sweep,
    reset: reset,
    snapshot: snapshot,
    getEpoch: getEpoch
  };
}

module.exports = {
  createBackpressureGate: createBackpressureGate
};
