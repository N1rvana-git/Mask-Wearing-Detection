/**
 * WebSocket URL resolution and exponential-backoff reconnect helper
 * for the WeChat mini-program realtime detection page.
 *
 * Pure, dependency-free CommonJS module shared by
 * `Web/pages/realtime/realtime.js` and Node unit tests.
 *
 * @module utils/realtime-socket
 */

const DEFAULT_WS_URL_PLACEHOLDER = 'ws://YOUR_SERVER_IP:5000/ws';
const DEFAULT_RECONNECT_BASE_DELAY_MS = 1000;
const DEFAULT_RECONNECT_MAX_DELAY_MS = 15000;

function _normalizeUrl(value) {
  return typeof value === 'string' ? value.trim() : '';
}

/**
 * Resolve WebSocket URL with priority:
 *   1. wx.getStorageSync('apiBaseUrl') (`storedUrl`)
 *   2. app.globalData.apiBaseUrl (`appUrl`)
 *   3. `placeholder` (default: DEFAULT_WS_URL_PLACEHOLDER)
 *
 * @param {Object} [options]
 * @param {string} [options.storedUrl]
 * @param {string} [options.appUrl]
 * @param {string} [options.placeholder]
 * @returns {{ url: string, source: 'storage' | 'globalData' | 'placeholder' }}
 */
function resolveSocketUrl(options) {
  const opts = options || {};
  const stored = _normalizeUrl(opts.storedUrl);
  if (stored) {
    return { url: stored, source: 'storage' };
  }

  const fromApp = _normalizeUrl(opts.appUrl);
  if (fromApp) {
    return { url: fromApp, source: 'globalData' };
  }

  const fallback = _normalizeUrl(opts.placeholder) || DEFAULT_WS_URL_PLACEHOLDER;
  return { url: fallback, source: 'placeholder' };
}

/**
 * Compute exponential backoff delay (1s -> 2s -> 4s -> 8s -> 15s cap by default).
 *
 * @param {number} attempt Zero-based reconnect attempt index.
 * @param {Object} [options]
 * @param {number} [options.baseDelayMs=1000]
 * @param {number} [options.maxDelayMs=15000]
 * @returns {number}
 */
function computeReconnectDelayMs(attempt, options) {
  const opts = options || {};
  const baseDelayMs =
    typeof opts.baseDelayMs === 'number' && isFinite(opts.baseDelayMs) && opts.baseDelayMs > 0
      ? opts.baseDelayMs
      : DEFAULT_RECONNECT_BASE_DELAY_MS;
  const maxDelayMs =
    typeof opts.maxDelayMs === 'number' && isFinite(opts.maxDelayMs) && opts.maxDelayMs >= baseDelayMs
      ? opts.maxDelayMs
      : Math.max(baseDelayMs, DEFAULT_RECONNECT_MAX_DELAY_MS);
  const safeAttempt =
    typeof attempt === 'number' && isFinite(attempt) && attempt > 0
      ? Math.floor(attempt)
      : 0;

  const rawDelay = baseDelayMs * Math.pow(2, safeAttempt);
  return Math.min(rawDelay, maxDelayMs);
}

/**
 * Create a single-slot exponential-backoff reconnect scheduler with
 * timer handle cleanup and generation-token protection against stale callbacks.
 *
 * @param {Object} [options]
 * @param {number} [options.baseDelayMs=1000]
 * @param {number} [options.maxDelayMs=15000]
 * @param {(fn: () => void, ms: number) => any} [options.setTimer=setTimeout]
 * @param {(handle: any) => void} [options.clearTimer=clearTimeout]
 */
function createReconnectScheduler(options) {
  const opts = options || {};
  const setTimer = typeof opts.setTimer === 'function' ? opts.setTimer : setTimeout;
  const clearTimer = typeof opts.clearTimer === 'function' ? opts.clearTimer : clearTimeout;

  let timerHandle = null;
  let attempt = 0;
  let generation = 0;

  function cancel() {
    generation += 1;
    if (timerHandle !== null) {
      clearTimer(timerHandle);
      timerHandle = null;
    }
  }

  function reset() {
    cancel();
    attempt = 0;
  }

  function schedule(callback) {
    if (typeof callback !== 'function') {
      return { scheduled: false, delayMs: 0, attempt: attempt };
    }
    // Deduplicate concurrent triggers (e.g. onError immediately followed by onClose).
    if (timerHandle !== null) {
      return { scheduled: false, delayMs: 0, attempt: attempt };
    }

    const delayMs = computeReconnectDelayMs(attempt, opts);
    attempt += 1;
    const currentAttempt = attempt;
    const token = ++generation;

    timerHandle = setTimer(function onReconnectTimer() {
      if (token !== generation) return;
      timerHandle = null;
      callback();
    }, delayMs);

    return { scheduled: true, delayMs: delayMs, attempt: currentAttempt };
  }

  function isPending() {
    return timerHandle !== null;
  }

  function getAttempt() {
    return attempt;
  }

  return {
    schedule: schedule,
    cancel: cancel,
    reset: reset,
    isPending: isPending,
    getAttempt: getAttempt
  };
}

module.exports = {
  DEFAULT_WS_URL_PLACEHOLDER: DEFAULT_WS_URL_PLACEHOLDER,
  DEFAULT_RECONNECT_BASE_DELAY_MS: DEFAULT_RECONNECT_BASE_DELAY_MS,
  DEFAULT_RECONNECT_MAX_DELAY_MS: DEFAULT_RECONNECT_MAX_DELAY_MS,
  resolveSocketUrl: resolveSocketUrl,
  computeReconnectDelayMs: computeReconnectDelayMs,
  createReconnectScheduler: createReconnectScheduler
};
