/**
 * Regression and unit tests for [F-01]:
 *   - Web/app.js hardcoded LAN IP removal
 *   - Web/pages/realtime/realtime.js URL resolution priority & exponential backoff reconnect
 *   - Web/pages/realtime/realtime.js _startStreaming reconnect & cleanup on unload / _closeSocket
 *   - Web/pages/realtime/realtime.wxml <camera bindstop="handleCameraStop">
 *
 * Run: node --test Web/tests/realtime-socket.test.mjs
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const WEB_ROOT = path.resolve(__dirname, '..');
const APP_JS_PATH = path.join(WEB_ROOT, 'app.js');
const REALTIME_JS_PATH = path.join(WEB_ROOT, 'pages', 'realtime', 'realtime.js');
const REALTIME_WXML_PATH = path.join(WEB_ROOT, 'pages', 'realtime', 'realtime.wxml');
const nodeRequire = createRequire(import.meta.url);
const {
  DEFAULT_WS_URL_PLACEHOLDER,
  resolveSocketUrl,
  computeReconnectDelayMs,
  createReconnectScheduler
} = nodeRequire('../utils/realtime-socket.js');

function createFakeTimers() {
  let nextId = 1;
  /** @type {Map<number, { fn: Function, delay: number }>} */
  const timers = new Map();
  const scheduledDelays = [];

  return {
    setTimeout(fn, delay) {
      const id = nextId++;
      timers.set(id, { fn, delay });
      scheduledDelays.push(delay);
      return id;
    },
    clearTimeout(id) {
      timers.delete(id);
    },
    pendingCount() {
      return timers.size;
    },
    pendingDelays() {
      return Array.from(timers.values()).map(entry => entry.delay);
    },
    allScheduledDelays() {
      return scheduledDelays.slice();
    },
    fireOldest() {
      const first = timers.entries().next();
      if (first.done) return false;
      const [id, entry] = first.value;
      timers.delete(id);
      entry.fn();
      return true;
    }
  };
}

function loadAppDefinition() {
  const code = fs.readFileSync(APP_JS_PATH, 'utf8');
  let captured = null;
  vm.runInNewContext(
    code,
    {
      App(def) {
        captured = def;
      }
    },
    { filename: APP_JS_PATH }
  );
  assert.ok(captured, 'Web/app.js must call App(...)');
  return captured;
}

function createRealtimeHarness(options = {}) {
  const code = fs.readFileSync(REALTIME_JS_PATH, 'utf8');
  const timers = createFakeTimers();
  const storage = new Map(Object.entries(options.storage || {}));
  const sockets = [];
  const connectUrls = [];
  const connectCalls = [];
  const warnings = [];
  const toasts = [];
  const drawCalls = {
    clearRect: [],
    strokeRect: [],
    fillRect: [],
    fillText: []
  };
  let listenerStarts = 0;
  let listenerStops = 0;

  const overlayCtx = {
    fillStyle: '',
    strokeStyle: '',
    lineWidth: 0,
    font: '',
    measureText(text) {
      return { width: String(text).length * 8 };
    },
    clearRect(...args) {
      drawCalls.clearRect.push(args);
    },
    strokeRect(...args) {
      drawCalls.strokeRect.push(args);
    },
    fillRect(...args) {
      drawCalls.fillRect.push(args);
    },
    fillText(...args) {
      drawCalls.fillText.push(args);
    }
  };
  const overlayCanvas = {
    width: 200,
    height: 100,
    getContext() {
      return overlayCtx;
    }
  };

  const appInstance = {
    globalData: {
      apiBaseUrl: options.appApiBaseUrl !== undefined ? options.appApiBaseUrl : '',
      frameRate: 5
    }
  };

  function makeSocket(url) {
    const handlers = {
      open: [],
      close: [],
      error: [],
      message: []
    };
    const sock = {
      url,
      closed: false,
      sentPayloads: [],
      onOpen(cb) { handlers.open.push(cb); },
      onClose(cb) { handlers.close.push(cb); },
      onError(cb) { handlers.error.push(cb); },
      onMessage(cb) { handlers.message.push(cb); },
      send(payload) {
        sock.sentPayloads.push(payload);
      },
      close() {
        sock.closed = true;
        if (!options.omitReadyState) {
          sock.readyState = 3;
        }
        if (options.emitCloseOnSocketClose) {
          sock.emitClose();
        }
      },
      emitOpen() {
        if (!options.omitReadyState) {
          sock.readyState = 1;
        }
        handlers.open.forEach(cb => cb());
      },
      emitClose() {
        if (!options.omitReadyState) {
          sock.readyState = 3;
        }
        handlers.close.forEach(cb => cb());
      },
      emitError(err = { errMsg: 'mock error' }) {
        if (!options.omitReadyState) {
          sock.readyState = 3;
        }
        handlers.error.forEach(cb => cb(err));
      },
      emitMessage(payload) {
        const data = typeof payload === 'string'
          ? payload
          : JSON.stringify(payload);
        handlers.message.forEach(cb => cb({ data }));
      }
    };
    if (!options.omitReadyState) {
      sock.readyState = 0;
    }
    return sock;
  }

  const wxMock = {
    getStorageSync(key) {
      return storage.has(key) ? storage.get(key) : '';
    },
    setStorageSync(key, value) {
      storage.set(key, value);
    },
    removeStorageSync(key) {
      storage.delete(key);
    },
    connectSocket(connectOptions) {
      const url = connectOptions.url;
      connectUrls.push(url);
      connectCalls.push(connectOptions);
      const sock = makeSocket(url);
      sockets.push(sock);
      return sock;
    },
    createCameraContext() {
      return {
        onCameraFrame() {
          return {
            start({ success }) {
              listenerStarts += 1;
              if (success) success();
            },
            stop() {
              listenerStops += 1;
            }
          };
        }
      };
    },
    createSelectorQuery() {
      return {
        in() { return this; },
        select() { return this; },
        fields() { return this; },
        exec() {}
      };
    },
    showToast(payload) {
      toasts.push(payload);
    }
  };

  let pageDef = null;
  const pageRequire = createRequire(REALTIME_JS_PATH);

  vm.runInNewContext(
    code,
    {
      require: pageRequire,
      getApp: () => appInstance,
      Page(def) {
        pageDef = def;
      },
      wx: wxMock,
      setTimeout: timers.setTimeout,
      clearTimeout: timers.clearTimeout,
      console: {
        log() {},
        warn(...args) { warnings.push(args.join(' ')); },
        error() {}
      },
      Date,
      Math,
      JSON,
      String,
      Number,
      Array,
      Object,
      Boolean,
      Error,
      isFinite,
      Uint8ClampedArray
    },
    { filename: REALTIME_JS_PATH }
  );

  assert.ok(pageDef, 'realtime.js must call Page(...)');

  const page = Object.assign({}, pageDef, {
    data: JSON.parse(JSON.stringify(pageDef.data)),
    overlayCtx,
    overlayCanvasNode: overlayCanvas,
    setData(patch) {
      Object.assign(this.data, patch);
    }
  });

  return {
    page,
    timers,
    sockets,
    connectUrls,
    connectCalls,
    warnings,
    toasts,
    drawCalls,
    overlayCtx,
    overlayCanvas,
    storage,
    appInstance,
    getListenerCounts: () => ({ starts: listenerStarts, stops: listenerStops })
  };
}

test('Web/app.js does not hardcode a LAN IP in globalData.apiBaseUrl', () => {
  const appDef = loadAppDefinition();
  assert.equal(appDef.globalData.apiBaseUrl, '');
});

test('URL resolution prioritizes storage over app.globalData, then placeholder', () => {
  // 1. storage overrides app.globalData
  {
    const h = createRealtimeHarness({
      appApiBaseUrl: 'ws://10.0.0.2:5000/ws',
      storage: { apiBaseUrl: '  ws://192.168.1.99:5000/ws  ' }
    });
    h.page._connectSocket();
    assert.deepEqual(h.connectUrls, ['ws://192.168.1.99:5000/ws']);
    assert.equal(h.warnings.length, 0);
  }

  // 2. empty/whitespace storage falls back to app.globalData
  {
    const h = createRealtimeHarness({
      appApiBaseUrl: ' ws://10.0.0.2:5000/ws ',
      storage: { apiBaseUrl: '   ' }
    });
    h.page._connectSocket();
    assert.deepEqual(h.connectUrls, ['ws://10.0.0.2:5000/ws']);
    assert.equal(h.warnings.length, 0);
  }

  // 3. both empty -> warn with YOUR_SERVER_IP, do NOT dial placeholder or schedule reconnect
  {
    const h = createRealtimeHarness({
      appApiBaseUrl: '',
      storage: {}
    });
    h.page._connectSocket();
    assert.deepEqual(h.connectUrls, []);
    assert.equal(h.warnings.length, 1);
    assert.match(h.warnings[0], /YOUR_SERVER_IP/);
    assert.equal(h.page.data.needsConfig, true);
    assert.equal(h.page.data.connected, false);
    assert.equal(h.timers.pendingCount(), 0);
  }
});

test('WebSocket disconnect schedules exponential backoff reconnect and resets after open', () => {
  const h = createRealtimeHarness({
    storage: { apiBaseUrl: 'ws://example.local:5000/ws' }
  });

  h.page.onReady();
  assert.equal(h.timers.fireOldest(), true, 'readyTimer should fire');
  assert.equal(h.sockets.length, 1);

  // First connect fails with error followed by close: must deduplicate to one 1000ms timer.
  h.sockets[0].emitError();
  h.sockets[0].emitClose();
  assert.equal(h.page.data.connected, false);
  assert.equal(h.page.socket, null);
  assert.deepEqual(h.timers.pendingDelays(), [1000]);

  // Expected backoff progression: 1000 -> 2000 -> 4000 -> 8000 -> 15000 -> 15000
  const expectedDelays = [2000, 4000, 8000, 15000, 15000];
  for (const nextDelay of expectedDelays) {
    assert.equal(h.timers.fireOldest(), true);
    const latest = h.sockets[h.sockets.length - 1];
    latest.emitClose();
    assert.deepEqual(h.timers.pendingDelays(), [nextDelay]);
  }

  // Next reconnect succeeds -> backoff resets to 1000ms on subsequent disconnect.
  assert.equal(h.timers.fireOldest(), true);
  const recovered = h.sockets[h.sockets.length - 1];
  recovered.emitOpen();
  assert.equal(h.page.data.connected, true);
  assert.equal(h.timers.pendingCount(), 0);

  recovered.emitClose();
  assert.equal(h.page.data.connected, false);
  assert.deepEqual(h.timers.pendingDelays(), [1000]);
});

test('onUnload and _closeSocket cancel pending reconnect timers and block further reconnects', () => {
  // Case 1: _closeSocket while reconnect timer is pending
  {
    const h = createRealtimeHarness({
      storage: { apiBaseUrl: 'ws://example.local:5000/ws' }
    });
    h.page._connectSocket();
    h.sockets[0].emitClose();
    assert.equal(h.timers.pendingCount(), 1);

    h.page._closeSocket();
    assert.equal(h.timers.pendingCount(), 0);
  }

  // Case 2: _closeSocket triggers synchronous onClose on active socket -> must NOT schedule reconnect
  {
    const h = createRealtimeHarness({
      storage: { apiBaseUrl: 'ws://example.local:5000/ws' },
      emitCloseOnSocketClose: true
    });
    h.page._connectSocket();
    h.sockets[0].emitOpen();

    h.page._closeSocket();
    assert.equal(h.page.socket, null);
    assert.equal(h.timers.pendingCount(), 0);
  }

  // Case 3: onUnload cancels pending reconnect and ignores late close/error events
  {
    const h = createRealtimeHarness({
      storage: { apiBaseUrl: 'ws://example.local:5000/ws' }
    });
    h.page.onReady();
    h.timers.fireOldest();
    const sock = h.sockets[0];
    sock.emitClose();
    assert.equal(h.timers.pendingCount(), 1);

    h.page.onUnload();
    assert.equal(h.timers.pendingCount(), 0);

    // Late close/error after unload must not schedule any timer or open a socket.
    sock.emitError();
    sock.emitClose();
    assert.equal(h.timers.pendingCount(), 0);
    assert.equal(h.sockets.length, 1);
  }
});

test('_startStreaming proactively reconnects when socket is disconnected', () => {
  const h = createRealtimeHarness({
    storage: { apiBaseUrl: 'ws://example.local:5000/ws' }
  });

  h.page.onReady();
  h.timers.fireOldest();
  assert.equal(h.sockets.length, 1);

  // Drop connection -> socket becomes null and a reconnect timer is pending.
  h.sockets[0].emitClose();
  assert.equal(h.page.socket, null);
  assert.equal(h.timers.pendingCount(), 1);

  // User starts streaming while disconnected -> should immediately reconnect and clear old timer.
  h.page._startStreaming();
  assert.equal(h.sockets.length, 2, '_startStreaming must call _connectSocket() when !this.socket');
  assert.equal(h.page.socket, h.sockets[1]);
  assert.equal(h.timers.pendingCount(), 0, 'pending reconnect timer should be cancelled once reconnecting');
  assert.equal(h.page.data.streaming, true);
});

test('Web/pages/realtime/realtime.wxml binds bindstop="handleCameraStop" on <camera>', () => {
  const wxml = fs.readFileSync(REALTIME_WXML_PATH, 'utf8');
  const cameraMatch = wxml.match(/<camera\b[\s\S]*?>/);
  assert.ok(cameraMatch, 'realtime.wxml must contain a <camera> tag');
  assert.match(cameraMatch[0], /\bbindstop="handleCameraStop"/);
});

test('realtime-socket helper: resolveSocketUrl handles priority and non-string inputs', () => {
  assert.deepEqual(
    resolveSocketUrl({ storedUrl: ' ws://a:5000/ws ', appUrl: 'ws://b:5000/ws' }),
    { url: 'ws://a:5000/ws', source: 'storage' }
  );
  assert.deepEqual(
    resolveSocketUrl({ storedUrl: null, appUrl: ' ws://b:5000/ws ' }),
    { url: 'ws://b:5000/ws', source: 'globalData' }
  );
  assert.deepEqual(
    resolveSocketUrl({ storedUrl: 123, appUrl: '   ' }),
    { url: DEFAULT_WS_URL_PLACEHOLDER, source: 'placeholder' }
  );
});

test('realtime-socket helper: computeReconnectDelayMs caps exponential backoff at 15s', () => {
  assert.deepEqual(
    [0, 1, 2, 3, 4, 5, 10].map(i => computeReconnectDelayMs(i)),
    [1000, 2000, 4000, 8000, 15000, 15000, 15000]
  );
  assert.equal(computeReconnectDelayMs(-3), 1000);
  assert.equal(computeReconnectDelayMs(NaN), 1000);
});

test('realtime-socket helper: createReconnectScheduler deduplicates, cancels stale timers, and resets', () => {
  let staleCallback = null;
  let cleared = 0;
  let fired = 0;

  const scheduler = createReconnectScheduler({
    setTimer(fn) {
      staleCallback = fn;
      return Symbol('timer');
    },
    clearTimer() {
      cleared += 1;
    }
  });

  const first = scheduler.schedule(() => { fired += 1; });
  assert.deepEqual(first, { scheduled: true, delayMs: 1000, attempt: 1 });
  assert.equal(scheduler.isPending(), true);

  // Duplicate schedule while pending is ignored without bumping attempt.
  const dup = scheduler.schedule(() => { fired += 1; });
  assert.deepEqual(dup, { scheduled: false, delayMs: 0, attempt: 1 });

  // Cancel clears timer; even if runtime invokes the stale callback, it is a no-op.
  scheduler.cancel();
  assert.equal(cleared, 1);
  assert.equal(scheduler.isPending(), false);
  assert.equal(scheduler.getAttempt(), 1);
  staleCallback();
  assert.equal(fired, 0);

  // Next schedule continues backoff at 2000ms.
  const second = scheduler.schedule(() => { fired += 1; });
  assert.deepEqual(second, { scheduled: true, delayMs: 2000, attempt: 2 });
  staleCallback();
  assert.equal(fired, 1);
  assert.equal(scheduler.isPending(), false);

  // Reset returns attempt counter to 0.
  scheduler.reset();
  assert.equal(scheduler.getAttempt(), 0);
  const afterReset = scheduler.schedule(() => { fired += 1; });
  assert.deepEqual(afterReset, { scheduled: true, delayMs: 1000, attempt: 1 });
});

test('in-app server config validates URL, persists storage, reconnects, and blocks unconfigured streaming', () => {
  const h = createRealtimeHarness({
    appApiBaseUrl: '',
    storage: {}
  });
  h.page.onReady();
  h.timers.fireOldest();

  // Starting stream when unconfigured opens config panel, shows toast, and does NOT start camera listener.
  h.page._startStreaming();
  assert.equal(h.getListenerCounts().starts, 0);
  assert.equal(h.page.data.showConfigPanel, true);
  assert.equal(h.page.data.needsConfig, true);
  assert.ok(h.toasts.some(t => /配置服务地址/.test(t.title)));
  assert.equal(h.connectUrls.length, 0);

  // Invalid URLs are rejected and do not write storage or connect.
  const invalidUrls = [
    '',
    '   ',
    'http://192.168.1.10:5000/ws',
    'https://example.com/ws',
    'ws://YOUR_SERVER_IP:5000/ws',
    'ws://your_server_ip:5000/ws',
    'ws://192.168.1.10:5000 /ws',
    'ws://',
    'ws://:5000/ws'
  ];
  for (const badUrl of invalidUrls) {
    h.page.handleConfigUrlInput({ detail: { value: badUrl } });
    assert.equal(h.page.saveServerConfig(), false, `must reject invalid URL: ${badUrl}`);
    assert.ok(h.page.data.configError.length > 0);
  }
  assert.equal(h.storage.has('apiBaseUrl'), false);
  assert.equal(h.connectUrls.length, 0);

  // Valid ws:// URL saves to storage and immediately connects.
  h.page.handleConfigUrlInput({ detail: { value: '  ws://192.168.1.88:5000/ws  ' } });
  assert.equal(h.page.saveServerConfig(), true);
  assert.equal(h.storage.get('apiBaseUrl'), 'ws://192.168.1.88:5000/ws');
  assert.equal(h.page.data.needsConfig, false);
  assert.equal(h.page.data.showConfigPanel, false);
  assert.equal(h.page.data.serverUrl, 'ws://192.168.1.88:5000/ws');
  assert.deepEqual(h.connectUrls, ['ws://192.168.1.88:5000/ws']);

  // Updating to wss:// closes previous socket and reconnects to the new URL.
  const firstSocket = h.sockets[0];
  h.page.toggleConfigPanel();
  assert.equal(h.page.data.showConfigPanel, true);
  assert.equal(h.page.data.configUrlInput, 'ws://192.168.1.88:5000/ws');
  h.page.handleConfigUrlInput({ detail: { value: 'wss://mask.example.com/ws' } });
  assert.equal(h.page.saveServerConfig(), true);
  assert.equal(firstSocket.closed, true);
  assert.equal(h.storage.get('apiBaseUrl'), 'wss://mask.example.com/ws');
  assert.deepEqual(h.connectUrls, [
    'ws://192.168.1.88:5000/ws',
    'wss://mask.example.com/ws'
  ]);
});

test('configured apiKey is sent via X-API-Key header and omitted when unset or cleared', () => {
  // 1. Without apiKey, connectSocket does not inject an empty header.
  const h1 = createRealtimeHarness({
    storage: { apiBaseUrl: 'wss://mask.example.com/ws' }
  });
  h1.page._connectSocket();
  assert.equal(h1.connectCalls.length, 1);
  assert.equal(h1.connectCalls[0].url, 'wss://mask.example.com/ws');
  assert.equal(h1.connectCalls[0].header, undefined);

  // 2. Saving a non-empty apiKey attaches X-API-Key header on reconnect.
  h1.page.toggleConfigPanel();
  h1.page.handleConfigUrlInput({ detail: { value: 'wss://mask.example.com/ws' } });
  h1.page.handleConfigApiKeyInput({ detail: { value: '  secret-token-42  ' } });
  assert.equal(h1.page.saveServerConfig(), true);
  assert.equal(h1.storage.get('apiKey'), 'secret-token-42');
  assert.equal(h1.connectCalls.length, 2);
  assert.deepEqual(Object.assign({}, h1.connectCalls[1].header), { 'X-API-Key': 'secret-token-42' });

  // 3. Clearing apiKey removes stored key and stops sending X-API-Key.
  h1.page.toggleConfigPanel();
  h1.page.handleConfigApiKeyInput({ detail: { value: '   ' } });
  assert.equal(h1.page.saveServerConfig(), true);
  assert.equal(h1.storage.has('apiKey'), false);
  assert.equal(h1.connectCalls.length, 3);
  assert.equal(h1.connectCalls[2].header, undefined);
});

test('onHide pauses streaming and closes socket; onShow resumes only when initialized and configured', () => {
  const h = createRealtimeHarness({
    storage: { apiBaseUrl: 'ws://example.local:5000/ws' }
  });

  // Calling onShow before onReady finishes must NOT connect prematurely.
  h.page.onShow();
  assert.equal(h.sockets.length, 0);

  // Complete onReady initialization and start streaming.
  h.page.onReady();
  h.timers.fireOldest();
  assert.equal(h.sockets.length, 1);
  h.sockets[0].emitOpen();
  assert.equal(h.page.data.connected, true);
  h.page._startStreaming();
  assert.equal(h.page.data.streaming, true);
  assert.equal(h.getListenerCounts().starts, 1);

  // onHide stops streaming, closes socket, clears connected flag, and leaves 0 reconnect timers.
  h.page.onHide();
  assert.equal(h.page.data.streaming, false);
  assert.equal(h.getListenerCounts().stops, 1);
  assert.equal(h.sockets[0].closed, true);
  assert.equal(h.page.socket, null);
  assert.equal(h.page.data.connected, false);
  assert.equal(h.timers.pendingCount(), 0);

  // Returning to foreground via onShow reconnects automatically.
  h.page.onShow();
  assert.equal(h.sockets.length, 2);
  h.sockets[1].emitOpen();
  assert.equal(h.page.data.connected, true);

  // _closeSocket alone also synchronizes connected: false.
  h.page._closeSocket();
  assert.equal(h.page.data.connected, false);

  // After onUnload, onShow must NOT reconnect.
  h.page.onUnload();
  h.page.onShow();
  assert.equal(h.sockets.length, 2);
});

test('SocketTask without readyState sends frames after onOpen via _isSocketOpen()', () => {
  const h = createRealtimeHarness({
    storage: { apiBaseUrl: 'ws://example.local:5000/ws' },
    omitReadyState: true
  });
  h.page.onReady();
  h.timers.fireOldest();
  assert.equal(h.sockets.length, 1);
  const sock = h.sockets[0];
  assert.equal(sock.readyState, undefined);

  // Before onOpen, _isSocketOpen() is false.
  assert.equal(h.page._isSocketOpen(), false);

  // Provide minimal encoder canvas stubs to exercise _sendFrame end to end.
  h.page.encoderReady = true;
  h.page.encoderCanvasNode = {
    width: 0,
    height: 0,
    toDataURL() {
      return 'data:image/jpeg;base64,' + 'A'.repeat(120);
    }
  };
  h.page.encoderCtx = {
    createImageData(w, hPx) {
      return { data: new Uint8ClampedArray(w * hPx * 4) };
    },
    putImageData() {}
  };

  const sampleFrame = {
    width: 2,
    height: 2,
    data: new Uint8ClampedArray(16).buffer
  };

  // Before open -> frame is not sent.
  h.page._sendFrame(sampleFrame);
  assert.equal(sock.sentPayloads.length, 0);

  // After onOpen -> _isSocketOpen() is true and _sendFrame sends even when readyState is undefined.
  sock.emitOpen();
  assert.equal(h.page._isSocketOpen(), true);
  h.page._sendFrame(sampleFrame);
  assert.equal(sock.sentPayloads.length, 1);
  const sentMsg = JSON.parse(sock.sentPayloads[0].data);
  assert.equal(sentMsg.type, 'frame');
  assert.match(sentMsg.payload, /^data:image\/jpeg;base64,/);

  // After onClose -> _isSocketOpen() returns false.
  sock.emitClose();
  assert.equal(h.page._isSocketOpen(), false);
});

test('completed-result FPS uses a real 1s arrival window, not inference_time or payload fps', () => {
  const h = createRealtimeHarness({
    storage: { apiBaseUrl: 'ws://example.local:5000/ws' }
  });
  let now = 0;
  h.page._clock = () => now;

  h.page.onReady();
  assert.equal(h.timers.fireOldest(), true, 'readyTimer should fire');
  const sock = h.sockets[0];
  sock.emitOpen();
  const gate = h.page.backpressureGate;
  assert.ok(gate);
  assert.equal(h.page.data.stats.fps, 0);

  function completeAt(at, inferenceTime) {
    now = at;
    assert.equal(gate.tryAcquire(), true);
    sock.emitMessage({
      type: 'result',
      fps: 999,
      inference_time: inferenceTime,
      image_shape: [100, 200],
      detections: []
    });
    assert.equal(gate.snapshot().inFlight, false);
    return h.page.data.stats.fps;
  }

  // Client-side completion counts: every result is one completion, even when
  // the server reports very different per-inference timings (and stale fps).
  assert.equal(completeAt(0, 0.01), 1); // 1 / 0.01 = 100, not client FPS
  assert.equal(completeAt(250, 0.2), 2); // 1 / 0.2 = 5
  assert.equal(completeAt(500, 0.5), 3); // 1 / 0.5 = 2
  // Window is inclusive at both ends: t=0 is exactly 1000ms old at t=1000.
  assert.equal(completeAt(1000, 0.001), 4);
  // At t=1501 the entries at 0, 250 and 500ms have expired.
  assert.equal(completeAt(1501, 0.04), 2);
  // At t=2001 the t=1000 entry is 1001ms old and has expired too.
  assert.equal(completeAt(2001, 0.123), 2);
  assert.equal(completeAt(2250, 0.33), 3);
  // A gap longer than the window drops the count to just this completion.
  assert.equal(completeAt(3502, 0.01), 1);
});

test('error frames preserve FPS, count and boxes; normal empty results still advance FPS', () => {
  const h = createRealtimeHarness({
    storage: { apiBaseUrl: 'ws://example.local:5000/ws' }
  });
  let now = 5000;
  h.page._clock = () => now;

  h.page.onReady();
  assert.equal(h.timers.fireOldest(), true, 'readyTimer should fire');
  const sock = h.sockets[0];
  sock.emitOpen();
  h.page.overlayReady = true;
  const gate = h.page.backpressureGate;
  assert.ok(gate);
  assert.equal(h.page.data.stats.fps, 0);

  // A frame is in flight when the first non-empty result arrives.
  assert.equal(gate.tryAcquire(), true);
  sock.emitMessage({
    type: 'result',
    fps: 12,
    inference_time: 0.05,
    image_shape: [100, 200],
    detections: [
      { bbox: [20, 40, 80, 90], class_name: 'R_mask', confidence: 0.91 },
      { bbox: [100, 50, 160, 90], class_name: 'N_mask', confidence: 0.88 }
    ]
  });

  assert.equal(h.page.data.stats.detectionCount, 2);
  assert.equal(h.page.data.stats.fps, 1);
  assert.equal(gate.snapshot().inFlight, false);
  assert.equal(h.drawCalls.clearRect.length, 1);
  assert.equal(h.drawCalls.strokeRect.length, 2);
  assert.equal(h.drawCalls.fillRect.length, 2);
  assert.equal(h.drawCalls.fillText.length, 2);

  // Another frame is in flight when an error without detections arrives.
  assert.equal(gate.tryAcquire(), true);
  now = 5250;
  const drawCallsBeforeError = JSON.stringify(h.drawCalls);
  sock.emitMessage({ type: 'error', error: 'DETECTION_FAILED', fps: 99, inference_time: 0.001 });

  assert.equal(h.page.data.stats.detectionCount, 2);
  assert.equal(h.page.data.stats.fps, 1);
  assert.equal(JSON.stringify(h.drawCalls), drawCallsBeforeError);
  assert.equal(gate.snapshot().inFlight, false);
  assert.equal(gate.tryAcquire(), true, 'error must release the frame lock');

  // A normal result with no detections must still be allowed to reset the HUD.
  now = 5500;
  sock.emitMessage({
    type: 'result',
    fps: 15,
    inference_time: 0.2,
    image_shape: [100, 200],
    detections: []
  });

  assert.equal(h.page.data.stats.detectionCount, 0);
  assert.equal(h.page.data.stats.fps, 2);
  assert.equal(gate.snapshot().inFlight, false);
  assert.equal(h.drawCalls.clearRect.length, 2);
  assert.equal(h.drawCalls.strokeRect.length, 2);
  assert.equal(h.drawCalls.fillRect.length, 2);
  assert.equal(h.drawCalls.fillText.length, 2);
});

test('_renderDetections keeps the top label inside the canvas when the scaled y1 is below 20', () => {
  const h = createRealtimeHarness();
  h.page.overlayReady = true;

  h.page._renderDetections({
    type: 'result',
    image_shape: [100, 200],
    detections: [
      { bbox: [20, 8, 80, 50], class_name: 'R_mask', confidence: 0.91 }
    ]
  });

  assert.equal(h.drawCalls.strokeRect.length, 1);
  const stroke = h.drawCalls.strokeRect[0];
  assert.equal(stroke[0], 20);
  assert.equal(stroke[1], 8);
  assert.equal(stroke[2], 60);
  assert.equal(stroke[3], 42);

  const background = h.drawCalls.fillRect[0];
  const text = h.drawCalls.fillText[0];
  assert.equal(background[0], 20);
  assert.equal(background[1], 0);
  assert.ok(background[2] > 0);
  assert.equal(background[3], 20);
  assert.equal(text[0], 'R_mask 0.91');
  assert.equal(text[1], 24);
  assert.ok(text[2] >= background[1]);
  assert.ok(text[2] <= background[1] + background[3]);
});

test('_renderDetections leaves the label unchanged when the scaled y1 is at least 20', () => {
  const h = createRealtimeHarness();
  h.page.overlayReady = true;

  h.page._renderDetections({
    type: 'result',
    image_shape: [100, 200],
    detections: [
      { bbox: [30, 40, 90, 80], class_name: 'R_mask', confidence: 0.91 }
    ]
  });

  const stroke = h.drawCalls.strokeRect[0];
  assert.equal(stroke[0], 30);
  assert.equal(stroke[1], 40);
  assert.equal(stroke[2], 60);
  assert.equal(stroke[3], 40);

  const background = h.drawCalls.fillRect[0];
  const text = h.drawCalls.fillText[0];
  assert.equal(background[0], 30);
  assert.equal(background[1], 20);
  assert.ok(background[2] > 0);
  assert.equal(background[3], 20);
  assert.equal(text[0], 'R_mask 0.91');
  assert.equal(text[1], 34);
  assert.equal(text[2], 34);
});

test('malformed messages still release the gate and unknown types never add FPS completions', () => {
  const h = createRealtimeHarness({
    storage: { apiBaseUrl: 'ws://example.local:5000/ws' }
  });
  let now = 0;
  h.page._clock = () => now;
  h.page.onReady();
  h.timers.fireOldest();
  const sock = h.sockets[0];
  sock.emitOpen();
  const gate = h.page.backpressureGate;

  // Establish a non-zero prior FPS so preservation is distinguishable from 0.
  assert.equal(gate.tryAcquire(), true);
  sock.emitMessage({
    type: 'result',
    fps: 3,
    inference_time: 0.01,
    image_shape: [100, 200],
    detections: []
  });
  assert.equal(h.page.data.stats.fps, 1);

  assert.equal(gate.tryAcquire(), true);
  assert.doesNotThrow(() => sock.emitMessage('{not valid json'));
  assert.equal(gate.snapshot().inFlight, false);
  assert.ok(h.warnings.some(message => message.includes('Invalid detection payload')));
  assert.equal(h.page.data.stats.fps, 1);

  assert.equal(gate.tryAcquire(), true);
  now = 250;
  assert.doesNotThrow(() => sock.emitMessage({ type: 'unexpected', fps: 42, inference_time: 0.001 }));
  assert.equal(h.page.data.stats.fps, 1);
  assert.equal(gate.snapshot().inFlight, true, 'only result/error complete and release a frame');
});

test('stopping, socket loss, reconnect and close clear completed-result FPS history', () => {
  function connectedHarness() {
    const h = createRealtimeHarness({
      storage: { apiBaseUrl: 'ws://example.local:5000/ws' }
    });
    let now = 0;
    h.page._clock = () => now;
    h.page.onReady();
    assert.equal(h.timers.fireOldest(), true);
    const sock = h.sockets[0];
    sock.emitOpen();
    const gate = h.page.backpressureGate;
    assert.ok(gate);

    function emitResult(socket, at) {
      now = at;
      assert.equal(gate.tryAcquire(), true);
      socket.emitMessage({
        type: 'result',
        fps: 77,
        inference_time: 0.05,
        image_shape: [100, 200],
        detections: []
      });
      assert.equal(gate.snapshot().inFlight, false);
      return h.page.data.stats.fps;
    }

    return { h, sock, gate, emitResult };
  }

  // Stopping the stream clears the old window even before closing the socket.
  {
    const { h, sock, emitResult } = connectedHarness();
    assert.equal(emitResult(sock, 0), 1);
    assert.equal(emitResult(sock, 100), 2);
    assert.equal(emitResult(sock, 200), 3);

    h.page._stopStreaming();
    assert.equal(h.page.data.stats.fps, 0);
    assert.equal(h.page._completedResultTimestamps.length, 0);
    assert.equal(emitResult(sock, 250), 1, 'old timestamps must not inflate FPS after stop');
  }

  // A disconnect clears immediately and leaves reconnect scheduling intact.
  // Reconnecting starts a fresh window even when the first new result arrives
  // within 1s of the previous session's completions.
  {
    const { h, sock, emitResult } = connectedHarness();
    assert.equal(emitResult(sock, 0), 1);
    assert.equal(emitResult(sock, 100), 2);

    sock.emitClose();
    assert.equal(h.page.data.stats.fps, 0);
    assert.equal(h.page._completedResultTimestamps.length, 0);
    assert.equal(h.page.socket, null);
    assert.deepEqual(h.timers.pendingDelays(), [1000]);

    assert.equal(h.timers.fireOldest(), true, 'reconnect timer should still fire');
    assert.equal(h.sockets.length, 2);
    assert.equal(h.page.data.stats.fps, 0);
    const reconnected = h.sockets[1];
    reconnected.emitOpen();
    assert.equal(h.page.data.connected, true);
    assert.equal(emitResult(reconnected, 150), 1);
    assert.equal(h.timers.pendingCount(), 0);
  }

  // An explicit close (also used by hide/unload) clears the window and FPS.
  {
    const { h, sock, emitResult } = connectedHarness();
    assert.equal(emitResult(sock, 0), 1);
    assert.equal(emitResult(sock, 100), 2);

    h.page._closeSocket();
    assert.equal(h.page.data.stats.fps, 0);
    assert.equal(h.page._completedResultTimestamps.length, 0);
  }
});
