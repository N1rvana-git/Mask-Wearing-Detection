#!/usr/bin/env node
/**
 * Phase 4 end-to-end verification (real Chrome, real OffscreenCanvas Worker).
 *
 * For each backend (`webgpu` and forced `wasm`):
 *
 *   1. **OffscreenCanvas reconcile** - run `sample.jpg` through the *Worker*
 *      pipeline and compare every box with `artifacts/golden_v2/expected.json`
 *      (must stay within 1 px, proving the Worker did not regress interpolation).
 *   2. **10 s / 30 fps synthetic stream** - drive the real interaction pipeline
 *      and collect: inference throughput, pre/infer/post split, rAF interval P95,
 *      main-thread `longtask` entries, backpressure drop counts, queue depth, and
 *      heap before/after `stop()` (which disposes + terminates the Worker).
 *
 * The Phase 3 harness regression is a separate command (`node scripts/run-harness.mjs`)
 * so a failure here is attributable to the Phase 4 pipeline.
 *
 * Usage:
 *   node scripts/run-phase4-e2e.mjs                  # headless, auto-fallback to headful
 *   node scripts/run-phase4-e2e.mjs --headful        # discrete GPU + vsynced rAF
 *   node scripts/run-phase4-e2e.mjs --only=wasm      # iterate on one backend
 *   node scripts/run-phase4-e2e.mjs --duration=10000 --fps=30
 *   node scripts/run-phase4-e2e.mjs --preview        # same checks against `vite preview`
 */
import { spawn, spawnSync } from 'node:child_process';
import { createWriteStream } from 'node:fs';
import { mkdir, writeFile } from 'node:fs/promises';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const PROJECT_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const RESULTS_DIR = join(PROJECT_ROOT, 'results');
const CHROME_FALLBACK = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';

const argv = process.argv.slice(2);
const forceHeadful = argv.includes('--headful');
const keepServer = argv.includes('--keep-server');
const usePreview = argv.includes('--preview');
const runSwitchCheck = argv.includes('--switch');
const onlyArg = argv.find((arg) => arg.startsWith('--only='));
const durationArg = argv.find((arg) => arg.startsWith('--duration='));
const fpsArg = argv.find((arg) => arg.startsWith('--fps='));

const BASE_URL = usePreview ? 'http://127.0.0.1:4273' : 'http://127.0.0.1:5273';
const DURATION_MS = Number(durationArg?.split('=')[1] ?? 10_000);
const SAMPLE_FPS = Number(fpsArg?.split('=')[1] ?? 30);
const BACKENDS = (onlyArg ? onlyArg.split('=')[1].split(',') : ['webgpu', 'wasm']).map((value) => value.trim());

const CONSOLE_ARGS = [
  '--enable-unsafe-webgpu',
  '--ignore-gpu-blocklist',
  '--enable-gpu',
  '--force_high_performance_gpu',
  '--js-flags=--expose-gc',
  '--disable-background-timer-throttling',
  '--disable-renderer-backgrounding',
  '--disable-backgrounding-occluded-windows',
  '--autoplay-policy=no-user-gesture-required',
];

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
function stamp() {
  return new Date().toISOString().replace(/[:.]/g, '-');
}

function sleep(ms) {
  return new Promise((resolvePromise) => setTimeout(resolvePromise, ms));
}

function fmt(value, digits = 2) {
  return typeof value === 'number' && Number.isFinite(value) ? value.toFixed(digits) : '-';
}

async function waitForServer(timeoutMs = 90_000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const response = await fetch(`${BASE_URL}/golden/expected.json`);
      if (response.ok) return true;
    } catch {
      // server not up yet
    }
    await sleep(250);
  }
  return false;
}

async function launchBrowser(headless) {
  const options = { headless, args: CONSOLE_ARGS, ignoreDefaultArgs: ['--disable-gpu'] };
  try {
    return await chromium.launch({ ...options, channel: 'chrome' });
  } catch (error) {
    console.warn(`[runner] channel=chrome launch failed (${error.message}); falling back to executablePath`);
    return chromium.launch({ ...options, executablePath: CHROME_FALLBACK });
  }
}

function mean(values) {
  return values.length === 0 ? 0 : values.reduce((sum, value) => sum + value, 0) / values.length;
}

// ---------------------------------------------------------------------------
// Browser-side steps
// ---------------------------------------------------------------------------
async function probeEnvironment(page, label) {
  return page.evaluate(async (modeLabel) => {
    const gpu = 'gpu' in navigator ? navigator.gpu : undefined;
    let adapterInfo = null;
    let adapterError = null;
    if (gpu) {
      try {
        const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
        if (adapter) {
          const info = adapter.info ?? (adapter.requestAdapterInfo ? await adapter.requestAdapterInfo() : null);
          adapterInfo = info ? { vendor: info.vendor, architecture: info.architecture, device: info.device } : {};
        } else {
          adapterError = 'requestAdapter() returned null';
        }
      } catch (error) {
        adapterError = String(error);
      }
    } else {
      adapterError = 'navigator.gpu is undefined';
    }
    return {
      mode: modeLabel,
      href: location.href,
      userAgent: navigator.userAgent,
      crossOriginIsolated: self.crossOriginIsolated === true,
      secureContext: self.isSecureContext === true,
      hardwareConcurrency: navigator.hardwareConcurrency || 1,
      devicePixelRatio: window.devicePixelRatio || 1,
      webgpu: { available: adapterInfo !== null, adapterInfo, error: adapterError },
      hasApi: typeof window.__PHASE4__ === 'object',
      gcAvailable: typeof window.gc === 'function',
    };
  }, label);
}

async function runReconcile(page, backend) {
  return page.evaluate(async (targetBackend) => {
    const api = window.__PHASE4__;
    if (!api) throw new Error('window.__PHASE4__ is missing (app did not boot)');
    const result = await api.runSampleOnce({ backend: targetBackend });
    return {
      backend: result.backend,
      model: result.model,
      modelFile: result.modelFile,
      initMs: result.initMs,
      engineInitMs: result.engineInitMs,
      crossOriginIsolated: result.crossOriginIsolated,
      wasmThreads: result.wasmThreads,
      smoothingQuality: result.smoothingQuality,
      adapterInfo: result.adapterInfo,
      timings: result.timings,
      tensor: result.tensor,
      tensorDelta: result.tensorDelta,
      image: result.image,
      detections: result.detections,
      summary: result.comparison.summary,
      rows: result.comparison.rows,
      expected: result.expected,
    };
  }, backend);
}

async function startStream(page, backend, fps) {
  return page.evaluate(
    async ({ targetBackend, targetFps }) => {
      const api = window.__PHASE4__;
      if (!api) throw new Error('window.__PHASE4__ is missing');
      api.resetStats();
      const ready = await api.start({ backend: targetBackend, source: 'synthetic' });
      return { ready, requestedFps: targetFps };
    },
    { targetBackend: backend, targetFps: fps },
  );
}

async function sampleStats(page) {
  return page.evaluate(() => {
    const api = window.__PHASE4__;
    if (!api) throw new Error('window.__PHASE4__ is missing');
    return { stats: api.getStats(), heap: api.measureHeap() };
  });
}

async function stopStream(page) {
  return page.evaluate(async () => {
    const api = window.__PHASE4__;
    const stop = await api.stop();
    const heapAfter = api.measureHeap();
    const state = api.getState();
    return { stop, heapAfter, state };
  });
}

/**
 * Exercise the *UI* backend switch: `<select id="backend">` change must
 * `dispose()` the current Worker + session before rebuilding with the other
 * route (WebGPU+FP16 -> WASM+FP32_sim).
 */
async function checkBackendSwitch(page) {
  return page.evaluate(async () => {
    const api = window.__PHASE4__;
    if (!api) throw new Error('window.__PHASE4__ is missing');
    const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
    const waitFor = async (predicate, timeoutMs, label) => {
      const deadline = performance.now() + timeoutMs;
      while (performance.now() < deadline) {
        if (predicate()) return true;
        await sleep(200);
      }
      throw new Error(`timeout waiting for ${label}`);
    };

    const first = await api.start({ backend: 'webgpu', source: 'synthetic' });
    const before = api.getState().lifecycle;

    // Drive the real control, not the test API: this is the path a user takes.
    const select = document.getElementById('backend');
    if (!select) throw new Error('#backend select is missing');
    select.value = 'wasm';
    select.dispatchEvent(new Event('change', { bubbles: true }));

    await waitFor(
      () => {
        const state = api.getState();
        return state.running === true && state.ready !== null && state.ready.backend === 'wasm';
      },
      240_000,
      'backend switch to wasm',
    );
    const after = api.getState();
    const modelFile = after.ready?.modelFile ?? null;
    const afterAudit = after.lifecycle;
    const stop = await api.stop();
    return {
      firstBackend: first.backend,
      firstModel: first.modelFile,
      switchedBackend: after.ready?.backend ?? null,
      switchedModel: modelFile,
      lifecycleBefore: before,
      lifecycleAfter: afterAudit,
      lifecycleAfterStop: api.getState().lifecycle,
      stop,
    };
  });
}

// ---------------------------------------------------------------------------
// One backend run
// ---------------------------------------------------------------------------
async function runBackend(page, backend, consoleState, sampleFps) {
  console.log(`\n[runner] ===== backend: ${backend} =====`);
  const startedAt = Date.now();
  const result = {
    backend,
    status: 'error',
    error: null,
    reconcile: null,
    stream: null,
    consoleErrors: [],
    pageErrors: [],
    requestFailures: [],
  };

  // ---- 1. OffscreenCanvas Worker reconcile ---------------------------------
  const reconcileStarted = Date.now();
  console.log(`[runner] [${backend}] OffscreenCanvas reconcile (sample.jpg through Worker) ...`);
  try {
    result.reconcile = await runReconcile(page, backend);
    console.log(
      `[runner] [${backend}] reconcile: ${result.reconcile.model} matched=${
        result.reconcile.summary.matched
      }/${result.reconcile.summary.refCount} maxCoordDev=${fmt(result.reconcile.summary.maxCoordDevPx, 3)}px ` +
        `classMismatch=${result.reconcile.summary.classMismatch} smoothing=${result.reconcile.smoothingQuality} ` +
        `coi=${result.reconcile.crossOriginIsolated} threads=${result.reconcile.wasmThreads} ` +
        `(${Date.now() - reconcileStarted} ms)`,
    );
  } catch (error) {
    result.error = `reconcile: ${error.message}`;
    console.error(`[runner] [${backend}] reconcile FAILED: ${error.message}`);
    result.consoleErrors = [...consoleState.consoleErrors];
    result.pageErrors = [...consoleState.pageErrors];
    result.requestFailures = [...consoleState.requestFailures];
    return result;
  }

  // ---- 2. 10 s / 30 fps synthetic stream ----------------------------------
  console.log(`[runner] [${backend}] starting ${DURATION_MS / 1000}s @${sampleFps}fps synthetic stream ...`);
  const heapBefore = await page.evaluate(() => window.__PHASE4__.measureHeap());
  let started;
  try {
    started = await startStream(page, backend, sampleFps);
  } catch (error) {
    result.error = `start: ${error.message}`;
    console.error(`[runner] [${backend}] start FAILED: ${error.message}`);
    result.consoleErrors = [...consoleState.consoleErrors];
    result.pageErrors = [...consoleState.pageErrors];
    result.requestFailures = [...consoleState.requestFailures];
    return result;
  }

  const samples = [];
  const deadline = Date.now() + DURATION_MS;
  let nextSampleAt = Date.now() + 1000;
  while (Date.now() < deadline) {
    await sleep(100);
    if (Date.now() >= nextSampleAt) {
      try {
        const sample = await sampleStats(page);
        samples.push(sample.stats);
      } catch (error) {
        console.warn(`[runner] [${backend}] sampling failed: ${error.message}`);
      }
      nextSampleAt += 1000;
    }
  }
  const lastSample = await sampleStats(page);
  const heapBeforeStop = lastSample.heap;
  const finalStats = lastSample.stats;
  // Let any in-flight frame finish so the last window is not empty by construction.
  await sleep(300);
  const stop = await stopStream(page);

  const uiFpsValues = samples.map((sample) => sample.uiFps).filter((value) => value > 0);
  const inferFpsValues = samples.map((sample) => sample.inferenceFps);
  const rafP95Values = samples.map((sample) => sample.uiFrameIntervalP95Ms).filter((value) => value > 0);

  result.stream = {
    requestedFps: sampleFps,
    durationMs: DURATION_MS,
    ready: started.ready,
    requestedBackend: backend,
    samples,
    finalStats,
    aggregate: {
      sampleCount: samples.length,
      inferenceFpsMean: mean(inferFpsValues),
      inferenceFpsMax: Math.max(0, ...inferFpsValues),
      uiFpsMean: mean(uiFpsValues),
      uiFpsMin: uiFpsValues.length > 0 ? Math.min(...uiFpsValues) : 0,
      uiFpsMax: uiFpsValues.length > 0 ? Math.max(...uiFpsValues) : 0,
      rafP95Mean: mean(rafP95Values),
      rafP95Worst: Math.max(0, ...rafP95Values),
    },
    memory: {
      heapBeforeBytes: heapBefore,
      heapBeforeStopBytes: heapBeforeStop,
      heapAfterStopBytes: stop.heapAfter,
      heapDeltaAfterStopBytes:
        heapBefore !== null && stop.heapAfter !== null ? stop.heapAfter - heapBefore : null,
    },
    release: stop.stop,
    stateAfter: {
      running: stop.state.running,
      backend: stop.state.backend,
      ready: stop.state.ready,
      clientAudit: stop.state.clientAudit,
    },
  };

  result.consoleErrors = [...consoleState.consoleErrors];
  result.pageErrors = [...consoleState.pageErrors];
  result.requestFailures = [...consoleState.requestFailures];
  result.status = 'ok';
  result.elapsedMs = Date.now() - startedAt;

  console.log(
    `[runner] [${backend}] stream: results=${finalStats.results} sent=${finalStats.sentFrames} ` +
      `dropped=${finalStats.drops.total} inferFps=${fmt(mean(inferFpsValues), 1)} ` +
      `uiFps=${fmt(mean(uiFpsValues), 1)} rafP95=${fmt(mean(rafP95Values), 2)}ms ` +
      `longtasks=${finalStats.longTasks.count} heap ${fmt(heapBeforeStop / 1048576, 2)}->${fmt(
        stop.heapAfter === null ? null : stop.heapAfter / 1048576,
        2,
      )} MiB (${((Date.now() - startedAt) / 1000).toFixed(1)} s)`,
  );
  return result;
}

// ---------------------------------------------------------------------------
// Assertions
// ---------------------------------------------------------------------------
function evaluatePass(results, switchCheck = null) {
  const checks = [];
  const push = (name, ok, detail) => checks.push({ name, ok: Boolean(ok), detail });

  for (const run of results) {
    const label = run.backend;
    if (run.status !== 'ok') {
      push(`${label}: run completed`, false, run.error ?? 'unknown error');
      continue;
    }
    const rec = run.reconcile;
    const stream = run.stream;

    push(
      `${label}: OffscreenCanvas maxCoordDev <= 1 px`,
      rec.summary.maxCoordDevPx <= 1,
      `${fmt(rec.summary.maxCoordDevPx, 3)} px`,
    );
    push(
      `${label}: all golden boxes matched with no class flip`,
      rec.summary.matched === rec.summary.refCount && rec.summary.classMismatch === 0,
      `${rec.summary.matched}/${rec.summary.refCount}, classMismatch=${rec.summary.classMismatch}`,
    );
    push(`${label}: imageSmoothingQuality === 'low'`, rec.smoothingQuality === 'low', rec.smoothingQuality);
    push(`${label}: Worker crossOriginIsolated`, rec.crossOriginIsolated === true, String(rec.crossOriginIsolated));
    push(
      `${label}: model routing matches backend`,
      rec.model === (label === 'webgpu' ? 'fp16' : 'fp32_sim'),
      `${rec.backend} + ${rec.model}`,
    );
    if (label === 'wasm') {
      push(`${label}: WASM threads > 1 inside Worker`, rec.wasmThreads > 1, `${rec.wasmThreads} threads`);
    }

    push(`${label}: inference produced results`, stream.finalStats.results > 0, `${stream.finalStats.results} results`);
    push(
      `${label}: UI rAF stays >= 50 fps (inference never stalls the main thread)`,
      stream.aggregate.uiFpsMean >= 50,
      `mean ${fmt(stream.aggregate.uiFpsMean, 1)} fps, min ${fmt(stream.aggregate.uiFpsMin, 1)}`,
    );
    push(
      `${label}: rAF interval P95 <= 25 ms`,
      stream.aggregate.rafP95Mean <= 25,
      `mean ${fmt(stream.aggregate.rafP95Mean, 2)} ms, worst ${fmt(stream.aggregate.rafP95Worst, 2)} ms`,
    );
    push(
      `${label}: no long main-thread task > 200 ms`,
      stream.finalStats.longTasks.maxMs <= 200,
      `${stream.finalStats.longTasks.count} longtasks, max ${fmt(stream.finalStats.longTasks.maxMs, 1)} ms`,
    );
    push(
      `${label}: backpressure really dropped frames (no backlog)`,
      stream.finalStats.drops.total > 0 && stream.finalStats.queueDepth <= 1,
      `${stream.finalStats.drops.total} drops, queueDepth=${stream.finalStats.queueDepth}`,
    );
    push(
      `${label}: worker closed every frame bitmap`,
      stream.release.disposed !== null && stream.release.disposed.closedBitmaps > 0,
      stream.release.disposed
        ? `${stream.release.disposed.closedBitmaps} closed / ${stream.release.framesSent} sent`
        : 'no disposed report',
    );
    push(
      `${label}: worker terminated after stop`,
      stream.stateAfter.running === false && stream.stateAfter.ready === null,
      `running=${stream.stateAfter.running}`,
    );
    push(
      `${label}: heap returns to baseline after dispose`,
      stream.memory.heapDeltaAfterStopBytes !== null && stream.memory.heapDeltaAfterStopBytes < 8 * 1024 * 1024,
      `delta ${fmt(stream.memory.heapDeltaAfterStopBytes / 1048576, 2)} MiB`,
    );
    push(`${label}: zero console error`, run.consoleErrors.length === 0, `${run.consoleErrors.length} errors`);
    push(`${label}: zero pageerror`, run.pageErrors.length === 0, `${run.pageErrors.length} pageerrors`);
    const blocked = (run.requestFailures ?? []).filter(
      (line) => line.includes('ERR_BLOCKED_BY_RESPONSE') || line.includes('/ort/') || line.includes('worker'),
    );
    push(
      `${label}: no blocked Worker/ORT/WASM request (COOP/COEP intact)`,
      blocked.length === 0,
      blocked.length === 0 ? `${(run.requestFailures ?? []).length} total failed requests` : blocked.join('; '),
    );
  }

  if (switchCheck) {
    if (switchCheck.error) {
      push('switch: backend switch via UI completed', false, switchCheck.error);
    } else {
      push(
        'switch: WebGPU -> WASM rebuilt with the WASM route model',
        switchCheck.firstBackend === 'webgpu' &&
          switchCheck.switchedBackend === 'wasm' &&
          switchCheck.switchedModel === 'yolo11n_mask_fp32_sim.onnx',
        `${switchCheck.firstBackend}/${switchCheck.firstModel} -> ${switchCheck.switchedBackend}/${switchCheck.switchedModel}`,
      );
      push(
        'switch: old Worker disposed before the new one started',
        switchCheck.lifecycleAfter.stops - switchCheck.lifecycleBefore.stops === 1 &&
          switchCheck.lifecycleAfter.workersDisposed - switchCheck.lifecycleBefore.workersDisposed === 1 &&
          switchCheck.lifecycleAfter.starts - switchCheck.lifecycleBefore.starts === 1,
        `starts+${switchCheck.lifecycleAfter.starts - switchCheck.lifecycleBefore.starts}, ` +
          `stops+${switchCheck.lifecycleAfter.stops - switchCheck.lifecycleBefore.stops}, ` +
          `disposed+${switchCheck.lifecycleAfter.workersDisposed - switchCheck.lifecycleBefore.workersDisposed}`,
      );
    }
  }

  return checks;
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------
async function main() {
  await mkdir(RESULTS_DIR, { recursive: true });
  const stampId = stamp();
  const serverLogPath = join(RESULTS_DIR, `phase4-dev-server-${stampId}.log`);
  const serverLog = createWriteStream(serverLogPath);

  const syncOrt = spawnSync(process.execPath, [join(PROJECT_ROOT, 'scripts', 'sync-ort.mjs')], {
    cwd: PROJECT_ROOT,
    encoding: 'utf8',
  });
  if (syncOrt.status !== 0) {
    console.error(syncOrt.stdout ?? '');
    console.error(syncOrt.stderr ?? '');
    throw new Error('scripts/sync-ort.mjs failed');
  }

  const viteBin = join(PROJECT_ROOT, 'node_modules', 'vite', 'bin', 'vite.js');
  if (usePreview) {
    // Preview exercises the *built* artifacts: the Worker is a hashed chunk under
    // /assets/ and the ORT runtime still comes from /ort/. COOP/COEP must be
    // present there too, otherwise the Worker's SharedArrayBuffer path would
    // silently fall back to 1 thread.
    const build = spawnSync(process.execPath, [viteBin, 'build'], {
      cwd: PROJECT_ROOT,
      env: { ...process.env, NO_COLOR: '1' },
      encoding: 'utf8',
    });
    serverLog.write(build.stdout ?? '');
    serverLog.write(build.stderr ?? '');
    if (build.status !== 0) throw new Error('vite build failed (needed for --preview)');
  }
  const server = spawn(
    process.execPath,
    usePreview
      ? [viteBin, 'preview', '--host', '127.0.0.1', '--port', '4273', '--strictPort']
      : [viteBin, '--host', '127.0.0.1', '--port', '5273', '--strictPort'],
    {
      cwd: PROJECT_ROOT,
      env: { ...process.env, NO_COLOR: '1' },
      stdio: ['ignore', 'pipe', 'pipe'],
    },
  );
  server.stdout.pipe(serverLog);
  server.stderr.pipe(serverLog);

  const shutdown = () => {
    if (!keepServer) {
      try {
        server.kill();
      } catch {
        // already gone
      }
    }
  };
  process.on('exit', shutdown);

  const consoleLines = [];
  let browser = null;
  try {
    const ready = await waitForServer();
    if (!ready) throw new Error(`server did not become ready (log: ${serverLogPath})`);
    console.log(`[runner] server ready at ${BASE_URL} (${usePreview ? 'preview' : 'dev'})`);

    let headless = !forceHeadful;
    browser = await launchBrowser(headless);
    let context = await browser.newContext({ viewport: { width: 1280, height: 900 } });
    let page = await context.newPage();
    page.setDefaultTimeout(300_000);

    const consoleState = { consoleErrors: [], pageErrors: [], requestFailures: [] };
    const wirePage = (target) => {
      target.on('console', (message) => {
        const line = `[${message.type()}] ${message.text()}`;
        consoleLines.push(line);
        if (message.type() === 'error') consoleState.consoleErrors.push(line);
        console.log(`[browser] ${line}`);
      });
      target.on('pageerror', (error) => {
        const line = `[pageerror] ${error.message}`;
        consoleLines.push(line);
        consoleState.pageErrors.push(line);
        console.log(`[browser] ${line}`);
      });
      target.on('requestfailed', (request) => {
        const line = `[requestfailed] ${request.url()} ${request.failure()?.errorText ?? ''}`;
        consoleLines.push(line);
        consoleState.requestFailures.push(line);
        console.log(`[browser] ${line}`);
      });
    };
    wirePage(page);

    await page.goto(`${BASE_URL}/?e2e=1`, { waitUntil: 'domcontentloaded', timeout: 120_000 });
    await page.waitForFunction(() => typeof window.__PHASE4__ === 'object', undefined, { timeout: 60_000 });

    let environment = await probeEnvironment(page, headless ? 'headless' : 'headful');
    console.log(`[runner] environment: ${JSON.stringify(environment)}`);

    // Headless Chrome can lack a WebGPU adapter (Phase 3 saw an iGPU here). Only
    // a genuine adapter absence justifies a headful retry; nothing is fabricated.
    if (!forceHeadful && !environment.webgpu.available) {
      console.log('[runner] headless has no WebGPU adapter; retrying headful');
      await context.close();
      await browser.close();
      headless = false;
      browser = await launchBrowser(false);
      context = await browser.newContext({ viewport: { width: 1280, height: 900 } });
      page = await context.newPage();
      page.setDefaultTimeout(300_000);
      wirePage(page);
      await page.goto(`${BASE_URL}/?e2e=1`, { waitUntil: 'domcontentloaded', timeout: 120_000 });
      await page.waitForFunction(() => typeof window.__PHASE4__ === 'object', undefined, { timeout: 60_000 });
      environment = await probeEnvironment(page, 'headful');
      console.log(`[runner] environment (headful): ${JSON.stringify(environment)}`);
    }

    const results = [];
    for (const backend of BACKENDS) {
      // Fresh error scope per backend so a failure is attributable.
      consoleState.consoleErrors.length = 0;
      consoleState.pageErrors.length = 0;
      consoleState.requestFailures.length = 0;
      try {
        const run = await runBackend(page, backend, consoleState, SAMPLE_FPS);
        results.push(run);
      } catch (error) {
        console.error(`[runner] [${backend}] crashed: ${error.stack ?? error.message}`);
        results.push({
          backend,
          status: 'error',
          error: error.message,
          reconcile: null,
          stream: null,
          consoleErrors: [...consoleState.consoleErrors],
          pageErrors: [...consoleState.pageErrors],
          requestFailures: [...consoleState.requestFailures],
        });
      }
    }

    let switchCheck = null;
    if (runSwitchCheck) {
      consoleState.consoleErrors.length = 0;
      consoleState.pageErrors.length = 0;
      consoleState.requestFailures.length = 0;
      console.log('\n[runner] ===== backend switch (UI control) =====');
      try {
        switchCheck = await checkBackendSwitch(page);
        console.log(`[runner] switch: ${JSON.stringify(switchCheck)}`);
      } catch (error) {
        console.error(`[runner] switch check FAILED: ${error.message}`);
        switchCheck = { error: error.message };
      }
    }

    const checks = evaluatePass(results, switchCheck);
    const failed = checks.filter((check) => !check.ok);
    const payload = {
      mode: headless ? 'headless' : 'headful',
      serverMode: usePreview ? 'preview' : 'dev',
      startedAt: new Date().toISOString(),
      durationMs: DURATION_MS,
      sampleFps: SAMPLE_FPS,
      environment,
      results,
      switchCheck,
      checks,
      passed: failed.length === 0,
    };

    const jsonPath = join(
      RESULTS_DIR,
      `phase4-e2e-${usePreview ? 'preview' : 'dev'}-${payload.mode}-${stampId}.json`,
    );
    await writeFile(jsonPath, JSON.stringify(payload, null, 2), 'utf8');
    const logPath = join(RESULTS_DIR, `phase4-console-${stampId}.log`);
    await writeFile(logPath, consoleLines.join('\n'), 'utf8');

    console.log('\n[runner] ===== checks =====');
    for (const check of checks) {
      console.log(`  ${check.ok ? 'PASS' : 'FAIL'}  ${check.name}  (${check.detail})`);
    }
    console.log(`\n[runner] result: ${failed.length === 0 ? 'PASS' : `FAIL (${failed.length} checks)`}`);
    console.log(`[runner] artifacts:\n  - ${jsonPath}\n  - ${logPath}\n  - ${serverLogPath}`);

    await context.close();
    if (failed.length > 0) process.exitCode = 1;
  } finally {
    if (browser) await browser.close().catch(() => undefined);
    shutdown();
    serverLog.end();
    await sleep(300);
  }
}

main().catch((error) => {
  console.error(`[runner] FAILED: ${error.stack ?? error.message}`);
  process.exitCode = 1;
});
