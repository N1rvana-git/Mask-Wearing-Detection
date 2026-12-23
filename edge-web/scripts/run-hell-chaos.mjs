#!/usr/bin/env node
/**
 * Hell-mode chaos suite (levels 1-5), real Chrome + real Worker + real ORT.
 *
 * Level 1  start/stop/switch storm, interrupting cold starts every 40-250 ms
 * Level 2  poisoned Cache API + aborted model download self-healing
 * Level 3  malformed frame / dynamic-resolution storm, then golden-face recovery
 * Level 4  60-90 s endurance with a 10 s page freeze and heap-slope check
 * Level 5  WebGPU cliff: requestAdapter null / throw / device failure -> WASM fp32
 *
 * Usage:
 *   node scripts/run-hell-chaos.mjs
 *   node scripts/run-hell-chaos.mjs --only=1,2,5
 *   node scripts/run-hell-chaos.mjs --headful
 *
 * Level 6 lives in scripts/hell_backend_chaos.py (run it separately; the report
 * records both raw JSON files).
 */
import { spawn, spawnSync } from 'node:child_process';
import { createWriteStream } from 'node:fs';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const PROJECT_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const REPO_ROOT = resolve(PROJECT_ROOT, '..');
const RESULTS_DIR = join(PROJECT_ROOT, 'results');
const CHROME_FALLBACK = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const BASE_URL = 'http://127.0.0.1:5273';

const argv = process.argv.slice(2);
const headful = argv.includes('--headful');
const onlyArg = argv.find((arg) => arg.startsWith('--only='));
const ONLY = new Set(
  (onlyArg ? onlyArg.split('=')[1] : '1,2,3,4,5')
    .split(',')
    .map((value) => Number.parseInt(value.trim(), 10))
    .filter((value) => Number.isFinite(value)),
);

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

function stamp() {
  return new Date().toISOString().replace(/[:.]/g, '-');
}
function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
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

async function launchBrowser() {
  const options = { headless: !headful, args: CONSOLE_ARGS, ignoreDefaultArgs: ['--disable-gpu'] };
  try {
    return await chromium.launch({ ...options, channel: 'chrome' });
  } catch (error) {
    console.warn(`[chaos] channel=chrome failed (${error.message}); falling back to executablePath`);
    return chromium.launch({ ...options, executablePath: CHROME_FALLBACK });
  }
}

function makeConsoleState() {
  return { consoleErrors: [], pageErrors: [], requestFailures: [] };
}

function wirePage(page, state) {
  page.on('console', (message) => {
    const line = `[${message.type()}] ${message.text()}`;
    if (message.type() === 'error') {
      state.consoleErrors.push(line);
      console.log(`[chaos][browser][error] ${message.text()}`);
    }
  });
  page.on('pageerror', (error) => {
    state.pageErrors.push(error.stack ?? error.message);
    console.log(`[chaos][pageerror] ${error.stack ?? error.message}`);
  });
  page.on('requestfailed', (request) => {
    const failure = request.failure()?.errorText ?? '';
    state.requestFailures.push(`${request.url()} ${failure}`);
    console.log(`[chaos][requestfailed] ${request.url()} ${failure}`);
  });
}

async function createPage(browser) {
  const context = await browser.newContext({
    viewport: { width: 1280, height: 900 },
    deviceScaleFactor: 1,
  });
  await context.addInitScript(() => {
    window.__CHAOS__ = { unhandled: [], windowErrors: [] };
    window.addEventListener('unhandledrejection', (event) => {
      const reason = event.reason;
      window.__CHAOS__.unhandled.push(
        reason && reason.stack ? String(reason.stack) : String(reason),
      );
    });
    window.addEventListener('error', (event) => {
      window.__CHAOS__.windowErrors.push(String(event.message || event.error || 'window error'));
    });
  });
  const page = await context.newPage();
  page.setDefaultTimeout(300_000);
  const state = makeConsoleState();
  wirePage(page, state);
  await page.goto(`${BASE_URL}/?e2e=1`, { waitUntil: 'domcontentloaded', timeout: 120_000 });
  await page.waitForFunction(() => typeof window.__PHASE4__ === 'object', undefined, { timeout: 60_000 });
  return { context, page, state };
}

function checksFor(name, checks) {
  return checks.map(([label, ok, detail]) => ({ name: label, ok: Boolean(ok), detail: String(detail) }));
}

function printLevel(level) {
  console.log(`\n[chaos] ===== level ${level.level}: ${level.title} =====`);
  for (const check of level.checks) {
    console.log(`  ${check.ok ? 'PASS' : 'FAIL'}  ${level.level}.${check.name}  ${check.detail}`);
  }
  console.log(`[chaos] level ${level.level}: ${level.passed ? 'PASS' : 'FAIL'}`);
}

// ---------------------------------------------------------------------------
// Level 1: click/stop/interrupt storm
// ---------------------------------------------------------------------------
async function level1(browser) {
  const { context, page, state } = await createPage(browser);
  try {
    const result = await page.evaluate(async ({ rounds, cap }) => {
      const api = window.__PHASE4__;
      if (!api) throw new Error('__PHASE4__ missing');
      const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
      let hasGpu = false;
      try {
        hasGpu = Boolean(navigator.gpu && (await navigator.gpu.requestAdapter()));
      } catch {
        hasGpu = false;
      }
      const backends = hasGpu ? ['wasm', 'webgpu', 'wasm', 'auto'] : ['wasm', 'auto'];
      const destroyed = [];
      const startFailures = [];
      const stopInfos = [];
      let framesSent = 0;
      let closedBitmaps = 0;
      let results = 0;
      const heapBefore = api.measureHeap();

      for (let round = 0; round < rounds; round += 1) {
        const firstBackend = backends[round % backends.length];
        const secondBackend = backends[(round + 1) % backends.length];
        const first = api
          .start({ backend: firstBackend, source: 'synthetic' })
          .then((ready) => ({ ok: true, ready }))
          .catch((error) => ({ ok: false, error: String(error) }));

        await sleep(40 + Math.floor(Math.random() * (cap - 40 + 1)));

        const stopStart = performance.now();
        const stop = await api.stop();
        destroyed.push(performance.now() - stopStart);
        stopInfos.push(stop);
        const firstOutcome = await first;
        if (!firstOutcome.ok) startFailures.push(firstOutcome.error);

        const secondStart = performance.now();
        const ready = await api.start({ backend: secondBackend, source: 'synthetic' });
        if (performance.now() - secondStart > 30_000) {
          throw new Error(`round ${round} start exceeded 30 s`);
        }
        if (!ready || ready.type !== 'ready') throw new Error(`round ${round} did not become ready`);
        // Let real frames flow through the Worker, then tear it down.
        await sleep(180);
        const secondStopStart = performance.now();
        const secondStop = await api.stop();
        destroyed.push(performance.now() - secondStopStart);
        stopInfos.push(secondStop);
        if (secondStop.disposed) {
          closedBitmaps += secondStop.disposed.closedBitmaps;
          framesSent += secondStop.framesSent;
          results += secondStop.results;
        }
      }

      // One final stop is idempotent and must not leave a disabled button.
      await api.stop();
      await sleep(300);
      const heapAfter = api.measureHeap();
      const state = api.getState();
      const startButton = document.getElementById('btn-start');
      const stopButton = document.getElementById('btn-stop');
      const backendSelect = document.getElementById('backend');
      const sourceButtons = ['btn-camera', 'btn-synthetic', 'btn-sample', 'btn-image', 'btn-video'].map(
        (id) => {
          const button = document.getElementById(id);
          return { id, disabled: button ? button.disabled : null };
        },
      );

      return {
        rounds,
        gpuAvailable: hasGpu,
        destroyed,
        stopInfos: stopInfos.map((info) => ({
          hasDisposed: info.disposed !== null,
          closedBitmaps: info.disposed?.closedBitmaps ?? null,
          framesSent: info.framesSent,
          results: info.results,
          droppedFrames: info.droppedFrames,
        })),
        framesSent,
        closedBitmaps,
        results,
        startFailures,
        heapBefore,
        heapAfter,
        heapDelta: heapBefore === null || heapAfter === null ? null : heapAfter - heapBefore,
        unhandled: [...window.__CHAOS__.unhandled],
        windowErrors: [...window.__CHAOS__.windowErrors],
        buttons: {
          startDisabled: startButton?.disabled ?? null,
          stopDisabled: stopButton?.disabled ?? null,
          backendDisabled: backendSelect?.disabled ?? null,
          sources: sourceButtons,
        },
        state: {
          running: state.running,
          busy: state.busy,
          backend: state.backend,
          lifecycle: state.lifecycle,
        },
      };
    }, { rounds: 25, cap: 250 });

    const unexpectedStartFailures = result.startFailures.filter(
      (message) =>
        !/(terminated|disposed|取消|canceled|cancelled|worker error|init aborted|interrupted)/i.test(message),
    );
    const maxDestroyMs = Math.max(0, ...result.destroyed);
    const checks = checksFor('level1', [
      ['25 rounds completed', result.rounds === 25, JSON.stringify(result.rounds)],
      ['0 unhandled rejections', result.unhandled.length === 0, JSON.stringify(result.unhandled.slice(0, 3))],
      ['0 window errors', result.windowErrors.length === 0, JSON.stringify(result.windowErrors.slice(0, 3))],
      ['0 page errors', state.pageErrors.length === 0, JSON.stringify(state.pageErrors.slice(0, 3))],
      ['all teardowns < 4000 ms', maxDestroyMs < 4000, `max=${fmt(maxDestroyMs)} ms`],
      ['closedBitmaps === framesSent', result.closedBitmaps === result.framesSent, `${result.closedBitmaps} === ${result.framesSent}`],
      ['no permanent disabled buttons', result.buttons.startDisabled === false && result.buttons.stopDisabled === true && result.buttons.backendDisabled === false && result.buttons.sources.every((button) => !button.disabled), JSON.stringify(result.buttons)],
      ['heap regression < 64 MiB', result.heapDelta === null || result.heapDelta < 64 * 1024 * 1024, `${fmt((result.heapDelta ?? 0) / 1048576)} MiB`],
      ['start failures are all cancellation-shaped', unexpectedStartFailures.length === 0, JSON.stringify(unexpectedStartFailures.slice(0, 3))],
      ['final state idle', result.state.running === false && result.state.busy === false, JSON.stringify(result.state)],
    ]);
    return {
      level: 1,
      title: '狂点与中断重入地狱',
      passed: checks.every((check) => check.ok),
      checks,
      data: result,
      console: state,
    };
  } finally {
    await context.close();
  }
}

// ---------------------------------------------------------------------------
// Level 2: cache poisoning + abort recovery
// ---------------------------------------------------------------------------
async function level2(browser, expected) {
  const { context, page, state } = await createPage(browser);
  const routePattern = '**/models/yolo11n_mask_fp32_sim.onnx';
  try {
    const poisoned = await page.evaluate(async ({ sha }) => {
      const url = new URL(
        `/__mask-edge-model-cache__/${encodeURIComponent('yolo11n_mask_fp32_sim.onnx')}`,
        location.href,
      );
      url.searchParams.set('sha256', sha);
      const cache = await caches.open('mask-edge-models-v1');
      const fake = new Uint8Array([0xde, 0xad, 0xbe, 0xef, 0x00, 0x01]);
      await cache.put(
        url.toString(),
        new Response(fake, { headers: { 'Content-Type': 'application/octet-stream' } }),
      );
      return { key: url.toString(), bytes: fake.byteLength };
    }, { sha: expected.models.fp32_sim.sha256 });

    const reconcile = await page.evaluate(async () => {
      const result = await window.__PHASE4__.runSampleOnce({ backend: 'wasm' });
      return result;
    });

    const cacheAfter = await page.evaluate(async ({ key }) => {
      const cache = await caches.open('mask-edge-models-v1');
      const hit = await cache.match(key);
      if (!hit) return { present: false, bytes: null };
      const buffer = await hit.arrayBuffer();
      return { present: true, bytes: buffer.byteLength };
    }, { key: poisoned.key });

    // Abort the model download once, then retry with the same page/engine surface.
    await page.evaluate(async () => {
      for (const name of await caches.keys()) await caches.delete(name);
    });
    await context.route(routePattern, (route) => route.abort('failed'));
    const aborted = await page.evaluate(async () => {
      try {
        await window.__PHASE4__.start({ backend: 'wasm', source: 'synthetic' });
        return { rejected: false, error: null };
      } catch (error) {
        return { rejected: true, error: String(error) };
      } finally {
        await window.__PHASE4__.stop().catch(() => undefined);
      }
    });
    await context.unroute(routePattern);
    const recovered = await page.evaluate(async () => {
      const ready = await window.__PHASE4__.start({ backend: 'wasm', source: 'synthetic' });
      await new Promise((resolve) => setTimeout(resolve, 400));
      const stop = await window.__PHASE4__.stop();
      return { ready, stop };
    });

    const summary = reconcile.comparison.summary;
    const goldenCount = expected.models.fp32_sim.detections.length;
    const checks = checksFor('level2', [
      ['dirty cache entry evicted', !cacheAfter.present || cacheAfter.bytes !== poisoned.bytes, JSON.stringify({ poisoned, cacheAfter })],
      ['cache refilled with frozen v2 model bytes', cacheAfter.present && cacheAfter.bytes === expected.models.fp32_sim.bytes, JSON.stringify({ cacheAfter, expectedBytes: expected.models.fp32_sim.bytes })],
      ['model source is network after eviction', reconcile.modelSource === 'network', String(reconcile.modelSource)],
      ['SHA256 verified', reconcile.modelSha256Verified === true, String(reconcile.modelSha256Verified)],
      [`golden ${summary.matched}/${goldenCount} matched`, summary.matched === goldenCount && summary.refCount === goldenCount && summary.candCount === goldenCount, JSON.stringify(summary)],
      ['golden maxCoordDev < 1 px', summary.maxCoordDevPx < 1.0, `${fmt(summary.maxCoordDevPx, 3)} px`],
      ['aborted download rejects init', aborted.rejected, JSON.stringify(aborted)],
      ['retry after abort recovers to WASM', recovered.ready?.backend === 'wasm' && recovered.ready?.model === 'fp32_sim', JSON.stringify({ backend: recovered.ready?.backend, model: recovered.ready?.model })],
      ['retry model came from network', recovered.ready?.modelSource === 'network', String(recovered.ready?.modelSource)],
      ['retry teardown balanced', recovered.stop?.disposed?.closedBitmaps === recovered.stop?.framesSent, JSON.stringify({ closed: recovered.stop?.disposed?.closedBitmaps, sent: recovered.stop?.framesSent })],
      ['0 unhandled rejections', (await page.evaluate(() => window.__CHAOS__.unhandled.length)) === 0, 'checked in browser'],
      ['0 page errors', state.pageErrors.length === 0, JSON.stringify(state.pageErrors.slice(0, 2))],
    ]);
    return {
      level: 2,
      title: '脏缓存投毒 + 断网自愈',
      passed: checks.every((check) => check.ok),
      checks,
      data: { poisoned, cacheAfter, reconcile, aborted, recovered },
      console: state,
    };
  } finally {
    await context.unroute(routePattern).catch(() => undefined);
    await context.close();
  }
}

// ---------------------------------------------------------------------------
// Level 3: malformed frame / resolution storm
// ---------------------------------------------------------------------------
async function level3(browser, expected) {
  const goldenCount = expected.models.fp32_sim.detections.length;
  const goldenClasses = expected.models.fp32_sim.detections.map((detection) => detection.class_name);
  const { context, page, state } = await createPage(browser);
  try {
    const result = await page.evaluate(async () => {
      const api = window.__PHASE4__;
      const ready = await api.start({ backend: 'wasm', source: 'synthetic' });
      await new Promise((resolve) => setTimeout(resolve, 250));
      const frames = [
        { width: 1280, height: 720, kind: 'gradient' },
        { width: 720, height: 1280, kind: 'gradient' },
        { width: 3840, height: 2160, kind: 'gradient' },
        { width: 1, height: 1, kind: 'black' },
        { width: 640, height: 480, kind: 'noise' },
        { width: 1024, height: 930, kind: 'sample-image' },
      ];
      const batch = await api.runFrameBatch(frames);
      const stats = api.getStats();
      const stop = await api.stop();
      return {
        ready,
        batch,
        stats: {
          sentFrames: stats.sentFrames,
          results: stats.results,
          drops: stats.drops,
          longTasks: stats.longTasks,
        },
        stop,
        unhandled: [...window.__CHAOS__.unhandled],
      };
    });

    const allFinite = result.batch.every((frame) => frame.finite);
    const final = result.batch[result.batch.length - 1];
    const checks = checksFor('level3', [
      ['Worker survived all 6 frames', result.batch.length === 6, String(result.batch.length)],
      ['all timings/coords finite (0 NaN)', allFinite, JSON.stringify(result.batch.map((frame) => frame.finite))],
      ['1x1 frame handled', result.batch[3]?.width === 1 && result.batch[3]?.height === 1, JSON.stringify(result.batch[3])],
      ['4K frame handled', result.batch[2]?.width === 3840 && result.batch[2]?.height === 2160, JSON.stringify(result.batch[2])],
      [`face frame recovers ${goldenCount} detections`, final?.detectionCount === goldenCount, `${final?.detectionCount} detections; expected ${goldenCount}`],
      ['face frame classes are golden classes', JSON.stringify(final?.detections?.map((detection) => detection.className)) === JSON.stringify(goldenClasses), JSON.stringify({ actual: final?.detections?.map((detection) => detection.className), expected: goldenClasses })],
      ['closedBitmaps === framesSent', result.stop?.disposed?.closedBitmaps === result.stop?.framesSent, `${result.stop?.disposed?.closedBitmaps} === ${result.stop?.framesSent}`],
      ['max one concurrent pump', result.stop?.disposed?.maxConcurrentPumps === 1, String(result.stop?.disposed?.maxConcurrentPumps)],
      ['0 unhandled rejections', result.unhandled.length === 0, JSON.stringify(result.unhandled.slice(0, 2))],
      ['0 page errors', state.pageErrors.length === 0, JSON.stringify(state.pageErrors.slice(0, 2))],
    ]);
    return {
      level: 3,
      title: '畸形帧与动态分辨率风暴',
      passed: checks.every((check) => check.ok),
      checks,
      data: result,
      console: state,
    };
  } finally {
    await context.close();
  }
}

// ---------------------------------------------------------------------------
// Level 4: endurance + freeze/thaw
// ---------------------------------------------------------------------------
async function level4(browser, expected) {
  const goldenCount = expected.models.fp32_sim.detections.length;
  const { context, page, state } = await createPage(browser);
  const cdp = await context.newCDPSession(page);
  try {
    const started = await page.evaluate(async () => {
      return window.__PHASE4__.start({ backend: 'wasm', source: 'face-stream' });
    });
    // The first frame's createImageBitmap/GPU upload is a cold-start cost, and
    // level 1/2 already cover it. Endurance measures the steady-state pipeline:
    // warm up for 5 s, then reset every counter and the longtask window exactly
    // when the timed run begins.
    await sleep(5000);
    const preResetSent = await page.evaluate(() => {
      window.__CHAOS_PRE_RESET_SENT__ = window.__PHASE4__.getStats().sentFrames;
      window.__CHAOS_LONGTASKS__ = [];
      window.__CHAOS_T0__ = performance.now();
      try {
        new PerformanceObserver((list) => {
          for (const entry of list.getEntries()) {
            if (entry.startTime >= window.__CHAOS_T0__) {
              window.__CHAOS_LONGTASKS__.push({
                startTime: entry.startTime,
                duration: entry.duration,
                relativeMs: entry.startTime - window.__CHAOS_T0__,
              });
            }
          }
        }).observe({ type: 'longtask', buffered: true });
      } catch {
        // stats.longTasks still records the count through the app's observer
      }
      window.__PHASE4__.resetStats();
      return window.__CHAOS_PRE_RESET_SENT__;
    });
    console.log(`[chaos][level4] started ${started.backend}/${started.model}; 65 s steady-state endurance (${preResetSent} warm-up frames) ...`);

    const heap = [];
    const startedAt = Date.now();
    let freeze = { attempted: false, mode: null, error: null, atMs: null };
    for (let sampleIndex = 0; sampleIndex < 13; sampleIndex += 1) {
      // `performance.memory` is a passive counter: unlike window.gc() or a
      // CDP heap query it must not force a collection (a forced GC is itself a
      // >50 ms main-thread task and would make the longtask check measure the
      // harness rather than the app).
      const reading = await page.evaluate(() => ({
        stats: window.__PHASE4__.getStats(),
        t: performance.now(),
        heap: performance.memory ? performance.memory.usedJSHeapSize : null,
      }));
      heap.push(reading);
      console.log(`[chaos][level4] t=${fmt((Date.now() - startedAt) / 1000, 1)}s heap=${fmt((reading.heap ?? 0) / 1048576)} MiB sent=${reading.stats.sentFrames}`);
      if (sampleIndex === 4) {
        freeze.attempted = true;
        try {
          await cdp.send('Page.setWebLifecycleState', { state: 'frozen' });
          freeze.mode = 'Page.setWebLifecycleState';
        } catch (error) {
          await cdp.send('Emulation.setPageVisibilityOverride', { hidden: true }).catch(() => undefined);
          freeze.mode = 'Emulation.setPageVisibilityOverride';
          freeze.error = String(error);
        }
        freeze.atMs = Date.now() - startedAt;
        console.log('[chaos][level4] page frozen for 10 s');
        await sleep(10_000);
        if (freeze.mode === 'Page.setWebLifecycleState') {
          await cdp.send('Page.setWebLifecycleState', { state: 'active' });
        } else {
          await cdp.send('Emulation.setPageVisibilityOverride', { hidden: false }).catch(() => undefined);
        }
        console.log('[chaos][level4] page resumed');
      }
      await sleep(5000);
    }

    const beforeWake = heap[heap.length - 1];
    await sleep(3000);
    const afterWake = await page.evaluate(() => ({
      stats: window.__PHASE4__.getStats(),
      state: window.__PHASE4__.getState(),
      t: performance.now(),
      longTasks: [...(window.__CHAOS_LONGTASKS__ ?? [])],
      heap: performance.memory ? performance.memory.usedJSHeapSize : null,
    }));
    const stopped = await page.evaluate(() => window.__PHASE4__.stop());
    const wallSeconds = (Date.now() - startedAt) / 1000;

    // Linear regression on the heap samples after thaw (indices 6..12).
    const tail = heap.slice(6).filter((sample) => sample.heap !== null);
    const x = tail.map((sample) => sample.t / 1000);
    const y = tail.map((sample) => sample.heap);
    let slopeBytesPerSec = 0;
    if (x.length >= 2) {
      const xMean = x.reduce((sum, value) => sum + value, 0) / x.length;
      const yMean = y.reduce((sum, value) => sum + value, 0) / y.length;
      let numerator = 0;
      let denominator = 0;
      for (let i = 0; i < x.length; i += 1) {
        numerator += (x[i] - xMean) * (y[i] - yMean);
        denominator += (x[i] - xMean) ** 2;
      }
      slopeBytesPerSec = denominator === 0 ? 0 : numerator / denominator;
    }
    const stats = afterWake.stats;
    const wakeResultsDelta = stats.results - beforeWake.stats.results;
    const checks = checksFor('level4', [
      ['ran 60-90 s', wallSeconds >= 60 && wallSeconds <= 95, `${fmt(wallSeconds, 1)} s`],
      ['>= 1,500 frames sent', stats.sentFrames >= 1500, String(stats.sentFrames)],
      ['page freeze/thaw executed', freeze.attempted && freeze.mode !== null, JSON.stringify(freeze)],
      ['no monotonic heap growth slope', slopeBytesPerSec <= 128 * 1024, `${fmt(slopeBytesPerSec / 1024)} KiB/s`],
      ['rAF P95 <= 25 ms', stats.uiFrameIntervalP95Ms <= 25, `${fmt(stats.uiFrameIntervalP95Ms)} ms`],
      ['0 longtasks', stats.longTasks.supported && stats.longTasks.count === 0, JSON.stringify(stats.longTasks)],
      [`real face stream keeps >=${goldenCount} detections`, stats.detections.lastCount >= goldenCount, `${stats.detections.lastCount} last-frame detections; expected >= ${goldenCount}`],
      ['no post-wake backlog', afterWake.state.running === true && stats.queueDepth <= 1, JSON.stringify({ queueDepth: stats.queueDepth, running: afterWake.state.running })],
      ['results continue after wake', wakeResultsDelta > 0, String(wakeResultsDelta)],
      ['closedBitmaps === lifetime framesSent', stopped?.disposed?.closedBitmaps === stopped?.framesSent + preResetSent, `${stopped?.disposed?.closedBitmaps} === ${stopped?.framesSent} + ${preResetSent}`],
      ['worker received exactly closedBitmaps', stopped?.disposed?.messageAudit?.framesReceived === stopped?.disposed?.closedBitmaps, `${stopped?.disposed?.messageAudit?.framesReceived} === ${stopped?.disposed?.closedBitmaps}`],
      ['0 unhandled rejections', (await page.evaluate(() => window.__CHAOS__.unhandled.length)) === 0, 'browser counter'],
      ['0 page errors', state.pageErrors.length === 0, JSON.stringify(state.pageErrors.slice(0, 2))],
    ]);
    return {
      level: 4,
      title: '长跑耐力与休眠唤醒',
      passed: checks.every((check) => check.ok),
      checks,
      data: {
        started,
        freeze,
        wallSeconds,
        heapSamples: heap,
        slopeBytesPerSec,
        beforeWake,
        afterWake,
        wakeResultsDelta,
        stopped,
      },
      console: state,
    };
  } finally {
    await cdp.detach().catch(() => undefined);
    await context.close();
  }
}

// ---------------------------------------------------------------------------
// Level 5: WebGPU cliff
// ---------------------------------------------------------------------------
async function level5(browser) {
  // `context.addInitScript()` only runs in page frames; a dedicated Worker has
  // its own realm. Inject the broken `navigator.gpu` into the Worker module
  // itself (before the app's init message runs) by rewriting that response.
  const scenarios = [
    {
      id: 'adapter-null',
      description: 'navigator.gpu.requestAdapter() -> null',
      source: `
        Object.defineProperty(navigator, 'gpu', {
          configurable: true,
          value: { requestAdapter: async () => null },
        });
      `,
    },
    {
      id: 'adapter-throw',
      description: 'navigator.gpu.requestAdapter() throws',
      source: `
        Object.defineProperty(navigator, 'gpu', {
          configurable: true,
          value: {
            requestAdapter: async () => {
              throw new Error('chaos: requestAdapter exploded');
            },
          },
        });
      `,
    },
    {
      id: 'device-throw',
      description: 'adapter exists but requestDevice() throws',
      source: `
        const chaosAdapter = {
          info: { vendor: 'chaos', architecture: 'fake', device: 'fake', description: 'fake' },
          requestAdapterInfo: async () => ({
            vendor: 'chaos', architecture: 'fake', device: 'fake', description: 'fake',
          }),
          requestDevice: async () => {
            throw new Error('chaos: requestDevice exploded');
          },
        };
        Object.defineProperty(navigator, 'gpu', {
          configurable: true,
          value: {
            requestAdapter: async () => chaosAdapter,
            getPreferredCanvasFormat: () => 'bgra8unorm',
          },
        });
      `,
    },
  ];

  const runs = [];
  for (const scenario of scenarios) {
    const context = await browser.newContext({ viewport: { width: 1280, height: 900 } });
    await context.route('**/src/worker/inference.worker.ts*', async (route) => {
      const response = await route.fetch();
      const original = await response.text();
      await route.fulfill({
        response,
        body: `${scenario.source}\n${original}`,
        headers: { ...response.headers(), 'content-type': 'text/javascript; charset=utf-8' },
      });
    });
    await context.addInitScript(() => {
      window.__CHAOS__ = { unhandled: [], windowErrors: [] };
      window.addEventListener('unhandledrejection', (event) => {
        window.__CHAOS__.unhandled.push(String(event.reason?.stack ?? event.reason));
      });
    });
    const page = await context.newPage();
    page.setDefaultTimeout(300_000);
    const state = makeConsoleState();
    wirePage(page, state);
    try {
      await page.goto(`${BASE_URL}/?e2e=1`, { waitUntil: 'domcontentloaded', timeout: 120_000 });
      await page.waitForFunction(() => typeof window.__PHASE4__ === 'object', undefined, { timeout: 60_000 });
      const result = await page.evaluate(async () => {
        const ready = await window.__PHASE4__.start({ backend: 'auto', source: 'synthetic' });
        await new Promise((resolve) => setTimeout(resolve, 500));
        const stop = await window.__PHASE4__.stop();
        return {
          ready,
          stop,
          unhandled: [...window.__CHAOS__.unhandled],
          state: window.__PHASE4__.getState(),
        };
      });
      runs.push({ scenario, result, console: state });
    } catch (error) {
      runs.push({ scenario, error: error.stack ?? String(error), console: state });
    } finally {
      await context.close();
    }
  }

  const checks = [];
  for (const run of runs) {
    const ready = run.result?.ready;
    const stop = run.result?.stop;
    checks.push({
      name: `${run.scenario.id}: degraded to WASM fp32_sim`,
      ok: ready?.backend === 'wasm' && ready?.model === 'fp32_sim' && ready?.modelFile === 'yolo11n_mask_fp32_sim.onnx',
      detail: JSON.stringify({ backend: ready?.backend, model: ready?.model, file: ready?.modelFile }),
    });
    checks.push({
      name: `${run.scenario.id}: never runs FP16 on WASM`,
      ok: ready?.modelFile !== 'yolo11n_mask_fp16.onnx',
      detail: String(ready?.modelFile),
    });
    checks.push({
      name: `${run.scenario.id}: fallback reason recorded`,
      ok: typeof ready?.fallbackReason === 'string' && ready.fallbackReason.length > 0,
      detail: String(ready?.fallbackReason),
    });
    checks.push({
      name: `${run.scenario.id}: half-built session released`,
      ok: stop?.disposed?.closedBitmaps === stop?.framesSent && stop?.disposed?.maxConcurrentPumps === 1,
      detail: JSON.stringify({ closed: stop?.disposed?.closedBitmaps, sent: stop?.framesSent, pumps: stop?.disposed?.maxConcurrentPumps }),
    });
    checks.push({
      name: `${run.scenario.id}: 0 unhandled rejections`,
      ok: (run.result?.unhandled?.length ?? 1) === 0 && (run.console?.pageErrors?.length ?? 1) === 0,
      detail: JSON.stringify({ unhandled: run.result?.unhandled?.slice(0, 2), pageErrors: run.console?.pageErrors?.slice(0, 2) }),
    });
  }
  return {
    level: 5,
    title: 'WebGPU 断崖降级自愈',
    passed: checks.every((check) => check.ok),
    checks,
    data: runs,
  };
}

// ---------------------------------------------------------------------------
async function main() {
  await mkdir(RESULTS_DIR, { recursive: true });
  const stampId = stamp();
  const outDir = join(RESULTS_DIR, `hell-chaos-${stampId}`);
  await mkdir(outDir, { recursive: true });
  const serverLogPath = join(outDir, 'vite-server.log');
  const serverLog = createWriteStream(serverLogPath);
  const expected = JSON.parse(await readFile(join(REPO_ROOT, 'artifacts', 'golden_v2', 'expected.json'), 'utf8'));

  const syncOrt = spawnSync(process.execPath, [join(PROJECT_ROOT, 'scripts', 'sync-ort.mjs')], {
    cwd: PROJECT_ROOT,
    encoding: 'utf8',
  });
  if (syncOrt.status !== 0) {
    throw new Error(`sync-ort failed: ${syncOrt.stderr || syncOrt.stdout}`);
  }

  const viteBin = join(PROJECT_ROOT, 'node_modules', 'vite', 'bin', 'vite.js');
  const server = spawn(process.execPath, [viteBin, '--host', '127.0.0.1', '--port', '5273', '--strictPort'], {
    cwd: PROJECT_ROOT,
    env: { ...process.env, NO_COLOR: '1' },
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  server.stdout.pipe(serverLog);
  server.stderr.pipe(serverLog);
  const shutdown = () => {
    try {
      server.kill();
    } catch {
      // already gone
    }
  };
  process.on('exit', shutdown);

  let browser = null;
  const levels = [];
  try {
    if (!(await waitForServer())) throw new Error(`Vite server did not become ready (${serverLogPath})`);
    console.log(`[chaos] server ready at ${BASE_URL}`);
    browser = await launchBrowser();
    console.log(`[chaos] browser launched (${headful ? 'headful' : 'headless'})`);

    if (ONLY.has(1)) levels.push(await level1(browser));
    if (ONLY.has(2)) levels.push(await level2(browser, expected));
    if (ONLY.has(3)) levels.push(await level3(browser, expected));
    if (ONLY.has(4)) levels.push(await level4(browser, expected));
    if (ONLY.has(5)) levels.push(await level5(browser));

    for (const level of levels) printLevel(level);
    const passed = levels.every((level) => level.passed);
    const payload = {
      startedAt: new Date().toISOString(),
      headless: !headful,
      levels,
      passed,
      artifacts: { outDir, serverLog: serverLogPath },
    };
    const jsonPath = join(outDir, 'hell-chaos.json');
    await writeFile(jsonPath, JSON.stringify(payload, null, 2), 'utf8');
    const summaryPath = join(outDir, 'summary.log');
    const summary = levels
      .flatMap((level) => [
        `level ${level.level} ${level.title}: ${level.passed ? 'PASS' : 'FAIL'}`,
        ...level.checks.map((check) => `  ${check.ok ? 'PASS' : 'FAIL'} ${check.name} ${check.detail}`),
      ])
      .join('\n');
    await writeFile(summaryPath, `${summary}\n`, 'utf8');
    console.log(`\n[chaos] overall: ${passed ? 'PASS' : 'FAIL'}`);
    console.log(`[chaos] artifacts:\n  - ${jsonPath}\n  - ${summaryPath}\n  - ${serverLogPath}`);
    if (!passed) process.exitCode = 1;
  } finally {
    if (browser) await browser.close().catch(() => undefined);
    shutdown();
    serverLog.end();
    await sleep(300);
  }
}

main().catch((error) => {
  console.error(`[chaos] FAILED: ${error.stack ?? error.message}`);
  process.exitCode = 1;
});
