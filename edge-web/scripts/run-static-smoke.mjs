#!/usr/bin/env node
/**
 * Phase 5 - Playwright smoke of the **production** static package, with no Vite
 * middleware anywhere in the path.
 *
 * The script starts `scripts/serve-static.mjs` (a plain Node HTTP origin that
 * mirrors `deployment/nginx/default.conf`), then drives real Chrome against
 * `dist/index.html` and asserts:
 *
 *   1. `self.crossOriginIsolated === true` on the page;
 *   2. `crossOriginIsolated === true` *inside the inference Worker*, and
 *      `ort.env.wasm.numThreads > 1` (multi-threaded WASM really engaged);
 *   3. `/ort/*.wasm` is `application/wasm`, `/ort/*.mjs` and the hashed Worker
 *      JS are `text/javascript` (or `application/javascript`);
 *   4. `.html` is `no-cache`, `/assets/` is immutable, isolation headers are on
 *      every static response;
 *   5. a real face image (`/golden/sample.jpg`) drives at least one real boxed
 *      overlay render - verified both from the projection and by counting the
 *      coloured overlay pixels in the 2D canvas (closes Phase 4's "0-box render"
 *      blind spot);
 *   6. `stop()` releases the Worker/session and clears the overlay canvas.
 *
 * Usage:
 *   node scripts/run-static-smoke.mjs [--headful] [--port 4173]
 */
import { spawn } from 'node:child_process';
import { createWriteStream } from 'node:fs';
import { mkdir, readdir, readFile, writeFile } from 'node:fs/promises';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const PROJECT_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const REPO_ROOT = resolve(PROJECT_ROOT, '..');
const RESULTS_DIR = join(PROJECT_ROOT, 'results', 'phase5');
const CHROME_FALLBACK = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const argv = process.argv.slice(2);
const forceHeadful = argv.includes('--headful');
const portArg = argv.find((arg) => arg.startsWith('--port='));
const PORT = Number(portArg?.split('=')[1] ?? 4173);
const externalArg = argv.find((arg) => arg.startsWith('--base-url='));
const EXTERNAL_BASE_URL = externalArg ? externalArg.split('=').slice(1).join('=') : null;
const BASE_URL = EXTERNAL_BASE_URL ?? `http://127.0.0.1:${PORT}`;

const CONSOLE_ARGS = [
  '--enable-unsafe-webgpu',
  '--ignore-gpu-blocklist',
  '--js-flags=--expose-gc',
  '--disable-background-timer-throttling',
  '--disable-renderer-backgrounding',
  '--disable-backgrounding-occluded-windows',
];

const stamp = () => new Date().toISOString().replace(/[:.]/g, '-');
const sleep = (ms) => new Promise((resolvePromise) => setTimeout(resolvePromise, ms));

async function waitForServer(timeoutMs = 30_000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const response = await fetch(`${BASE_URL}/index.html`);
      if (response.ok) return true;
    } catch {
      // not up yet
    }
    await sleep(150);
  }
  return false;
}

async function launchBrowser(headless) {
  const options = { headless, args: CONSOLE_ARGS, ignoreDefaultArgs: ['--disable-gpu'] };
  try {
    return await chromium.launch({ ...options, channel: 'chrome' });
  } catch (error) {
    console.warn(`[smoke] channel=chrome failed (${error.message}); using executablePath`);
    return chromium.launch({ ...options, executablePath: CHROME_FALLBACK });
  }
}

async function headerProbe(context, pathname) {
  const response = await context.request.get(`${BASE_URL}${pathname}`, { maxRedirects: 0 });
  const headers = response.headers();
  return {
    path: pathname,
    status: response.status(),
    contentType: headers['content-type'] ?? null,
    cacheControl: headers['cache-control'] ?? null,
    coop: headers['cross-origin-opener-policy'] ?? null,
    coep: headers['cross-origin-embedder-policy'] ?? null,
    corp: headers['cross-origin-resource-policy'] ?? null,
  };
}

async function findWorkerAsset() {
  const assetDir = join(PROJECT_ROOT, 'dist', 'assets');
  const entries = await readdir(assetDir);
  const worker = entries.find((name) => /^inference\.worker-.*\.js$/.test(name));
  if (!worker) throw new Error('dist/assets/inference.worker-*.js is missing - run npm run build:prod');
  return `/assets/${worker}`;
}

async function main() {
  await mkdir(RESULTS_DIR, { recursive: true });
  const expected = JSON.parse(await readFile(join(REPO_ROOT, 'artifacts', 'golden_v2', 'expected.json'), 'utf8'));
  const goldenCount = expected.models.fp32_sim.detections.length;
  const stampId = stamp();
  const serverLogPath = join(RESULTS_DIR, `static-server-${stampId}.log`);
  const serverLog = createWriteStream(serverLogPath);
  const consoleLines = [];
  const consoleState = { consoleErrors: [], pageErrors: [], requestFailures: [] };

  const server = EXTERNAL_BASE_URL
    ? null
    : spawn(
        process.execPath,
        [join(PROJECT_ROOT, 'scripts', 'serve-static.mjs'), '--root', 'dist', '--port', String(PORT)],
        { cwd: PROJECT_ROOT, env: { ...process.env, NO_COLOR: '1' }, stdio: ['ignore', 'pipe', 'pipe'] },
      );
  if (server) {
    server.stdout.pipe(serverLog);
    server.stderr.pipe(serverLog);
  }
  const shutdown = () => {
    try {
      server?.kill();
    } catch {
      // already gone
    }
  };
  process.on('exit', shutdown);

  let browser = null;
  let page = null;
  try {
    if (!(await waitForServer())) throw new Error(`static server did not become ready (${serverLogPath})`);
    console.log(`[smoke] static origin ready at ${BASE_URL}`);

    browser = await launchBrowser(!forceHeadful);
    const context = await browser.newContext({ viewport: { width: 1280, height: 900 } });
    page = await context.newPage();
    page.setDefaultTimeout(300_000);
    page.on('console', (message) => {
      const line = `[${message.type()}] ${message.text()}`;
      consoleLines.push(line);
      if (message.type() === 'error') consoleState.consoleErrors.push(line);
      console.log(`[browser] ${line}`);
      });
    page.on('pageerror', (error) => {
      const line = `[pageerror] ${error.message}`;
      consoleLines.push(line);
      consoleState.pageErrors.push(line);
      console.log(`[browser] ${line}`);
    });
    page.on('requestfailed', (request) => {
      const line = `[requestfailed] ${request.url()} ${request.failure()?.errorText ?? ''}`;
      consoleLines.push(line);
      consoleState.requestFailures.push(line);
      console.log(`[browser] ${line}`);
    });

    await page.goto(`${BASE_URL}/index.html?e2e=1`, { waitUntil: 'domcontentloaded', timeout: 120_000 });
    await page.waitForFunction(() => typeof window.__PHASE4__ === 'object', undefined, { timeout: 60_000 });

    const environment = await page.evaluate(() => ({
      href: location.href,
      userAgent: navigator.userAgent,
      crossOriginIsolated: self.crossOriginIsolated === true,
      hasSharedArrayBuffer: typeof SharedArrayBuffer === 'function',
      secureContext: self.isSecureContext === true,
      hardwareConcurrency: navigator.hardwareConcurrency || 1,
      webgpuAvailable: Boolean(navigator.gpu),
    }));
    console.log(`[smoke] environment: ${JSON.stringify(environment)}`);

    // --- static header/MIME probes (Node side, exact wire headers) ----------
    const workerAsset = await findWorkerAsset();
    const probes = await Promise.all(
      ['/index.html', '/assets/' + workerAsset.split('/').pop(), '/ort/ort-wasm-simd-threaded.wasm', '/ort/ort-wasm-simd-threaded.mjs', '/models/yolo11n_mask_fp32_sim.onnx', '/golden/sample.jpg'].map(
        (pathname) => headerProbe(context, pathname),
      ),
    );
    const probeByPath = Object.fromEntries(probes.map((probe) => [probe.path, probe]));
    console.log(`[smoke] header probes: ${JSON.stringify(probeByPath, null, 2)}`);

    // --- real image through the Worker (WASM route) ------------------------
    const ready = await page.evaluate(async () => {
      const api = window.__PHASE4__;
      if (!api) throw new Error('window.__PHASE4__ is missing');
      const info = await api.start({ backend: 'wasm', source: 'sample-image' });
      return {
        backend: info.backend,
        model: info.model,
        modelFile: info.modelFile,
        crossOriginIsolated: info.crossOriginIsolated,
        wasmThreads: info.wasmThreads,
        initMs: info.initMs,
        sessionMs: info.sessionMs,
        warmupMs: info.warmupMs,
        smoothingQuality: info.smoothingQuality,
      };
    });
    console.log(`[smoke] worker ready: ${JSON.stringify(ready)}`);

    await page.waitForFunction(
      () => {
        const api = window.__PHASE4__;
        const state = api?.getState();
        const stats = api?.getStats();
        return Boolean(state?.projection && state.projection.boxes.length > 0 && stats.results > 0);
      },
      undefined,
      { timeout: 180_000 },
    );

    // Let a couple of rAF ticks paint the boxes before reading the canvas.
    await sleep(500);

    const overlay = await page.evaluate(() => {
      const api = window.__PHASE4__;
      const state = api.getState();
      const stats = api.getStats();
      const canvas = document.getElementById('overlay');
      const ctx = canvas.getContext('2d');
      const pixels = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
      const targets = {
        R_mask: [34, 197, 94],
        W_mask: [245, 158, 11],
        N_mask: [239, 68, 68],
      };
      const colored = { R_mask: 0, W_mask: 0, N_mask: 0 };
      let nonTransparent = 0;
      const near = (r, g, b, [tr, tg, tb]) =>
        Math.abs(r - tr) <= 24 && Math.abs(g - tg) <= 24 && Math.abs(b - tb) <= 24;
      for (let i = 0; i < pixels.length; i += 4) {
        if (pixels[i + 3] === 0) continue;
        nonTransparent += 1;
        for (const [name, rgb] of Object.entries(targets)) {
          if (near(pixels[i], pixels[i + 1], pixels[i + 2], rgb)) colored[name] += 1;
        }
      }
      return {
        canvas: { width: canvas.width, height: canvas.height },
        projection: {
          boxes: state.projection?.boxes ?? [],
          viewWidth: state.projection?.viewWidth ?? 0,
          viewHeight: state.projection?.viewHeight ?? 0,
          mirrored: state.projection?.mirrored ?? false,
        },
        stats: { results: stats.results, sentFrames: stats.sentFrames, drops: stats.drops.total },
        pixels: { nonTransparent, colored },
      };
    });
    console.log(`[smoke] overlay: ${JSON.stringify(overlay)}`);

    await page.locator('#overlay').screenshot({ path: join(RESULTS_DIR, `static-overlay-${stampId}.png`) });

    const stopInfo = await page.evaluate(() => window.__PHASE4__.stop());
    await sleep(300);
    const afterStop = await page.evaluate(() => {
      const api = window.__PHASE4__;
      const state = api.getState();
      const canvas = document.getElementById('overlay');
      const ctx = canvas.getContext('2d');
      const pixels = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
      let nonTransparent = 0;
      for (let i = 3; i < pixels.length; i += 4) if (pixels[i] !== 0) nonTransparent += 1;
      return { running: state.running, ready: state.ready, nonTransparent };
    });
    console.log(`[smoke] after stop: ${JSON.stringify({ stopInfo, afterStop })}`);

    // --- assertions ---------------------------------------------------------
    const checks = [];
    const push = (name, ok, detail) => checks.push({ name, ok: Boolean(ok), detail });
    const wasmProbe = probeByPath['/ort/ort-wasm-simd-threaded.wasm'];
    const mjsProbe = probeByPath['/ort/ort-wasm-simd-threaded.mjs'];
    const workerProbe = probeByPath[workerAsset];
    const htmlProbe = probeByPath['/index.html'];
    const modelProbe = probeByPath['/models/yolo11n_mask_fp32_sim.onnx'];

    push('page crossOriginIsolated === true', environment.crossOriginIsolated === true, String(environment.crossOriginIsolated));
    push('Worker crossOriginIsolated === true', ready.crossOriginIsolated === true, String(ready.crossOriginIsolated));
    push('Worker WASM threads > 1', ready.wasmThreads > 1, `${ready.wasmThreads} threads`);
    push('WASM route uses fp32_sim', ready.model === 'fp32_sim' && ready.backend === 'wasm', `${ready.backend}/${ready.model}`);
    push('isolation headers on index.html', [htmlProbe.coop, htmlProbe.coep, htmlProbe.corp].every(Boolean), JSON.stringify([htmlProbe.coop, htmlProbe.coep, htmlProbe.corp]));
    push('index.html is no-cache', htmlProbe.cacheControl === 'no-cache', String(htmlProbe.cacheControl));
    push('isolation headers on /assets/ worker', [workerProbe.coop, workerProbe.coep, workerProbe.corp].every(Boolean), JSON.stringify([workerProbe.coop, workerProbe.coep, workerProbe.corp]));
    push('/assets/ is immutable', /immutable/.test(workerProbe.cacheControl ?? ''), String(workerProbe.cacheControl));
    push('.wasm MIME is application/wasm', wasmProbe.contentType === 'application/wasm', String(wasmProbe.contentType));
    push('.mjs MIME is text/javascript', /^(text|application)\/javascript/.test(mjsProbe.contentType ?? ''), String(mjsProbe.contentType));
    push('Worker JS MIME is text/javascript', /^(text|application)\/javascript/.test(workerProbe.contentType ?? ''), String(workerProbe.contentType));
    push('.onnx served as octet-stream', modelProbe.contentType === 'application/octet-stream', String(modelProbe.contentType));
    push('real image produced inference results', overlay.stats.results > 0, `${overlay.stats.results} results`);
    push(
      'real face boxes projected',
      overlay.projection.boxes.length >= goldenCount,
      `${overlay.projection.boxes.length} boxes: ${overlay.projection.boxes.map((box) => box.className).join(',')}`,
    );
    push(
      'boxed overlay actually painted (colored pixels > 0)',
      Object.values(overlay.pixels.colored).reduce((sum, value) => sum + value, 0) > 0,
      `${JSON.stringify(overlay.pixels.colored)}, nonTransparent=${overlay.pixels.nonTransparent}`,
    );
    push('Worker released every bitmap on stop', stopInfo.disposed !== null && stopInfo.disposed.closedBitmaps > 0, stopInfo.disposed ? `${stopInfo.disposed.closedBitmaps} closed / ${stopInfo.framesSent} sent` : 'no disposed report');
    push('session stopped', afterStop.running === false && afterStop.ready === null, `running=${afterStop.running}`);
    push('overlay cleared after stop', afterStop.nonTransparent === 0, `${afterStop.nonTransparent} painted pixels`);
    push('zero console errors', consoleState.consoleErrors.length === 0, `${consoleState.consoleErrors.length}`);
    push('zero page errors', consoleState.pageErrors.length === 0, `${consoleState.pageErrors.length}`);
    push('zero failed requests', consoleState.requestFailures.length === 0, `${consoleState.requestFailures.length}`);

    const failed = checks.filter((check) => !check.ok);
    const payload = {
      generatedAt: new Date().toISOString(),
      baseUrl: BASE_URL,
      mode: forceHeadful ? 'headful' : 'headless',
      environment,
      workerReady: ready,
      headerProbes: probeByPath,
      overlay,
      stop: { stopInfo, afterStop },
      checks,
      passed: failed.length === 0,
    };
    const jsonPath = join(RESULTS_DIR, `phase5-static-smoke-${stampId}.json`);
    const textPath = join(RESULTS_DIR, `phase5-static-smoke-${stampId}.txt`);
    await writeFile(jsonPath, `${JSON.stringify(payload, null, 2)}\n`, 'utf8');
    const lines = [];
    lines.push('=== static production smoke (zero Vite middleware) ===');
    lines.push(`url      : ${BASE_URL}/index.html`);
    lines.push(`mode     : ${payload.mode}`);
    lines.push(`worker   : backend=${ready.backend} model=${ready.model} COI=${ready.crossOriginIsolated} threads=${ready.wasmThreads}`);
    lines.push(`overlay  : boxes=${overlay.projection.boxes.length} colored=${JSON.stringify(overlay.pixels.colored)}`);
    lines.push('');
    for (const check of checks) lines.push(`${check.ok ? 'PASS' : 'FAIL'}  ${check.name}  (${check.detail})`);
    lines.push('');
    lines.push(`result   : ${failed.length === 0 ? `PASS (${checks.length}/${checks.length})` : `FAIL (${failed.length}/${checks.length})`}`);
    const text = lines.join('\n');
    console.log(`\n${text}`);
    await writeFile(textPath, `${text}\n`, 'utf8');
    await writeFile(join(RESULTS_DIR, `static-console-${stampId}.log`), consoleLines.join('\n'), 'utf8');
    console.log(`[smoke] json   : ${jsonPath}`);
    console.log(`[smoke] text   : ${textPath}`);

    await context.close();
    if (failed.length > 0) process.exitCode = 1;
  } finally {
    if (browser) await browser.close().catch(() => undefined);
    shutdown();
    serverLog.end();
    await sleep(250);
  }
}

main().catch((error) => {
  console.error(`[smoke] FAILED: ${error.stack ?? error.message}`);
  process.exitCode = 1;
});
