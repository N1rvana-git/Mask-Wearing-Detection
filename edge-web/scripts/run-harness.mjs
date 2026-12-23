#!/usr/bin/env node
/**
 * Phase 3 harness driver.
 *
 * 1. Starts `vite dev` (COOP/COEP headers + v2 artifacts mounted at /models and /golden).
 * 2. Opens `http://127.0.0.1:5273/?autorun=1` in the locally installed Chrome.
 * 3. Waits for `window.__HARNESS_RESULT__.done`, then persists
 *    `edge-web/results/harness-<mode>-<stamp>.json` plus the browser console log.
 *
 * If headless Chrome has no WebGPU adapter, the run is repeated headful and both
 * attempts are kept on disk - the WebGPU numbers are never fabricated.
 *
 * Usage: node scripts/run-harness.mjs [--headful] [--keep-server]
 */
import { spawn, spawnSync } from 'node:child_process';
import { mkdir, writeFile } from 'node:fs/promises';
import { createWriteStream } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const PROJECT_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const RESULTS_DIR = join(PROJECT_ROOT, 'results');
const BASE_URL = 'http://127.0.0.1:5273';
const CHROME_FALLBACK = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';

const argv = process.argv.slice(2);
const forceHeadful = argv.includes('--headful');
const keepServer = argv.includes('--keep-server');

const CONSOLE_ARGS = [
  '--enable-unsafe-webgpu',
  '--ignore-gpu-blocklist',
  '--enable-gpu',
  // Hybrid laptops default to the iGPU; ask for the discrete adapter explicitly.
  '--force_high_performance_gpu',
  '--js-flags=--expose-gc',
  '--disable-background-timer-throttling',
  '--disable-renderer-backgrounding',
  '--disable-backgrounding-occluded-windows',
];

function stamp() {
  return new Date().toISOString().replace(/[:.]/g, '-');
}

function sleep(ms) {
  return new Promise((resolvePromise) => setTimeout(resolvePromise, ms));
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
  const options = {
    headless,
    args: CONSOLE_ARGS,
    ignoreDefaultArgs: ['--disable-gpu'],
  };
  try {
    return await chromium.launch({ ...options, channel: 'chrome' });
  } catch (error) {
    console.warn(`[runner] channel=chrome launch failed (${error.message}); falling back to executablePath`);
    return chromium.launch({ ...options, executablePath: CHROME_FALLBACK });
  }
}

async function runOnce(headless, label) {
  const startedAt = new Date();
  const consoleLines = [];
  const browser = await launchBrowser(headless);
  try {
    const context = await browser.newContext({ viewport: { width: 1280, height: 900 } });
    const page = await context.newPage();

    page.on('console', (message) => {
      const line = `[${message.type()}] ${message.text()}`;
      consoleLines.push(line);
      // Stream live: a hung combo must be visible while it is happening.
      console.log(`[browser] ${line}`);
    });
    page.on('pageerror', (error) => {
      consoleLines.push(`[pageerror] ${error.message}`);
      console.log(`[browser][pageerror] ${error.message}`);
    });
    page.on('requestfailed', (request) => {
      const line = `[requestfailed] ${request.url()} ${request.failure()?.errorText ?? ''}`;
      consoleLines.push(line);
      console.log(`[browser] ${line}`);
    });

    const query = new URLSearchParams({ autorun: '1' });
    for (const [key, value] of new URLSearchParams(process.env.HARNESS_QUERY ?? '')) query.set(key, value);
    const timeoutMs = Number(process.env.HARNESS_TIMEOUT_MS ?? '') || 15 * 60_000;

    await page.goto(`${BASE_URL}/?${query.toString()}`, { waitUntil: 'domcontentloaded', timeout: 120_000 });
    try {
      await page.waitForFunction(() => window.__HARNESS_RESULT__ && window.__HARNESS_RESULT__.done === true, undefined, {
        timeout: timeoutMs,
        polling: 500,
      });
    } catch (error) {
      // Dump whatever the page managed to do before hanging.
      const partial = await page
        .evaluate(() => ({
          status: document.getElementById('status')?.textContent ?? null,
          logTail: (document.getElementById('log')?.textContent ?? '').slice(-4000),
          combos: window.__HARNESS_RESULT__?.combos?.map((combo) => ({
            id: combo.id,
            status: combo.status,
            hasTensor: Boolean(combo.tensor),
            hasStress: Boolean(combo.stress),
            error: combo.error,
          })) ?? null,
        }))
        .catch(() => null);
      console.error(`[runner] timed out after ${timeoutMs} ms; page state:`, JSON.stringify(partial, null, 2));
      throw error;
    }

    const result = await page.evaluate(() => window.__HARNESS_RESULT__);
    const pageError = await page.evaluate(() => window.__HARNESS_ERROR__ ?? null);
    await context.close();
    return { result, pageError, consoleLines, startedAt, headless };
  } finally {
    await browser.close();
  }
}

async function main() {
  await mkdir(RESULTS_DIR, { recursive: true });
  const serverLogPath = join(RESULTS_DIR, `dev-server-${stamp()}.log`);
  const serverLog = createWriteStream(serverLogPath);
  // Make sure public/ort is populated even when the npm predev hook never ran.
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
  const server = spawn(process.execPath, [viteBin, '--host', '127.0.0.1', '--port', '5273', '--strictPort'], {
    cwd: PROJECT_ROOT,
    env: { ...process.env, NO_COLOR: '1' },
    stdio: ['ignore', 'pipe', 'pipe'],
  });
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

  try {
    const ready = await waitForServer();
    if (!ready) throw new Error(`vite dev server did not become ready (log: ${serverLogPath})`);
    console.log(`[runner] dev server ready at ${BASE_URL}`);

    const modes = forceHeadful ? [false] : [true, false];
    const attempts = [];
    for (const headless of modes) {
      const label = headless ? 'headless' : 'headful';
      console.log(`[runner] launching Chrome (${label}) ...`);
      const attempt = await runOnce(headless, label);
      attempt.label = label;
      attempts.push(attempt);

      const webgpuCombo = attempt.result?.combos?.find((combo) => combo.backendRequested === 'webgpu');
      // Only a *genuine* adapter absence justifies a headful retry; a failed
      // session on a present adapter must be reported, not papered over.
      const adapterMissing = Boolean(
        webgpuCombo && webgpuCombo.status === 'unavailable' && webgpuCombo.webgpuProbe?.available === false,
      );
      console.log(
        `[runner] ${label}: webgpu combo = ${webgpuCombo ? webgpuCombo.status : 'n/a'}` +
          (webgpuCombo ? ` (adapter ${webgpuCombo.webgpuProbe?.available ? 'ok' : 'missing'}${webgpuCombo.error ? `, ${webgpuCombo.error}` : ''})` : ''),
      );

      if (!adapterMissing || forceHeadful) break;
      console.log('[runner] headless Chrome has no WebGPU adapter; retrying headful for real GPU numbers');
    }

    const primary = attempts[attempts.length - 1];
    const stampId = stamp();
    const files = [];
    for (const attempt of attempts) {
      const jsonPath = join(RESULTS_DIR, `harness-${attempt.label}-${stampId}.json`);
      await writeFile(
        jsonPath,
        JSON.stringify(
          {
            mode: attempt.label,
            headless: attempt.headless,
            startedAt: attempt.startedAt.toISOString(),
            pageError: attempt.pageError,
            result: attempt.result,
            console: attempt.consoleLines,
          },
          null,
          2,
        ),
        'utf8',
      );
      files.push(jsonPath);
    }

    const logPath = join(RESULTS_DIR, `console-${stampId}.log`);
    await writeFile(logPath, primary.consoleLines.join('\n'), 'utf8');

    console.log('[runner] artifacts:');
    for (const file of files) console.log(`  - ${file}`);
    console.log(`  - ${logPath}`);
    console.log(`  - ${serverLogPath}`);

    const summary = primary.result.combos.map((combo) => {
      const stress = combo.stress;
      return `${combo.id}: ${combo.status}` +
        (stress
          ? ` | infer ${stress.infer.mean.toFixed(2)}ms p95 ${stress.infer.p95.toFixed(2)}ms` +
            ` | total ${stress.total.mean.toFixed(2)}ms | fps ${stress.fps.toFixed(1)}`
          : '') +
        (combo.accuracy
          ? ` | maxCoordDev ${combo.accuracy.comparison.summary.maxCoordDevPx.toFixed(3)}px`
          : '');
    });
    console.log('[runner] summary:');
    for (const line of summary) console.log(`  ${line}`);
    if (primary.pageError) console.error(`[runner] page error: ${primary.pageError}`);
  } finally {
    shutdown();
    serverLog.end();
    await sleep(300);
  }
}

main().catch((error) => {
  console.error(`[runner] FAILED: ${error.stack ?? error.message}`);
  process.exitCode = 1;
});
