#!/usr/bin/env node
/**
 * Phase 5 - end-to-end WebSocket smoke through the real Nginx proxy.
 *
 * Nginx `nginx -t` only proves syntax; the subagent smoke proved Upgrade
 * forwarding with a fake backend. This script proves the *complete* path:
 *
 *   Node ws client -> Nginx :18080/ws -> FastAPI /ws -> detection -> result
 *
 * It uses the built-in `WebSocket` (Node >= 22) and the frozen golden_v2 image, so
 * no extra dependency is required.
 *
 * Usage:
 *   node scripts/phase5_ws_smoke.mjs [--url ws://127.0.0.1:18080/ws]
 */
import { readFile, writeFile, mkdir } from 'node:fs/promises';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const PROJECT_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const RESULTS_DIR = join(PROJECT_ROOT, 'edge-web', 'results', 'phase5');
const arg = process.argv.find((item) => item.startsWith('--url='));
const URL = arg ? arg.slice('--url='.length) : 'ws://127.0.0.1:18080/ws';
const SAMPLE = join(PROJECT_ROOT, 'artifacts', 'golden_v2', 'sample.jpg');
const stamp = new Date().toISOString().replace(/[:.]/g, '-');

function waitForMessage(socket, predicate, timeoutMs, label) {
  return new Promise((resolvePromise, reject) => {
    const timer = setTimeout(() => reject(new Error(`${label}: timed out after ${timeoutMs} ms`)), timeoutMs);
    const onMessage = (event) => {
      const text = typeof event.data === 'string' ? event.data : Buffer.from(event.data).toString('utf8');
      let payload;
      try {
        payload = JSON.parse(text);
      } catch {
        return;
      }
      if (!predicate(payload)) return;
      clearTimeout(timer);
      socket.removeEventListener('message', onMessage);
      resolvePromise(payload);
    };
    socket.addEventListener('message', onMessage);
  });
}

async function main() {
  await mkdir(RESULTS_DIR, { recursive: true });
  const image = (await readFile(SAMPLE)).toString('base64');
  const socket = new WebSocket(URL);
  const events = [];

  try {
    await new Promise((resolvePromise, reject) => {
      const timer = setTimeout(() => reject(new Error('open timed out')), 15_000);
      socket.addEventListener('open', () => {
        clearTimeout(timer);
        resolvePromise();
      });
      socket.addEventListener('error', (event) => {
        clearTimeout(timer);
        reject(new Error(`socket error: ${event?.message ?? 'unknown'}`));
      });
    });

    const pongWaiter = waitForMessage(socket, (payload) => payload.type === 'pong', 15_000, 'ping/pong');
    socket.send(JSON.stringify({ type: 'ping' }));
    const pong = await pongWaiter;
    events.push({ step: 'ping', response: pong });

    const resultWaiter = waitForMessage(socket, (payload) => payload.type === 'result', 120_000, 'frame/result');
    const sentAt = Date.now();
    socket.send(JSON.stringify({ type: 'frame', payload: image }));
    const result = await resultWaiter;
    events.push({
      step: 'frame',
      roundTripMs: Date.now() - sentAt,
      detection_count: result.detection_count,
      classes: (result.detections ?? []).map((item) => item.class_name),
      image_shape: result.image_shape,
      inference_time: result.inference_time,
    });

    const checks = [
      { name: 'WebSocket handshake through Nginx succeeded', ok: true, detail: URL },
      { name: 'ping -> pong', ok: pong.type === 'pong', detail: JSON.stringify(pong) },
      {
        name: 'frame -> result with detections',
        ok: result.type === 'result' && (result.detection_count ?? 0) >= 1,
        detail: `${result.detection_count} detections, ${events.at(-1).roundTripMs} ms`,
      },
      {
        name: 'result payload carries boxes/classes',
        ok: (result.detections ?? []).every((item) => item.bbox && item.class_name),
        detail: `${(result.detections ?? []).length} boxes`,
      },
      {
        name: 'result payload carries image_shape',
        ok: Array.isArray(result.image_shape) && result.image_shape.length === 3,
        detail: JSON.stringify(result.image_shape),
      },
    ];
    const failed = checks.filter((check) => !check.ok);
    const lines = [
      '=== WebSocket end-to-end through Nginx ===',
      `url     : ${URL}`,
      `image   : ${SAMPLE}`,
      '',
      ...checks.map((check) => `${check.ok ? 'PASS' : 'FAIL'}  ${check.name}  (${check.detail})`),
      '',
      `result  : ${failed.length === 0 ? `PASS (${checks.length}/${checks.length})` : `FAIL (${failed.length}/${checks.length})`}`,
    ];
    const text = lines.join('\n');
    console.log(text);
    await writeFile(join(RESULTS_DIR, `phase5-ws-smoke-${stamp}.txt`), `${text}\n`, 'utf8');
    await writeFile(
      join(RESULTS_DIR, `phase5-ws-smoke-${stamp}.json`),
      `${JSON.stringify({ url: URL, events, checks, passed: failed.length === 0 }, null, 2)}\n`,
      'utf8',
    );
    if (failed.length > 0) process.exitCode = 1;
  } finally {
    socket.close();
  }
}

main().catch((error) => {
  console.error(`[ws] FAILED: ${error.stack ?? error.message}`);
  process.exitCode = 1;
});
