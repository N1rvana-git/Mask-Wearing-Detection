#!/usr/bin/env node
/**
 * Phase 5 - minimal, Vite-free static origin that reproduces the Nginx contract.
 *
 * This is *not* a dev server: it serves an already-built `edge-web/dist/` with
 * zero Vite middleware, so a Playwright smoke can prove that the production
 * package works when it is handed to plain Nginx. The header/MIME/cache rules
 * below mirror `deployment/nginx/default.conf` one-to-one:
 *
 *   * COOP `same-origin` + COEP `require-corp` + CORP `same-origin` on every
 *     static response (required for SharedArrayBuffer / multi-thread WASM);
 *   * `.wasm` -> `application/wasm`, `.mjs`/`.js` -> `text/javascript`;
 *   * `index.html`/`*.html` -> `no-cache`;
 *   * `/assets/` -> `public, max-age=31536000, immutable`;
 *   * `/ort/`, `/models/` -> `public, max-age=2592000`;
 *   * `/golden/` -> `no-store` (frozen fixtures, never cached).
 *
 * Usage:
 *   node scripts/serve-static.mjs --root dist --port 4173 [--host 127.0.0.1] [--log]
 */
import { createReadStream } from 'node:fs';
import { stat } from 'node:fs/promises';
import { createServer } from 'node:http';
import { extname, join, normalize, resolve, sep } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const argv = process.argv.slice(2);
const argValue = (flag, fallback) => {
  const index = argv.indexOf(flag);
  return index >= 0 && argv[index + 1] ? argv[index + 1] : fallback;
};
const HOST = argValue('--host', '127.0.0.1');
const PORT = Number(argValue('--port', '4173'));
const ROOT = resolve(argValue('--root', resolve(fileURLToPath(new URL('..', import.meta.url)), 'dist')));
const LOG = argv.includes('--log');

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.map': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm',
  '.onnx': 'application/octet-stream',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.png': 'image/png',
  '.svg': 'image/svg+xml',
  '.ico': 'image/x-icon',
  '.txt': 'text/plain; charset=utf-8',
  '.webmanifest': 'application/manifest+json',
};

const ISOLATION_HEADERS = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
  'Cross-Origin-Resource-Policy': 'same-origin',
};

function cacheControl(pathname) {
  if (pathname.startsWith('/assets/')) return 'public, max-age=31536000, immutable';
  if (pathname.startsWith('/ort/')) return 'public, max-age=2592000';
  if (pathname.startsWith('/models/')) return 'public, max-age=2592000';
  if (pathname.startsWith('/golden/')) return 'no-store';
  if (pathname.endsWith('.html') || pathname === '/') return 'no-cache';
  return 'no-cache';
}

function applyHeaders(res, pathname, size) {
  for (const [name, value] of Object.entries(ISOLATION_HEADERS)) res.setHeader(name, value);
  res.setHeader('Content-Type', MIME[extname(pathname).toLowerCase()] ?? 'application/octet-stream');
  res.setHeader('Content-Length', String(size));
  res.setHeader('Cache-Control', cacheControl(pathname));
  res.setHeader('X-Content-Type-Options', 'nosniff');
  res.setHeader('Referrer-Policy', 'no-referrer-when-downgrade');
  res.setHeader('Accept-Ranges', 'bytes');
}

function safePath(pathname) {
  // decodeURIComponent can throw on a malformed %-sequence: answer 400 upstream.
  const decoded = decodeURIComponent(pathname);
  const normalized = normalize(decoded).replace(/^([/\\])+/, '');
  if (normalized.includes('..')) return null;
  const full = resolve(ROOT, normalized || 'index.html');
  if (full !== ROOT && !full.startsWith(ROOT + sep)) return null;
  return full;
}

function sendText(res, status, message) {
  res.statusCode = status;
  res.setHeader('Content-Type', 'text/plain; charset=utf-8');
  res.setHeader('Cache-Control', 'no-store');
  for (const [name, value] of Object.entries(ISOLATION_HEADERS)) res.setHeader(name, value);
  res.end(`${message}\n`);
}

async function serveFile(req, res, filePath, pathname) {
  let info;
  try {
    info = await stat(filePath);
  } catch {
    sendText(res, 404, 'not found');
    return;
  }
  if (!info.isFile()) {
    sendText(res, 404, 'not found');
    return;
  }

  const range = req.headers.range;
  if (range && /^bytes=\d*-\d*$/.test(range)) {
    const [startRaw, endRaw] = range.slice(6).split('-');
    let start = startRaw === '' ? info.size - Number(endRaw) : Number(startRaw);
    let end = endRaw === '' || startRaw === '' ? info.size - 1 : Number(endRaw);
    start = Math.max(0, start);
    end = Math.min(info.size - 1, end);
    if (start > end) {
      res.statusCode = 416;
      res.setHeader('Content-Range', `bytes */${info.size}`);
      res.end();
      return;
    }
    applyHeaders(res, pathname, end - start + 1);
    res.statusCode = 206;
    res.setHeader('Content-Range', `bytes ${start}-${end}/${info.size}`);
    if (req.method === 'HEAD') {
      res.end();
      return;
    }
    createReadStream(filePath, { start, end }).pipe(res);
    return;
  }

  applyHeaders(res, pathname, info.size);
  res.statusCode = 200;
  if (req.method === 'HEAD') {
    res.end();
    return;
  }
  createReadStream(filePath).pipe(res);
}

const server = createServer(async (req, res) => {
  const started = Date.now();
  try {
    if (req.method !== 'GET' && req.method !== 'HEAD') {
      sendText(res, 405, 'method not allowed');
      return;
    }
    const rawUrl = req.url ?? '/';
    const pathname = new URL(rawUrl, `http://${HOST}:${PORT}`).pathname;
    const filePath = safePath(pathname);
    if (filePath === null) {
      sendText(res, 403, 'forbidden');
      return;
    }

    let target = filePath;
    const info = await stat(target).catch(() => null);
    if (info?.isDirectory()) target = join(target, 'index.html');
    const isFile = await stat(target)
      .then((entry) => entry.isFile())
      .catch(() => false);
    // Nginx `try_files $uri $uri/ /index.html` equivalent: only HTML navigations
    // fall back to the SPA entry, never an asset request.
    if (!isFile) {
      const acceptsHtml = (req.headers.accept ?? '').includes('text/html');
      if (acceptsHtml && !extname(pathname)) {
        target = join(ROOT, 'index.html');
        await serveFile(req, res, target, '/index.html');
      } else {
        sendText(res, 404, 'not found');
      }
    } else {
      await serveFile(req, res, target, pathname);
    }
  } catch (error) {
    console.error(`[static] ${req.method} ${req.url} failed: ${error.message}`);
    if (!res.headersSent) sendText(res, 500, 'internal error');
    else res.destroy();
  } finally {
    if (LOG) console.log(`[static] ${res.statusCode} ${req.method} ${req.url} ${Date.now() - started}ms`);
  }
});

// Only listen when executed directly, so tests can import the helper if needed.
const isEntryPoint = process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href;
if (isEntryPoint) {
  if (!Number.isInteger(PORT) || PORT <= 0) {
    console.error(`[static] invalid --port ${PORT}`);
    process.exit(1);
  }
  server.listen(PORT, HOST, () => {
    console.log(`[static] serving ${ROOT}`);
    console.log(`[static] http://${HOST}:${PORT}/  (COOP/COEP/CORP, wasm/mjs MIME, nginx cache rules)`);
  });
  const shutdown = () => server.close(() => process.exit(0));
  process.on('SIGINT', shutdown);
  process.on('SIGTERM', shutdown);
} else {
  console.error('[static] this script is meant to be executed directly: node scripts/serve-static.mjs');
  process.exit(1);
}
