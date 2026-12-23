import { createReadStream, statSync } from 'node:fs';
import type { IncomingMessage, ServerResponse } from 'node:http';
import { extname, join, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vitest/config';
import type { PluginOption } from 'vite';

const PROJECT_ROOT = fileURLToPath(new URL('.', import.meta.url));
const REPO_ROOT = resolve(PROJECT_ROOT, '..');

/**
 * Cross-origin isolation is mandatory for `SharedArrayBuffer`, which ORT Web
 * needs for multi-threaded (SIMD + pthread) WASM. Without it the engine is
 * pinned to `numThreads = 1`.
 */
const CROSS_ORIGIN_ISOLATION_HEADERS = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
} as const;

const MIME_TYPES: Record<string, string> = {
  '.wasm': 'application/wasm',
  '.mjs': 'text/javascript',
  '.js': 'text/javascript',
  '.json': 'application/json',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.png': 'image/png',
  '.onnx': 'application/octet-stream',
};

interface Mount {
  prefix: string;
  dir: string;
  cacheControl: string;
}

/**
 * Same-origin static surfaces, served by raw file streaming:
 *
 *   /ort/     -> edge-web/public/ort/       (ORT WASM runtime, self-hosted by scripts/sync-ort.mjs)
 *   /models/  -> artifacts/edge_v2/          (clean-data v2 ONNX variants, never modified)
 *   /golden/  -> artifacts/golden_v2/        (v2 sample.jpg + expected.json, never modified)
 *
 * Why a custom middleware instead of `public/` + Vite's static handler: in dev,
 * ORT dynamic-imports `ort-wasm-simd-threaded.asyncify.mjs` from `wasmPaths`,
 * and Vite rewrites that import to `...mjs?import`. Vite then refuses to serve a
 * module that lives under `publicDir` (HTTP 500), which breaks WASM/WebGPU init.
 * Answering the request before Vite's internal middlewares (and ignoring the
 * `?import` marker) keeps `wasmPaths = '/ort/'` working in both dev and preview.
 */
function staticArtifactsPlugin(): PluginOption {
  const mounts: Mount[] = [
    { prefix: '/ort/', dir: join(PROJECT_ROOT, 'public', 'ort'), cacheControl: 'public, max-age=86400' },
    { prefix: '/models/', dir: join(REPO_ROOT, 'artifacts', 'edge_v2'), cacheControl: 'no-store' },
    { prefix: '/golden/', dir: join(REPO_ROOT, 'artifacts', 'golden_v2'), cacheControl: 'no-store' },
  ];

  const middleware = (req: IncomingMessage, res: ServerResponse, next: (err?: unknown) => void): void => {
    const rawUrl = req.url ?? '/';
    const pathname = decodeURIComponent(new URL(rawUrl, 'http://localhost').pathname);
    const mount = mounts.find((candidate) => pathname.startsWith(candidate.prefix));
    if (!mount) {
      next();
      return;
    }

    const name = pathname.slice(mount.prefix.length);
    // Flat file names only: no nesting, no traversal, no absolute paths.
    if (name === '' || name.includes('/') || name.includes('\\') || name.includes('..')) {
      res.statusCode = 404;
      res.end('not found');
      return;
    }

    const filePath = resolve(mount.dir, name);
    if (!filePath.startsWith(mount.dir + sep)) {
      res.statusCode = 403;
      res.end('forbidden');
      return;
    }

    let size: number;
    try {
      const info = statSync(filePath);
      if (!info.isFile()) throw new Error('not a file');
      size = info.size;
    } catch {
      res.statusCode = 404;
      res.end('not found');
      return;
    }

    res.setHeader('Content-Type', MIME_TYPES[extname(filePath).toLowerCase()] ?? 'application/octet-stream');
    res.setHeader('Content-Length', String(size));
    res.setHeader('Cache-Control', mount.cacheControl);
    // Worker/script subresources under `COEP: require-corp` must carry the
    // isolation headers themselves; Vite's `server.headers` middleware never sees
    // these requests because this handler answers them first.
    for (const [header, value] of Object.entries(CROSS_ORIGIN_ISOLATION_HEADERS)) {
      res.setHeader(header, value);
    }
    res.setHeader('Cross-Origin-Resource-Policy', 'same-origin');

    if (req.method === 'HEAD') {
      res.statusCode = 200;
      res.end();
      return;
    }
    if (req.method !== 'GET') {
      res.statusCode = 405;
      res.end('method not allowed');
      return;
    }

    res.statusCode = 200;
    createReadStream(filePath).pipe(res);
  };

  return {
    name: 'edge-static-artifacts',
    // Both hooks run *before* the internal middlewares, so `?import` requests to
    // /ort/ never reach Vite's public-dir guard.
    configureServer(server) {
      server.middlewares.use(middleware);
    },
    configurePreviewServer(server) {
      server.middlewares.use(middleware);
    },
  };
}

export default defineConfig({
  root: PROJECT_ROOT,
  plugins: [staticArtifactsPlugin()],
  server: {
    host: '127.0.0.1',
    port: 5273,
    strictPort: true,
    headers: CROSS_ORIGIN_ISOLATION_HEADERS,
  },
  preview: {
    host: '127.0.0.1',
    port: 4273,
    strictPort: true,
    headers: CROSS_ORIGIN_ISOLATION_HEADERS,
  },
  // onnxruntime-web ships pre-minified ESM bundles that resolve their own
  // worker/wasm assets at runtime; pre-bundling them breaks `import.meta.url`.
  optimizeDeps: {
    exclude: ['onnxruntime-web', 'onnxruntime-web/webgpu'],
  },
  // The inference Worker is a real ES module (it imports the engine modules),
  // so both dev and production must emit/instantiate it as one.
  worker: {
    format: 'es',
  },
  build: {
    target: 'es2022',
    sourcemap: true,
    rollupOptions: {
      // Two entries: the Phase 4 interaction app and the preserved Phase 3
      // harness (`/harness.html`), so `vite preview` serves both.
      input: {
        index: resolve(PROJECT_ROOT, 'index.html'),
        harness: resolve(PROJECT_ROOT, 'harness.html'),
      },
    },
  },
  test: {
    environment: 'node',
    include: ['tests/**/*.test.ts'],
    reporters: ['verbose'],
  },
});
