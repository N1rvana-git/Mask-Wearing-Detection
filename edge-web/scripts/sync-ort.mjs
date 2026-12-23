#!/usr/bin/env node
/**
 * Self-host the ONNX Runtime Web WASM runtime.
 *
 * Copies `node_modules/onnxruntime-web/dist/*.wasm` and `*.mjs` into
 * `edge-web/public/ort/`, so the engine can set
 *   ort.env.wasm.wasmPaths = '/ort/'
 * and never touch an external CDN.
 *
 * Runs from `postinstall`, `predev` and `prebuild`. Exits non-zero when the
 * runtime is missing so a broken install cannot silently ship.
 */
import { mkdir, readdir, rm, stat, copyFile } from 'node:fs/promises';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const projectRoot = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const sourceDir = join(projectRoot, 'node_modules', 'onnxruntime-web', 'dist');
const targetDir = join(projectRoot, 'public', 'ort');
// The Emscripten runtime artifacts (`ort-wasm-simd-threaded[.jsep|.asyncify].{mjs,wasm}`)
// plus the WebGPU+WASM entry bundle that the engine loads as a *static* ESM from
// `/ort/` (bypassing Vite's module graph, which otherwise rewrites ONNX Runtime's
// internal dynamic import of the wasm loader into `?import` and gets it rejected).
const WANTED = /^(ort-wasm-.*\.(wasm|mjs)|ort\.webgpu\.min\.mjs)$/;

async function main() {
  let entries;
  try {
    entries = await readdir(sourceDir);
  } catch {
    console.error(`[sync-ort] FAIL source runtime not found: ${sourceDir}`);
    console.error('[sync-ort] run `npm install` first.');
    process.exitCode = 1;
    return;
  }

  const files = entries.filter((name) => WANTED.test(name)).sort();
  if (files.length === 0) {
    console.error(`[sync-ort] FAIL no *.wasm / *.mjs under ${sourceDir}`);
    process.exitCode = 1;
    return;
  }

  await rm(targetDir, { recursive: true, force: true });
  await mkdir(targetDir, { recursive: true });

  let total = 0;
  const copied = [];
  for (const name of files) {
    const from = join(sourceDir, name);
    const to = join(targetDir, name);
    await copyFile(from, to);
    const { size } = await stat(to);
    total += size;
    copied.push({ name, bytes: size });
  }

  console.log(`[sync-ort] source : ${sourceDir}`);
  console.log(`[sync-ort] target : ${targetDir}`);
  console.log(`[sync-ort] copied : ${copied.length} file(s), ${(total / 1024).toFixed(1)} KiB`);
  for (const file of copied) {
    console.log(`[sync-ort]   - ${file.name} (${file.bytes} bytes)`);
  }
}

await main();
