#!/usr/bin/env node
/**
 * Phase 5 - assemble the self-contained production static package.
 *
 * `vite build` alone is *not* deployable to plain Nginx: `/models/` and
 * `/golden/` are served in dev by the `edge-static-artifacts` middleware in
 * `vite.config.ts`, and `/ort/` must be a same-origin, byte-identical copy of
 * the ONNX Runtime runtime. This script closes that gap:
 *
 *   1. runs `scripts/sync-ort.mjs` + `vite build`;
 *   2. copies the *frozen* production models (fp16 + fp32_sim, never int8_qdq
 *      unless `--with-int8` is passed for the Phase 3 harness) into
 *      `dist/models/`;
 *   3. copies the ORT runtime into `dist/ort/` (Vite also copies `public/`,
 *      this step removes any drift and proves the bytes);
 *   4. copies the golden sample + expected.json into `dist/golden/` so
 *      `/harness.html` and `runSampleOnce()` keep working without Vite
 *      (`--no-golden` drops them for the smallest possible package);
 *   5. verifies every copied model/golden SHA256 against
 *      `artifacts/golden_v2/expected.json` and re-reads the sources afterwards to
 *      prove the copy was read-only;
 *   6. prints a full `dist/` inventory (count / bytes / total MiB) and writes
 *      it to `results/phase5/dist-manifest.{txt,json}` plus
 *      `dist/release-manifest.json`.
 *
 * Usage:
 *   node scripts/bundle-dist.mjs                 # default production package
 *   node scripts/bundle-dist.mjs --skip-build    # reuse an existing dist/
 *   node scripts/bundle-dist.mjs --with-int8     # Phase 3 harness INT8 combo
 *   node scripts/bundle-dist.mjs --no-golden     # minimum static package
 *   node scripts/bundle-dist.mjs --keep-sourcemaps
 */
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync } from 'node:fs';
import { copyFile, mkdir, readFile, readdir, rm, stat, writeFile } from 'node:fs/promises';import { dirname, join, relative, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

const PROJECT_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const REPO_ROOT = resolve(PROJECT_ROOT, '..');
const DIST_DIR = join(PROJECT_ROOT, 'dist');
const RESULTS_DIR = join(PROJECT_ROOT, 'results', 'phase5');
const EDGE_DIR = join(REPO_ROOT, 'artifacts', 'edge_v2');
const GOLDEN_DIR = join(REPO_ROOT, 'artifacts', 'golden_v2');

const argv = process.argv.slice(2);
const skipBuild = argv.includes('--skip-build');
const withInt8 = argv.includes('--with-int8');
const noGolden = argv.includes('--no-golden');
const keepSourcemaps = argv.includes('--keep-sourcemaps');

/** The only two models the product is allowed to route to (modelConfig.ts). */
const PRODUCTION_MODELS = ['fp16', 'fp32_sim'];

function fail(message) {
  console.error(`[bundle] FAIL ${message}`);
  process.exitCode = 1;
  throw Object.assign(new Error(message), { alreadyLogged: true });
}

function mib(bytes) {
  return `${(bytes / 1048576).toFixed(2)} MiB`;
}

function kib(bytes) {
  return `${(bytes / 1024).toFixed(1)} KiB`;
}

async function sha256File(filePath) {
  const hash = createHash('sha256');
  hash.update(await readFile(filePath));
  return hash.digest('hex');
}

async function walk(dir) {
  const out = [];
  for (const entry of await readdir(dir, { withFileTypes: true })) {
    const full = join(dir, entry.name);
    if (entry.isDirectory()) out.push(...(await walk(full)));
    else if (entry.isFile()) out.push(full);
  }
  return out.sort();
}

async function copyVerified(source, target, expectedSha, label) {
  const before = await sha256File(source);
  if (expectedSha && before !== expectedSha) {
    fail(`${label}: source SHA256 ${before} != expected ${expectedSha} (${source})`);
  }
  await copyFile(source, target);
  const after = await sha256File(source);
  const copied = await sha256File(target);
  if (before !== after) fail(`${label}: source changed during copy (${source}) - read-only contract violated`);
  if (copied !== before) fail(`${label}: copy mismatch ${copied} != source ${before}`);
  const { size } = await stat(target);
  console.log(`[bundle]   + ${relative(DIST_DIR, target)}  ${size} B  sha256=${copied}`);
  return { name: relative(DIST_DIR, target).split(sep).join('/'), bytes: size, sha256: copied };
}

function runNode(args, label) {
  const result = spawnSync(process.execPath, args, {
    cwd: PROJECT_ROOT,
    env: { ...process.env, NO_COLOR: '1' },
    encoding: 'utf8',
  });
  if (result.stdout) process.stdout.write(result.stdout);
  if (result.stderr) process.stderr.write(result.stderr);
  if (result.status !== 0) fail(`${label} exited with code ${result.status}`);
}

async function main() {
  await mkdir(RESULTS_DIR, { recursive: true });
  const startedAt = Date.now();

  // 0. Source-of-truth golden manifest (never modified).
  const expectedPath = join(GOLDEN_DIR, 'expected.json');
  if (!existsSync(expectedPath)) fail(`missing ${expectedPath}`);
  const expected = JSON.parse(await readFile(expectedPath, 'utf8'));
  const expectedModels = expected.models ?? {};
  const imageSha = expected.image?.sha256;

  // 1. Build. `sync-ort` is also a vite `prebuild` hook, but run it explicitly
  //    so a stale public/ort/ can never leak into the release.
  if (!skipBuild) {
    console.log('[bundle] step 1/4: sync ORT runtime + vite build');
    runNode([join(PROJECT_ROOT, 'scripts', 'sync-ort.mjs')], 'sync-ort');
    runNode([join(PROJECT_ROOT, 'node_modules', 'vite', 'bin', 'vite.js'), 'build'], 'vite build');
  } else {
    console.log('[bundle] step 1/4: --skip-build, reusing dist/');
  }
  if (!existsSync(join(DIST_DIR, 'index.html'))) fail('dist/index.html is missing - build first');

  // 2. ORT runtime: remove Vite's public/ copy first, then re-copy file by file
  //    so dist/ort/ is exactly the public surface (no stale hashed leftovers).
  console.log('[bundle] step 2/4: freeze dist/ort from public/ort');
  const ortSource = join(PROJECT_ROOT, 'public', 'ort');
  if (!existsSync(ortSource)) fail('public/ort is missing - run scripts/sync-ort.mjs');
  const ortFiles = (await readdir(ortSource)).sort();
  if (ortFiles.length === 0) fail('public/ort is empty');
  await rm(join(DIST_DIR, 'ort'), { recursive: true, force: true });
  await mkdir(join(DIST_DIR, 'ort'), { recursive: true });
  const ortManifest = [];
  for (const name of ortFiles) {
    ortManifest.push(await copyVerified(join(ortSource, name), join(DIST_DIR, 'ort', name), null, `ort/${name}`));
  }

  // 3. Frozen ONNX models. INT8 is deliberately excluded: Phase 3 measured its
  //    N_mask class flipping to R_mask under bilinear resampling.
  console.log('[bundle] step 3/4: freeze dist/models');
  await rm(join(DIST_DIR, 'models'), { recursive: true, force: true });
  await mkdir(join(DIST_DIR, 'models'), { recursive: true });
  const modelManifest = [];
  for (const variant of PRODUCTION_MODELS) {
    const entry = expectedModels[variant];
    if (!entry) fail(`expected.json has no models.${variant}`);
    const fileName = entry.file.split('/').pop();
    const source = join(EDGE_DIR, fileName);
    if (!existsSync(source)) fail(`missing frozen model ${source}`);
    const { size } = await stat(source);
    if (entry.bytes !== undefined && entry.bytes !== size) {
      fail(`${fileName}: size ${size} != expected.json bytes ${entry.bytes}`);
    }
    modelManifest.push(
      await copyVerified(source, join(DIST_DIR, 'models', fileName), entry.sha256, `models/${fileName}`),
    );
  }
  if (withInt8) {
    const entry = expectedModels.int8_qdq;
    const fileName = entry.file.split('/').pop();
    modelManifest.push(
      await copyVerified(join(EDGE_DIR, fileName), join(DIST_DIR, 'models', fileName), entry.sha256, `models/${fileName}`),
    );
    console.log('[bundle]   ! --with-int8: the excluded Phase 3 harness variant was copied');
  } else {
    console.log('[bundle]   - yolo11n_mask_int8_qdq.onnx excluded (default production route)');
  }

  // 4. Golden sample for `/harness.html` and `runSampleOnce()`.
  console.log(`[bundle] step 4/4: golden fixtures ${noGolden ? '(skipped: --no-golden)' : ''}`);
  await rm(join(DIST_DIR, 'golden'), { recursive: true, force: true });
  const goldenManifest = [];
  if (!noGolden) {
    await mkdir(join(DIST_DIR, 'golden'), { recursive: true });
    goldenManifest.push(
      await copyVerified(join(GOLDEN_DIR, 'sample.jpg'), join(DIST_DIR, 'golden', 'sample.jpg'), imageSha, 'golden/sample.jpg'),
    );
    goldenManifest.push(
      await copyVerified(
        expectedPath,
        join(DIST_DIR, 'golden', 'expected.json'),
        null,
        'golden/expected.json',
      ),
    );
    // expected.json is not inside its own manifest; validate it against the
    // sibling MANIFEST.sha256, which is the frozen golden contract.
    const manifestText = await readFile(join(GOLDEN_DIR, 'MANIFEST.sha256'), 'utf8');
    for (const line of manifestText.trim().split(/\r?\n/)) {
      const [sha, name] = line.trim().split(/\s+/);
      if (!sha || !name) continue;
      const target = join(GOLDEN_DIR, name);
      if (!existsSync(target)) continue;
      const actual = await sha256File(target);
      if (actual !== sha) fail(`golden/${name}: ${actual} != MANIFEST.sha256 ${sha}`);
    }
    console.log('[bundle]   golden fixtures match MANIFEST.sha256');
  }

  // 5. Drop source maps from the release unless explicitly requested: they add
  //    ~350 KiB and expose the TypeScript sources. `vite build` still emits them
  //    (Phase 3/4 debugging), the release assembly is what strips them.
  if (!keepSourcemaps) {
    const maps = (await walk(DIST_DIR)).filter((file) => file.endsWith('.map'));
    for (const map of maps) await rm(map);
    console.log(`[bundle] stripped ${maps.length} source map(s) from the release (--keep-sourcemaps to retain)`);
  }

  // 6. Machine-readable release manifest (inside dist, so ops can diff a deploy).
  const releaseManifest = {
    schemaVersion: 1,
    generatedAt: new Date().toISOString(),
    profile: {
      int8: withInt8,
      golden: !noGolden,
      sourcemaps: keepSourcemaps,
      builtInThisRun: !skipBuild,
    },
    contract: {
      crossOriginIsolation: ['Cross-Origin-Opener-Policy: same-origin', 'Cross-Origin-Embedder-Policy: require-corp'],
      mime: { '.wasm': 'application/wasm', '.mjs': 'text/javascript' },
      source: 'artifacts/golden_v2/expected.json',
    },
    models: modelManifest,
    ort: ortManifest,
    golden: goldenManifest,
  };
  await writeFile(join(DIST_DIR, 'release-manifest.json'), `${JSON.stringify(releaseManifest, null, 2)}\n`, 'utf8');

  // 6. Full inventory after every file (including the manifest) is in place.
  const files = await walk(DIST_DIR);
  const inventory = [];
  let total = 0;
  for (const file of files) {
    const { size } = await stat(file);
    total += size;
    inventory.push({ path: relative(DIST_DIR, file).split(sep).join('/'), bytes: size });
  }
  const largest = [...inventory].sort((a, b) => b.bytes - a.bytes).slice(0, 8);

  const lines = [];
  lines.push('=== edge-web production static package (dist/) ===');
  lines.push(`generated : ${releaseManifest.generatedAt}`);
  lines.push(`profile   : int8=${withInt8} golden=${!noGolden} maps=${keepSourcemaps} build=${!skipBuild}`);
  lines.push(`files     : ${inventory.length}`);
  lines.push(`total     : ${total} B (${mib(total)})`);
  lines.push('');
  lines.push('path'.padEnd(72) + 'bytes'.padStart(12));
  lines.push('-'.repeat(84));
  for (const item of inventory) lines.push(item.path.padEnd(72) + String(item.bytes).padStart(12));
  lines.push('-'.repeat(84));
  lines.push('largest 8:');
  for (const item of largest) lines.push(`  ${item.path}  ${item.bytes} B (${mib(item.bytes)})`);
  lines.push('');
  lines.push('frozen model SHA256 (verified against artifacts/golden_v2/expected.json):');
  for (const model of modelManifest) lines.push(`  ${model.sha256}  ${model.name}  ${model.bytes} B`);
  lines.push('');
  lines.push(`elapsed   : ${((Date.now() - startedAt) / 1000).toFixed(1)} s`);

  const text = lines.join('\n');
  console.log(`\n${text}`);
  await writeFile(join(RESULTS_DIR, 'dist-manifest.txt'), `${text}\n`, 'utf8');
  await writeFile(
    join(RESULTS_DIR, 'dist-manifest.json'),
    `${JSON.stringify({ ...releaseManifest, inventory, totalBytes: total, totalMiB: total / 1048576 }, null, 2)}\n`,
    'utf8',
  );
  console.log(`[bundle] OK ${inventory.length} files, ${kib(total)} (${mib(total)})`);
  console.log(`[bundle] manifest: ${join(RESULTS_DIR, 'dist-manifest.txt')}`);
}

main().catch((error) => {
  if (!process.exitCode) process.exitCode = 1;
  if (!error?.alreadyLogged) console.error(error?.stack ?? error);
});
