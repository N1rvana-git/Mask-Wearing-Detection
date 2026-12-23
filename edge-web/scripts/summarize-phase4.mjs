#!/usr/bin/env node
/**
 * Render the Phase 4 E2E JSON (`results/phase4-e2e-*.json`) into report tables.
 *
 * Usage:
 *   node scripts/summarize-phase4.mjs results/phase4-e2e-headful-<stamp>.json
 */
import { readFileSync } from 'node:fs';

const path = process.argv[2];
if (!path) {
  console.error('usage: node scripts/summarize-phase4.mjs <phase4-e2e-json>');
  process.exit(1);
}

const payload = JSON.parse(readFileSync(path, 'utf8'));
const num = (value, digits = 2) =>
  typeof value === 'number' && Number.isFinite(value) ? value.toFixed(digits) : '-';
const mib = (bytes) =>
  typeof bytes === 'number' && Number.isFinite(bytes) ? (bytes / 1048576).toFixed(2) : '-';

console.log(`# Phase 4 E2E summary — ${payload.mode} / ${payload.serverMode}`);
console.log('');
console.log(`- startedAt: ${payload.startedAt}`);
console.log(`- duration per backend: ${payload.durationMs} ms @ ${payload.sampleFps} fps requested`);
console.log(`- environment: \`${JSON.stringify(payload.environment)}\``);
console.log('');

console.log('## OffscreenCanvas Worker reconcile (vs artifacts/golden_v2/expected.json)');
console.log('');
console.log(
  '| backend | model | sha256 (matched) | init ms | COI | WASM threads | smoothing | boxes | maxCoordDev px | mean IoU | maxConfDev | classMismatch | tensor Δmean | tensor Δstd | first10 Δmax |',
);
console.log('| --- | --- | --- | ---: | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |');
for (const run of payload.results) {
  const rec = run.reconcile;
  if (!rec) {
    console.log(`| ${run.backend} | — | — | — | — | — | — | — | — | — | — | — | — | — | — |`);
    continue;
  }
  const s = rec.summary;
  console.log(
    `| ${rec.backend} | ${rec.model} | ${rec.image.shaMatches ? 'yes' : 'NO'} | ${num(rec.initMs, 0)} | ${rec.crossOriginIsolated} | ${rec.wasmThreads} | ${rec.smoothingQuality} | ${s.matched}/${s.refCount} | ${num(s.maxCoordDevPx, 3)} | ${num(s.meanIou, 4)} | ${num(s.maxConfDev, 4)} | ${s.classMismatch} | ${rec.tensorDelta ? num(rec.tensorDelta.mean, 8) : '-'} | ${rec.tensorDelta ? num(rec.tensorDelta.std, 8) : '-'} | ${rec.tensorDelta ? num(rec.tensorDelta.first10MaxAbsDiff, 8) : '-'} |`,
  );
}
console.log('');

for (const run of payload.results) {
  const rec = run.reconcile;
  if (!rec) continue;
  console.log(`### Per-box rows — ${run.backend} + ${rec.model}`);
  console.log('');
  console.log('| # | class | expected bbox | Worker bbox | maxΔ px | Δconf | IoU |');
  console.log('| --- | --- | --- | --- | ---: | ---: | ---: |');
  for (const row of rec.rows) {
    const cand = row.candBbox ? `(${row.candBbox.map((value) => value.toFixed(2)).join(', ')})` : '—';
    const ref = row.refBbox ? `(${row.refBbox.map((value) => value.toFixed(2)).join(', ')})` : '—';
    console.log(
      `| ${row.row} | ${row.refClassName ?? row.candClassName}${row.classMatch === false ? ' → ' + row.candClassName : ''} | ${ref} | ${cand} | ${num(row.maxCoordDevPx, 3)} | ${num(row.confDev, 6)} | ${num(row.iou, 4)} |`,
    );
  }
  console.log('');
}

console.log('## 10 s / 30 fps synthetic stream');
console.log('');
console.log(
  '| backend | backend badge | results | sent | dropped (busy/disposed) | inference FPS | UI rAF FPS (mean/min) | rAF interval P95 ms | longtasks | queue depth | heap before→after (MiB) | closed bitmaps / sent | max concurrent pumps |',
);
console.log(
  '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
);
for (const run of payload.results) {
  const stream = run.stream;
  if (!stream) {
    console.log(`| ${run.backend} | — | — | — | — | — | — | — | — | — | — | — | — |`);
    continue;
  }
  const final = stream.finalStats;
  const disposed = stream.release.disposed ?? {};
  console.log(
    `| ${run.backend} | ${stream.ready.backend === 'webgpu' ? 'WebGPU FP16' : 'WASM FP32'} | ${final.results} | ${final.sentFrames} | ${final.drops.total} (${final.drops.busy}/${final.drops.disposed}) | ${num(stream.aggregate.inferenceFpsMean, 1)} | ${num(stream.aggregate.uiFpsMean, 1)} / ${num(stream.aggregate.uiFpsMin, 1)} | ${num(stream.aggregate.rafP95Mean, 2)} | ${final.longTasks.count} (max ${num(final.longTasks.maxMs, 1)} ms) | ${final.queueDepth} | ${mib(stream.memory.heapBeforeBytes)} → ${mib(stream.memory.heapAfterStopBytes)} | ${disposed.closedBitmaps ?? '-'} / ${stream.release.framesSent} | ${disposed.maxConcurrentPumps ?? '-'} |`,
  );
}
console.log('');

console.log('## Per-second samples');
console.log('');
for (const run of payload.results) {
  const stream = run.stream;
  if (!stream) continue;
  console.log(`### ${run.backend}`);
  console.log('');
  console.log('| t (s) | sent | results | dropped | inference FPS | UI FPS | rAF P95 (ms) |');
  console.log('| ---: | ---: | ---: | ---: | ---: | ---: | ---: |');
  stream.samples.forEach((sample, index) => {
    console.log(
      `| ${index + 1} | ${sample.sentFrames} | ${sample.results} | ${sample.drops.total} | ${num(sample.inferenceFps, 1)} | ${num(sample.uiFps, 1)} | ${num(sample.uiFrameIntervalP95Ms, 2)} |`,
    );
  });
  console.log('');
}

console.log('## Timing split (ms, worker-reported)');
console.log('');
console.log('| backend | preprocess mean / p95 | infer mean / p95 | postprocess mean / p95 | total mean / p95 | end-to-end mean / p95 |');
console.log('| --- | ---: | ---: | ---: | ---: | ---: |');
for (const run of payload.results) {
  const timings = run.stream?.finalStats?.timings;
  if (!timings) continue;
  console.log(
    `| ${run.backend} | ${num(timings.preprocess.mean)} / ${num(timings.preprocess.p95)} | ${num(timings.infer.mean)} / ${num(timings.infer.p95)} | ${num(timings.postprocess.mean)} / ${num(timings.postprocess.p95)} | ${num(timings.total.mean)} / ${num(timings.total.p95)} | ${num(timings.endToEnd.mean)} / ${num(timings.endToEnd.p95)} |`,
  );
}
console.log('');

console.log('## Checks');
console.log('');
console.log('| # | check | result | detail |');
console.log('| ---: | --- | --- | --- |');
payload.checks.forEach((check, index) => {
  console.log(`| ${index + 1} | ${check.name} | ${check.ok ? 'PASS' : 'FAIL'} | ${check.detail} |`);
});
console.log('');
console.log(`**overall: ${payload.passed ? 'PASS' : 'FAIL'}**`);
