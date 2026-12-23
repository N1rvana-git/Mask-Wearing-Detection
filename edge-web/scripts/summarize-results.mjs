#!/usr/bin/env node
/**
 * Turn a `results/harness-*.json` bundle into the markdown tables used by
 * `docs/phases/phase3_engine_report.md`.
 *
 * Usage: node scripts/summarize-results.mjs results/harness-headless-<stamp>.json
 */
import { readFileSync } from 'node:fs';

const file = process.argv[2];
if (!file) {
  console.error('usage: node scripts/summarize-results.mjs <results/harness-*.json>');
  process.exit(1);
}

const bundle = JSON.parse(readFileSync(file, 'utf8'));
const r = bundle.result;
const combos = r.combos;

const num = (value, digits = 2) => (value === null || value === undefined || !Number.isFinite(value) ? '—' : value.toFixed(digits));
const mib = (bytes) => (bytes === null || bytes === undefined ? '—' : (bytes / 1048576).toFixed(2));
const bool = (value) => (value === null || value === undefined ? '—' : value ? '✅' : '❌');
const bboxText = (bbox) => (bbox ? bbox.map((value) => value.toFixed(2)).join(', ') : '—');

console.log(`Source: \`${file}\`  (mode=${bundle.mode}, startedAt=${bundle.startedAt})`);
console.log('');

console.log('### 环境');
console.log('');
console.log('| 项 | 值 |');
console.log('| --- | --- |');
console.log(`| URL | \`${r.environment.href}\` |`);
console.log(`| Chrome / UA | \`${r.environment.userAgent}\` |`);
console.log(`| crossOriginIsolated | ${bool(r.environment.crossOriginIsolated)} \`${r.environment.crossOriginIsolated}\` |`);
console.log(`| hardwareConcurrency | ${r.environment.hardwareConcurrency} |`);
console.log(`| navigator.gpu | ${bool(r.environment.webgpuApiAvailable)} |`);
console.log(`| Cache API | ${bool(r.environment.cacheApiAvailable)} |`);
console.log(`| secureContext | ${bool(r.environment.secureContext)} |`);
console.log(`| image | ${r.image.width}×${r.image.height}, sha256 ${r.image.shaMatches ? '与 expected.json 一致' : '不一致!'}, ${r.image.byteLength} B |`);
console.log(`| letterbox | scale=${r.image.letterbox.scale}, left=${r.image.letterbox.left}, top=${r.image.letterbox.top}, pad=${r.image.letterbox.padValue}, new=${r.image.letterbox.newWidth}×${r.image.letterbox.newHeight} |`);
console.log('');

for (const combo of combos) {
  console.log(`### ${combo.id}`);
  console.log('');
  console.log('| 项 | 值 |');
  console.log('| --- | --- |');
  console.log(`| status | **${combo.status}** |`);
  if (combo.error) console.log(`| error | \`${combo.error}\` |`);
  console.log(`| backend 请求 / 实际 | ${combo.backendRequested} / ${combo.backendActual ?? '—'} |`);
  if (combo.diagnostics) {
    const d = combo.diagnostics;
    console.log(`| WebGPU adapter | ${d.webgpu.available ? `\`${JSON.stringify(d.webgpu.adapter)}\`` : `不可用：\`${d.webgpu.error}\``} |`);
    console.log(`| fallbackReason | ${d.fallbackReason ? `\`${d.fallbackReason}\`` : '—'} |`);
    console.log(`| ort.env.wasm | numThreads=${d.wasm.numThreads}, simd=${String(d.wasm.simd)}, proxy=${String(d.wasm.proxy)}, wasmPaths=\`${d.wasm.wasmPaths}\` |`);
    console.log(`| sessionMs / warmup | ${num(d.sessionMs, 1)} / ${num(d.warmupMs, 1)} ms (${d.warmupRounds} 轮) |`);
    console.log(`| model load | source=${d.model.source}, ${num(d.model.loadMs, 1)} ms, ${d.model.bytes} B, sha256Verified=${String(d.model.sha256Verified)} |`);
    console.log(`| IO | in=\`${d.inputName}\` ${JSON.stringify(d.inputShape)} → out=\`${d.outputName}\` ${JSON.stringify(d.outputShape)} |`);
  }
  if (combo.cache) {
    const c = combo.cache;
    console.log(`| Cache cold | source=${c.cold.source}, ${num(c.cold.loadMs, 1)} ms, transferSize=${c.cold.transferSize ?? '—'} B |`);
    console.log(`| Cache hot | source=${c.hot.source}, ${num(c.hot.loadMs, 2)} ms, transferSize=${c.hot.transferSize ?? '—'} B |`);
    console.log(`| 流式进度回调 | ${c.progressSamples} 次采样，首 ${JSON.stringify(c.progressFirst)}，末 ${JSON.stringify(c.progressLast)} |`);
  }
  console.log('');
}

console.log('### 张量对齐（预处理）');
console.log('');
console.log('| 组合 | mean | Δmean | std | Δstd | first10[0..9] | first10 最大绝对差 |');
console.log('| --- | --- | --- | --- | --- | --- | --- |');
for (const combo of combos) {
  if (!combo.tensor) continue;
  const t = combo.tensor;
  console.log(
    `| ${combo.id} | ${num(t.measured.mean, 8)} | ${num(t.deltaMean, 8)} | ${num(t.measured.std, 8)} | ${num(t.deltaStd, 8)} | \`${t.measured.first10.map((v) => v.toFixed(8)).join(', ')}\` | ${num(t.first10MaxAbsDiff, 8)} |`,
  );
}
console.log('');
const goldenTensor = combos.find((c) => c.tensor)?.tensor?.golden;
if (goldenTensor) {
  console.log(`expected.json: mean=${goldenTensor.mean}, std=${goldenTensor.std}, first10=\`${goldenTensor.first10.map((v) => v.toFixed(8)).join(', ')}\``);
  console.log('');
}

console.log('### 逐框对账');
console.log('');
for (const combo of combos) {
  if (!combo.accuracy) continue;
  const s = combo.accuracy.comparison.summary;
  console.log(`#### ${combo.id} — 汇总`);
  console.log('');
  console.log('| ref | cand | matched | maxCoordDev (px) | mean IoU | min IoU | maxConfDev | classMismatch | onlyInRef | onlyInCand |');
  console.log('| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |');
  console.log(`| ${s.refCount} | ${s.candCount} | ${s.matched} | ${num(s.maxCoordDevPx, 3)} | ${num(s.meanIou, 4)} | ${num(s.minIou, 4)} | ${num(s.maxConfDev, 6)} | ${s.classMismatch} | ${s.onlyInReference} | ${s.onlyInCandidate} |`);
  console.log('');
  console.log('| # | ref# | cand# | class (ref → TS) | expected bbox | TS bbox | maxΔpx | Δconf | IoU |');
  console.log('| --- | --- | --- | --- | --- | --- | --- | --- | --- |');
  for (const row of combo.accuracy.comparison.rows) {
    if (row.status === 'matched') {
      console.log(
        `| ${row.row} | ${row.refIndex} | ${row.candIndex} | ${row.refClassName}${row.classMatch ? '' : ` ≠ ${row.candClassName}`} | (${bboxText(row.refBbox)}) | (${bboxText(row.candBbox)}) | ${num(row.maxCoordDevPx, 3)} | ${num(row.confDev, 6)} | ${num(row.iou, 4)} |`,
      );
    } else if (row.status === 'only_in_reference') {
      console.log(`| ${row.row} | ${row.refIndex} | — | ${row.refClassName} | (${bboxText(row.refBbox)}) | **漏检** | — | — | — |`);
    } else {
      console.log(`| ${row.row} | — | ${row.candIndex} | ${row.candClassName} | **多检** | (${bboxText(row.candBbox)}) | — | — | — |`);
    }
  }
  console.log('');
}

console.log('### 100 帧性能（预处理 / 推理 / 后处理）');
console.log('');
console.log('| 组合 | backend | frames | preprocess 均值 | preprocess P95 | infer 均值 | infer P95 | postprocess 均值 | postprocess P95 | total 均值 | total P95 | wall (ms) | fps |');
console.log('| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |');
for (const combo of combos) {
  if (!combo.stress) continue;
  const s = combo.stress;
  console.log(
    `| ${combo.id} | ${combo.backendActual} | ${s.frames} | ${num(s.preprocess.mean)} | ${num(s.preprocess.p95)} | ${num(s.infer.mean)} | ${num(s.infer.p95)} | ${num(s.postprocess.mean)} | ${num(s.postprocess.p95)} | ${num(s.total.mean)} | ${num(s.total.p95)} | ${num(s.wallMs, 1)} | ${num(s.fps, 1)} |`,
  );
}
console.log('');

console.log('### 内存（usedJSHeapSize, MiB）');
console.log('');
console.log('| 组合 | before | frame50 | frame100 | afterDispose | 50→100 增长 | dispose 后回落到 before 的偏差 | GC 强制 | release 校验 |');
console.log('| --- | --- | --- | --- | --- | --- | --- | --- | --- |');
for (const combo of combos) {
  if (!combo.memory) continue;
  const snaps = combo.memory.snapshots;
  const get = (label) => snaps.find((snapshot) => snapshot.label === label);
  const before = get('before');
  const f50 = get('frame50');
  const f100 = get('frame100');
  const after = get('afterDispose');
  const growth = f50 && f100 && f50.usedJSHeapSize !== null && f100.usedJSHeapSize !== null ? f100.usedJSHeapSize - f50.usedJSHeapSize : null;
  console.log(
    `| ${combo.id} | ${mib(before?.usedJSHeapSize)} | ${mib(f50?.usedJSHeapSize)} | ${mib(f100?.usedJSHeapSize)} | ${mib(after?.usedJSHeapSize)} | ${growth === null ? '—' : `${growth >= 0 ? '+' : ''}${(growth / 1024).toFixed(1)} KiB`} | ${combo.memory.heapGrowthAfterDisposeBytes === null ? '—' : `${(combo.memory.heapGrowthAfterDisposeBytes / 1024).toFixed(1)} KiB`} | ${bool(after?.gcForced)} | ${bool(combo.releaseVerified)} |`,
  );
}
console.log('');

console.log('### 阈值敏感性（用捕获的 raw 输出离线重算，不增加推理）');
console.log('');
for (const combo of combos) {
  if (!combo.thresholdAudit) continue;
  const audit = combo.thresholdAudit;
  console.log(`#### ${combo.id}`);
  console.log('');
  console.log(`各分类最高原始得分：\`${JSON.stringify(audit.maxConfidenceByClass)}\``);
  console.log('');
  console.log('| conf 阈值 | 总框数 | R_mask | W_mask | N_mask | N_mask 框（conf） |');
  console.log('| --- | --- | --- | --- | --- | --- |');
  for (const row of audit.rows) {
    const nList = row.nMaskBoxes.length > 0 ? row.nMaskBoxes.map((box) => box.confidence.toFixed(4)).join(', ') : '**无**';
    console.log(`| ${row.confThreshold} | ${row.total} | ${row.perClass.R_mask ?? 0} | ${row.perClass.W_mask ?? 0} | ${row.perClass.N_mask ?? 0} | ${nList} |`);
  }
  console.log('');
}

console.log('### 检测结果明细');
console.log('');
for (const combo of combos) {
  if (!combo.accuracy) continue;
  console.log(`#### ${combo.id}`);
  console.log('');
  if (combo.accuracy.detections.length === 0) {
    console.log('（无检测框）');
    console.log('');
    continue;
  }
  console.log('| # | class | confidence | bbox (x1, y1, x2, y2) |');
  console.log('| --- | --- | --- | --- |');
  combo.accuracy.detections.forEach((detection, index) => {
    console.log(`| ${index + 1} | ${detection.className} | ${detection.confidence.toFixed(6)} | (${bboxText(detection.bbox)}) |`);
  });
  console.log('');
}
