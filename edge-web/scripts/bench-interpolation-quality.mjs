import { chromium } from 'playwright-core';

const browser = await chromium.launch({
  headless: true,
  channel: 'chrome',
  args: ['--force_high_performance_gpu', '--ignore-gpu-blocklist'],
});
const page = await browser.newPage();
page.on('console', (m) => {
  const text = m.text();
  if (!text.includes('[vite]')) console.log(`[c:${m.type()}] ${text}`);
});
await page.goto('http://127.0.0.1:5273/', { waitUntil: 'domcontentloaded' });

const result = await page.evaluate(async () => {
  const { computeLetterbox, drawLetterbox } = await import('/src/engine/preprocess.ts');
  const { MaskDetectorEngine } = await import('/src/engine/MaskDetectorEngine.ts');
  const { summarizeTensor, compareDetections } = await import('/src/compare.ts');

  const expected = await (await fetch('/golden/expected.json')).json();
  const res = await fetch('/golden/sample.jpg');
  const bitmap = await createImageBitmap(await res.blob(), {
    imageOrientation: 'none',
    premultiplyAlpha: 'none',
    colorSpaceConversion: 'none',
  });
  const meta = computeLetterbox(bitmap.width, bitmap.height);
  const canvas = document.createElement('canvas');
  canvas.width = 640;
  canvas.height = 640;
  const ctx = canvas.getContext('2d', { alpha: false, willReadFrequently: true });

  const engine = new MaskDetectorEngine();
  await engine.init('/models/yolo11n_mask_fp32_sim.onnx', expected.models.fp32_sim.sha256, 'wasm');
  const reference = expected.models.fp32_sim.detections.map((d) => ({
    bbox: d.bbox,
    confidence: d.confidence,
    classId: d.class_id,
    className: d.class_name,
  }));

  const out = [];
  for (const quality of ['low', 'medium', 'high']) {
    drawLetterbox(ctx, bitmap, meta, quality);
    const imageData = ctx.getImageData(0, 0, 640, 640);
    const run = await engine.detectFromRgba(imageData.data, bitmap.width, bitmap.height, meta);
    const stats = summarizeTensor(engine.inputTensorBuffer);
    const comparison = compareDetections(reference, run.detections, 0.5);
    const nMask = run.detections.find((detection) => detection.className === 'N_mask');
    out.push({
      quality,
      mean: stats.mean,
      std: stats.std,
      deltaMean: stats.mean - expected.preprocess.tensor_mean,
      deltaStd: stats.std - expected.preprocess.tensor_std,
      maxCoordDevPx: comparison.summary.maxCoordDevPx,
      maxConfDev: comparison.summary.maxConfDev,
      meanIoU: comparison.summary.meanIou,
      nMaskConfidence: nMask ? nMask.confidence : null,
    });
  }
  await engine.dispose();
  return { golden: { mean: expected.preprocess.tensor_mean, std: expected.preprocess.tensor_std, nMaskConfidence: 0.591163 }, out };
});

console.log(JSON.stringify(result, null, 2));
await browser.close();
