import { chromium } from 'playwright-core';

const browser = await chromium.launch({
  headless: false,
  channel: 'chrome',
  args: [
    '--enable-unsafe-webgpu',
    '--ignore-gpu-blocklist',
    '--enable-gpu',
    '--force_high_performance_gpu',
    '--disable-background-timer-throttling',
    '--disable-renderer-backgrounding',
    '--disable-backgrounding-occluded-windows',
  ],
});

/**
 * `ort.env.wasm.numThreads` only takes effect when the WASM module is first
 * initialised, i.e. on the first `InferenceSession.create()` of a page. A/B
 * comparison therefore needs a *fresh page per configuration*.
 */
async function measure(threads) {
  const page = await browser.newPage();
  page.on('console', (m) => {
    if (!m.text().includes('[vite]')) console.log(`[c:${m.type()}] ${m.text()}`);
  });
  await page.goto('http://127.0.0.1:5273/', { waitUntil: 'domcontentloaded' });
  const result = await page.evaluate(async (threadsValue) => {
    const ort = await import('/ort/ort.webgpu.min.mjs');
    ort.env.wasm.wasmPaths = '/ort/';
    ort.env.wasm.simd = true;
    ort.env.wasm.numThreads = threadsValue;

    const bytes = await (await fetch('/models/yolo11n_mask_int8_qdq.onnx')).arrayBuffer();
    const t0 = performance.now();
    const session = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
    const createMs = performance.now() - t0;
    const tensor = new ort.Tensor('float32', new Float32Array(3 * 640 * 640), [1, 3, 640, 640]);
    for (let i = 0; i < 3; i += 1) {
      const warm = await session.run({ [session.inputNames[0]]: tensor });
      for (const v of Object.values(warm)) v.dispose?.();
    }
    const times = [];
    for (let i = 0; i < 20; i += 1) {
      const t = performance.now();
      const outputs = await session.run({ [session.inputNames[0]]: tensor });
      await outputs[session.outputNames[0]].getData();
      times.push(performance.now() - t);
      for (const v of Object.values(outputs)) v.dispose?.();
    }
    tensor.dispose();
    await session.release();
    times.sort((a, b) => a - b);
    return {
      threads: threadsValue,
      coi: self.crossOriginIsolated,
      createMs: Math.round(createMs),
      meanMs: Number((times.reduce((a, b) => a + b, 0) / times.length).toFixed(2)),
      p95Ms: Number(times[Math.ceil(0.95 * times.length) - 1].toFixed(2)),
      minMs: Number(times[0].toFixed(2)),
    };
  }, threads);
  await page.close();
  return result;
}

const out = [];
for (const threads of [1, 2, 4]) {
  out.push(await measure(threads));
}
console.log(JSON.stringify({ hardwareConcurrency: 16, out }, null, 2));
await browser.close();
