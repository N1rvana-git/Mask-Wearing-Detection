import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';

import {
  EXCLUDED_VARIANTS,
  LETTERBOX_SMOOTHING_QUALITY,
  PRODUCTION_ROUTES,
  WARMUP_ROUNDS,
  WASM_ROUTE,
  WEBGPU_ROUTE,
  WORKER_CANVAS,
  isExcludedVariant,
  resolveRoute,
  routeBadge,
  routeForVariant,
} from '../src/engine/modelConfig';

/**
 * Phase 4 §1: the production routing table is frozen against
 * `artifacts/golden_v2/expected.json`. These assertions are the guard rail against
 * a silent model swap (e.g. someone "helpfully" re-enabling INT8).
 */
interface Expected {
  models: Record<string, { file: string; sha256: string; bytes: number }>;
}

const expected = JSON.parse(
  readFileSync(fileURLToPath(new URL('../../artifacts/golden_v2/expected.json', import.meta.url)), 'utf8'),
) as Expected;

describe('production routing (frozen)', () => {
  it('WebGPU loads the FP16 export with the digest from expected.json', () => {
    expect(WEBGPU_ROUTE.backend).toBe('webgpu');
    expect(WEBGPU_ROUTE.variant).toBe('fp16');
    expect(WEBGPU_ROUTE.fileName).toBe('yolo11n_mask_fp16.onnx');
    expect(WEBGPU_ROUTE.fileName).toBe(expected.models.fp16.file.split('/').pop());
    expect(WEBGPU_ROUTE.sha256).toBe(expected.models.fp16.sha256);
    expect(WEBGPU_ROUTE.bytes).toBe(expected.models.fp16.bytes);
    expect(WEBGPU_ROUTE.bytes).toBe(5_336_328); // 5.34 MB, clean-data v2
    expect(WEBGPU_ROUTE.executionProviders).toEqual(['webgpu']);
  });

  it('WASM loads the FP32_sim export with the digest from expected.json', () => {
    expect(WASM_ROUTE.backend).toBe('wasm');
    expect(WASM_ROUTE.variant).toBe('fp32_sim');
    expect(WASM_ROUTE.fileName).toBe('yolo11n_mask_fp32_sim.onnx');
    expect(WASM_ROUTE.fileName).toBe(expected.models.fp32_sim.file.split('/').pop());
    expect(WASM_ROUTE.sha256).toBe(expected.models.fp32_sim.sha256);
    expect(WASM_ROUTE.bytes).toBe(expected.models.fp32_sim.bytes);
    expect(WASM_ROUTE.bytes).toBe(10_605_649); // 10.61 MB, clean-data v2
    expect(WASM_ROUTE.executionProviders).toEqual(['wasm']);
  });

  it('keeps INT8 out of the default production route', () => {
    expect(PRODUCTION_ROUTES.map((route) => route.variant)).toEqual(['fp16', 'fp32_sim']);
    expect(routeForVariant('int8_qdq')).toBeNull();
    expect(isExcludedVariant('int8_qdq')).toBe(true);
    expect(isExcludedVariant('fp16')).toBe(false);

    const excluded = EXCLUDED_VARIANTS.find((entry) => entry.variant === 'int8_qdq');
    expect(excluded).toBeDefined();
    expect(excluded?.sha256).toBe(expected.models.int8_qdq.sha256);
    expect(excluded?.bytes).toBe(expected.models.int8_qdq.bytes);
    expect(excluded?.bytes).toBe(4_453_214);
    // v2 exclusion is justified by measured localisation cost, not a class flip.
    expect(excluded?.reason).toMatch(/5\.203 px/);
    expect(excluded?.reason).toMatch(/FP16: 0\.279 px/);
    expect(excluded?.reason).toMatch(/excludes INT8 from the default production route/);
  });

  it('resolves a backend to exactly one route', () => {
    expect(resolveRoute('webgpu')).toBe(WEBGPU_ROUTE);
    expect(resolveRoute('wasm')).toBe(WASM_ROUTE);
    expect(routeBadge(WEBGPU_ROUTE)).toContain('WebGPU FP16');
    expect(routeBadge(WASM_ROUTE)).toContain('WASM FP32');
  });

  it('pins the Worker canvas + smoothing contract', () => {
    expect(WORKER_CANVAS.width).toBe(640);
    expect(WORKER_CANVAS.height).toBe(640);
    expect(WORKER_CANVAS.readFrequently).toBe(true);
    // Phase 3 §3.4: 'low' is bilinear (= OpenCV INTER_LINEAR); 'high' costs 3.582 px.
    expect(WORKER_CANVAS.smoothingQuality).toBe('low');
    expect(LETTERBOX_SMOOTHING_QUALITY).toBe('low');
  });

  it('warms up 2 rounds on WebGPU and 1 round on WASM', () => {
    expect(WARMUP_ROUNDS).toEqual({ webgpu: 2, wasm: 1 });
  });
});
