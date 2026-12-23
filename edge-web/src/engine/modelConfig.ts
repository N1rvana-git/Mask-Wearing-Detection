/**
 * Phase 4: frozen **production routing** for the interaction pipeline.
 *
 * This file is the single source of truth for "which bytes does the product
 * load on which backend". It is deliberately a *static* table, not a runtime
 * discovery: the SHA256 digests are copied verbatim from
 * `artifacts/golden_v2/expected.json` (`models.<variant>.sha256`) and unit tests
 * read that file back to prove the table has not drifted.
 *
 * Routing decision (Phase 8 v2 measurements on the clean-data export; golden
 * values are recorded in `artifacts/golden_v2/expected*.json`):
 *
 *   backend   model                        why
 *   --------  ---------------------------  -----------------------------------
 *   WebGPU    yolo11n_mask_fp16.onnx       FP16 production route; Python v2
 *                                          golden max 0.303 px (20-image pool
 *                                          0.279 px); browser golden 0.400 px
 *   WASM      yolo11n_mask_fp32_sim.onnx   reference export; browser golden
 *                                          sample 5/5 boxes, 0.472 px vs golden
 *   (never)   yolo11n_mask_int8_qdq.onnx   v2 pool kept classes and counts but
 *                                          max coordinate deviation was 5.203 px
 *                                          (FP16: 0.279 px; golden max 1.8325 px;
 *                                          browser golden 1.612 px).
 *                                          The larger localisation cost keeps INT8
 *                                          out of the default production route.
 *
 * The INT8 model stays on disk and remains reachable from the Phase 3 harness
 * (`combo3-wasm-int8_qdq`) for regression evidence - it is simply not a route
 * the product can pick.
 */

import type { ExecutionBackend, ModelVariant } from './MaskDetectorEngine';

/** Frozen contrast/precision variant names, matching `expected.json`. */
export type ProductionModelVariant = Extract<ModelVariant, 'fp16' | 'fp32_sim'>;

export interface ProductionRoute {
  readonly backend: ExecutionBackend;
  readonly variant: ProductionModelVariant;
  /** File name under `artifacts/edge_v2/`, served read-only at `/models/`. */
  readonly fileName: string;
  /** Same-origin URL handed to the Cache API loader inside the Worker. */
  readonly url: string;
  /** Byte length recorded in `expected.json`. */
  readonly bytes: number;
  /** Frozen digest from `artifacts/golden_v2/expected.json`. */
  readonly sha256: string;
  /** Human-readable backend badge for the HUD. */
  readonly displayName: 'WebGPU FP16' | 'WASM FP32';
  /** Session execution providers for ONNX Runtime Web. */
  readonly executionProviders: readonly ['webgpu'] | readonly ['wasm'];
}

/**
 * WebGPU production route: 5.34 MB FP16 export (5,336,328 bytes), v2 bytes/digest.
 * `expected.models.fp16.sha256`.
 */
export const WEBGPU_ROUTE: ProductionRoute = Object.freeze({
  backend: 'webgpu',
  variant: 'fp16',
  fileName: 'yolo11n_mask_fp16.onnx',
  url: '/models/yolo11n_mask_fp16.onnx',
  bytes: 5_336_328,
  sha256: '37299c242cf53a9d466f5737ea0077abb33c66f622342d216b2819af9e0fd5e9',
  displayName: 'WebGPU FP16',
  executionProviders: ['webgpu'] as const,
});

/**
 * WASM fallback route: 10.61 MB FP32 export (10,605,649 bytes), v2 bytes/digest.
 * `expected.models.fp32_sim.sha256`.
 */
export const WASM_ROUTE: ProductionRoute = Object.freeze({
  backend: 'wasm',
  variant: 'fp32_sim',
  fileName: 'yolo11n_mask_fp32_sim.onnx',
  url: '/models/yolo11n_mask_fp32_sim.onnx',
  bytes: 10_605_649,
  sha256: '61aa6ac5b76fcde222129cec095087e61f5edea02ad9346563d1887afa16fb73',
  displayName: 'WASM FP32',
  executionProviders: ['wasm'] as const,
});

/** The only two routes the product may load in Phase 4. */
export const PRODUCTION_ROUTES: readonly ProductionRoute[] = [WEBGPU_ROUTE, WASM_ROUTE];

/**
 * Variants that exist on disk but are **excluded** from the default production
 * route, with the measurement that justifies the exclusion.
 */
export interface ExcludedVariant {
  readonly variant: ModelVariant;
  readonly fileName: string;
  readonly sha256: string;
  readonly bytes: number;
  readonly reason: string;
}

export const EXCLUDED_VARIANTS: readonly ExcludedVariant[] = [
  {
    variant: 'int8_qdq',
    fileName: 'yolo11n_mask_int8_qdq.onnx',
    bytes: 4_453_214,
    sha256: 'dffd590742adb22bb145529068404964cd3d82d1a128dc254695f016a7f14a83',
    reason:
      'Phase 8 v2: on the first 20 combined_v3 test images INT8_qdq kept all 29 boxes and classes, ' +
      'but its max coordinate deviation vs fp32_sim was 5.203 px (FP16: 0.279 px); the v2 golden ' +
      'vectors peaked at 1.8325 px. This larger localisation cost excludes INT8 from the default ' +
      'production route; it remains harness-only quantisation-cost evidence.',
  },
];

/** Warm-up rounds per backend (Phase 3 behaviour, now shared with the Worker). */
export const WARMUP_ROUNDS: Readonly<Record<ExecutionBackend, number>> = Object.freeze({
  webgpu: 2,
  wasm: 1,
});

/**
 * The `imageSmoothingQuality` that reproduces OpenCV `INTER_LINEAR`.
 *
 * Red line for the Worker: this value must be applied explicitly before every
 * `drawImage()`. `'medium'`/`'high'` use a low-pass resampling kernel and were
 * measured (v1 Phase 3 history) to blow `maxCoordDev` up from 0.338 px to 3.582 px
 * (`results/interpolation-ab.json`).
 */
export const LETTERBOX_SMOOTHING_QUALITY = 'low' as const satisfies ImageSmoothingQuality;

/** Worker canvas contract: exactly one 640x640 readback surface, reused. */
export const WORKER_CANVAS = Object.freeze({
  width: 640,
  height: 640,
  /** `willReadFrequently` keeps the readback on the CPU path instead of a GPU round-trip. */
  readFrequently: true,
  smoothingQuality: LETTERBOX_SMOOTHING_QUALITY,
});

/** Backend preference the UI/Worker may ask for. */
export type BackendPreference = 'auto' | ExecutionBackend;

/** Resolve a concrete backend to its frozen route. */
export function resolveRoute(backend: ExecutionBackend): ProductionRoute {
  return backend === 'webgpu' ? WEBGPU_ROUTE : WASM_ROUTE;
}

/** Look up a route by model variant; `null` for excluded variants. */
export function routeForVariant(variant: ModelVariant): ProductionRoute | null {
  return PRODUCTION_ROUTES.find((route) => route.variant === variant) ?? null;
}

/** `true` for variants the product must never load by default. */
export function isExcludedVariant(variant: ModelVariant): boolean {
  return EXCLUDED_VARIANTS.some((excluded) => excluded.variant === variant);
}

/** HUD badge text, e.g. `WebGPU FP16` / `WASM FP32`. */
export function routeBadge(route: ProductionRoute): string {
  return `${route.displayName} · ${route.fileName}`;
}
