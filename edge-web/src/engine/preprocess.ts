/**
 * Frozen letterbox preprocessing contract (v2: `artifacts/golden_v2/expected.json`;
 * v1 history: `artifacts/golden/expected.json`).
 *
 * Reference implementation: `scripts/edge_common.py::preprocess_letterbox`.
 *
 *   r      = min(size / w, size / h)
 *   newW   = round(w * r)                 // Python int(round(...)) -> half-to-even
 *   newH   = round(h * r)
 *   padX   = (size - newW) / 2
 *   padY   = (size - newH) / 2
 *   left   = round(padX - 0.1)
 *   top    = round(padY - 0.1)
 *
 * Canvas filled with rgb(114, 114, 114), the resized image is pasted at
 * (left, top), then RGBA is read back, converted to RGB / 255.0 in NCHW order.
 *
 * Red line: the destination `Float32Array(3 * 640 * 640)` is provided by the
 * caller and reused for every frame - this module never allocates it.
 */

export const INPUT_SIZE = 640;
export const PAD_VALUE = 114;

/**
 * Both canvas flavours expose the same 2D API surface used here. Phase 3 drew
 * on a `<canvas>` in the page; Phase 4 draws on a single `OffscreenCanvas`
 * **inside the Worker**, so the contract accepts either context type without
 * widening any behavioural difference.
 */
export type Canvas2DLike = CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D;

export interface LetterboxMeta {
  /** Original image size in pixels. */
  readonly origWidth: number;
  readonly origHeight: number;
  /** `r = min(size / w, size / h)` - the exact, unrounded ratio. */
  readonly scale: number;
  readonly newWidth: number;
  readonly newHeight: number;
  /** Unrounded centring offsets `(size - new) / 2`, as recorded in expected.json. */
  readonly padX: number;
  readonly padY: number;
  /** Integer paste origin actually used by the canvas. */
  readonly left: number;
  readonly top: number;
  readonly inputSize: number;
  readonly padValue: number;
}

/**
 * JavaScript `Math.round` rounds half **up** (towards +Infinity), while the
 * frozen contract came from Python's `int(round(x))`, which rounds half to
 * **even**. They only disagree on exact `.5` ties (e.g. `w=641, h=1280` would
 * give newW=321 with `Math.round` but 320 with Python). The golden sample
 * (1024x930) is tie-free, but the browser kernel must match the Python
 * reference for *arbitrary* inputs, so half-to-even is implemented explicitly.
 */
export function roundHalfEven(value: number): number {
  const floor = Math.floor(value);
  const diff = value - floor;
  if (diff > 0.5) return floor + 1;
  if (diff < 0.5) return floor;
  return floor % 2 === 0 ? floor : floor + 1;
}

/** `0` instead of `-0`, so JSON/table output matches the Python reference. */
function normalizeZero(value: number): number {
  return value === 0 ? 0 : value;
}

/**
 * Pure geometry of the frozen letterbox contract. No canvas, no DOM - this is
 * the function the unit tests pin to `expected.json`
 * (`1024x930 -> scale=0.625, left=0, top=29`).
 */
export function computeLetterbox(
  origWidth: number,
  origHeight: number,
  inputSize: number = INPUT_SIZE,
  padValue: number = PAD_VALUE,
): LetterboxMeta {
  if (!(origWidth > 0) || !(origHeight > 0)) {
    throw new Error(`computeLetterbox: invalid image size ${origWidth}x${origHeight}`);
  }
  const scale = Math.min(inputSize / origWidth, inputSize / origHeight);
  const newWidth = roundHalfEven(origWidth * scale);
  const newHeight = roundHalfEven(origHeight * scale);
  const padX = (inputSize - newWidth) / 2;
  const padY = (inputSize - newHeight) / 2;
  return {
    origWidth,
    origHeight,
    scale,
    newWidth,
    newHeight,
    padX,
    padY,
    left: normalizeZero(roundHalfEven(padX - 0.1)),
    top: normalizeZero(roundHalfEven(padY - 0.1)),
    inputSize,
    padValue,
  };
}

/**
 * Paint the letterboxed image onto a 640x640 canvas context.
 *
 * `fillRect` + `drawImage` with the explicit 9-argument form: source rectangle
 * is exactly the full image, destination rectangle is `(left, top, newW, newH)`.
 *
 * Smoothing quality is `'low'` on purpose. Chrome maps `'low'` to plain bilinear
 * sampling, which is what OpenCV's `INTER_LINEAR` does; `'medium'`/`'high'` apply
 * a higher-order (low-pass) kernel. The table below is the v1 historical
 * measurement on the v1 golden sample with v1 `yolo11n_mask_fp32_sim.onnx`
 * (`results/interpolation-ab.json`); it is not a v2 measurement:
 *
 *   quality   maxCoordDev   maxConfDev   meanIoU   N_mask conf (golden 0.5912)
 *   low       0.338 px      0.0190       0.9977    0.5762
 *   medium    3.582 px      0.0688       0.9877    0.6600
 *   high      3.582 px      0.0688       0.9877    0.6600
 *
 * so `'low'` is the faithful reproduction of the frozen Python pipeline.
 */
export function drawLetterbox(
  ctx: Canvas2DLike,
  source: CanvasImageSource,
  meta: LetterboxMeta,
  smoothingQuality: ImageSmoothingQuality = 'low',
): void {
  const { inputSize, padValue, left, top, newWidth, newHeight, origWidth, origHeight } = meta;
  ctx.save();
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, inputSize, inputSize);
  ctx.fillStyle = `rgb(${padValue}, ${padValue}, ${padValue})`;
  ctx.fillRect(0, 0, inputSize, inputSize);
  // Phase 4 red line: smoothing is set *explicitly* on every draw, before
  // `drawImage`, on the Worker's OffscreenCanvas as well. Never rely on the
  // context default and never use 'medium'/'high' (see the A/B above).
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = smoothingQuality;
  ctx.drawImage(source, 0, 0, origWidth, origHeight, left, top, newWidth, newHeight);
  ctx.restore();
}

/**
 * Explicit smoothing configuration, exposed so the Worker can (a) apply it as a
 * standalone step and (b) read the value back to prove `'low'` is in force.
 */
export function applyLetterboxSmoothing(
  ctx: Canvas2DLike,
  smoothingQuality: ImageSmoothingQuality = 'low',
): ImageSmoothingQuality {
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = smoothingQuality;
  return ctx.imageSmoothingQuality;
}

/**
 * RGBA (canvas read-back, 640x640) -> RGB / 255.0, NCHW, written **into `out`**.
 *
 * `out` must be the caller-owned `Float32Array(3 * width * height)`; the buffer
 * is never reallocated, so a steady-state frame performs zero 4.9 MB allocations.
 * Alpha is ignored (the canvas is always opaque) and `/ 255` is a true division
 * to match `numpy.float32 / 255.0` bit-for-bit after the float32 store.
 */
export function rgbaToNchwFloat32(
  rgba: ArrayLike<number>,
  width: number,
  height: number,
  out: Float32Array,
): Float32Array {
  const planeSize = width * height;
  if (rgba.length !== planeSize * 4) {
    throw new Error(`rgbaToNchwFloat32: expected ${planeSize * 4} RGBA values, got ${rgba.length}`);
  }
  if (out.length !== planeSize * 3) {
    throw new Error(`rgbaToNchwFloat32: expected out.length=${planeSize * 3}, got ${out.length}`);
  }
  for (let i = 0, p = 0; i < planeSize; i += 1, p += 4) {
    out[i] = rgba[p] / 255;
    out[planeSize + i] = rgba[p + 1] / 255;
    out[2 * planeSize + i] = rgba[p + 2] / 255;
  }
  return out;
}

/**
 * One full preprocess step: geometry -> canvas letterbox -> RGBA read-back ->
 * caller-owned NCHW buffer. Returns the metadata needed to invert the boxes.
 */
export function preprocessImage(
  ctx: Canvas2DLike,
  source: CanvasImageSource,
  origWidth: number,
  origHeight: number,
  out: Float32Array,
  inputSize: number = INPUT_SIZE,
  padValue: number = PAD_VALUE,
): LetterboxMeta {
  const meta = computeLetterbox(origWidth, origHeight, inputSize, padValue);
  drawLetterbox(ctx, source, meta);
  const { data } = ctx.getImageData(0, 0, inputSize, inputSize);
  rgbaToNchwFloat32(data, inputSize, inputSize, out);
  return meta;
}
