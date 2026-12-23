/**
 * Pure display geometry for the 60 fps overlay.
 *
 * Two independent transforms must be composed, and keeping them as pure
 * functions is what makes them unit-testable without a DOM:
 *
 *   1. **`object-fit: contain`** maps source pixels (the video's intrinsic
 *      size, which is also the detection coordinate space) into the CSS box of
 *      the viewport. Same aspect ratio => centred with letterbox bars.
 *   2. **front-camera mirroring** flips the *video* horizontally. Detection
 *      boxes must flip too, but only in x: `x1' = W - x2`, `x2' = W - x1`.
 *      Flipping in source space first means the mirrored box is then mapped by
 *      the same contain transform, which is exactly what CSS `scaleX(-1)` does
 *      to the pixels. Labels are drawn afterwards in unmirrored canvas space,
 *      so text is never reversed.
 */

export interface ObjectFitBox {
  /** CSS px per source px. */
  readonly scale: number;
  /** Left offset of the content box inside the viewport, in CSS px. */
  readonly offsetX: number;
  /** Top offset of the content box inside the viewport, in CSS px. */
  readonly offsetY: number;
  /** Rendered content size in CSS px. */
  readonly displayWidth: number;
  readonly displayHeight: number;
}

export type BboxTuple = readonly [number, number, number, number];

/** `object-fit: contain` mapping (the only fit mode the app uses). */
export function computeObjectFitContain(
  sourceWidth: number,
  sourceHeight: number,
  viewWidth: number,
  viewHeight: number,
): ObjectFitBox {
  if (!(sourceWidth > 0) || !(sourceHeight > 0)) {
    throw new Error(`computeObjectFitContain: invalid source size ${sourceWidth}x${sourceHeight}`);
  }
  if (!(viewWidth > 0) || !(viewHeight > 0)) {
    throw new Error(`computeObjectFitContain: invalid viewport ${viewWidth}x${viewHeight}`);
  }
  const scale = Math.min(viewWidth / sourceWidth, viewHeight / sourceHeight);
  const displayWidth = sourceWidth * scale;
  const displayHeight = sourceHeight * scale;
  return {
    scale,
    offsetX: (viewWidth - displayWidth) / 2,
    offsetY: (viewHeight - displayHeight) / 2,
    displayWidth,
    displayHeight,
  };
}

/**
 * Horizontal mirror of a box expressed in source pixels.
 * `x1' = W - x2`, `x2' = W - x1`; y is untouched.
 */
export function flipBboxHorizontal(bbox: BboxTuple, sourceWidth: number): [number, number, number, number] {
  return [sourceWidth - bbox[2], bbox[1], sourceWidth - bbox[0], bbox[3]];
}

/** Map a source-space box through `object-fit: contain` into CSS px. */
export function mapBboxToView(bbox: BboxTuple, fit: ObjectFitBox): [number, number, number, number] {
  return [
    fit.offsetX + bbox[0] * fit.scale,
    fit.offsetY + bbox[1] * fit.scale,
    fit.offsetX + bbox[2] * fit.scale,
    fit.offsetY + bbox[3] * fit.scale,
  ];
}

export interface ProjectedBox {
  /** Box in viewport CSS px, ready for `strokeRect`. */
  readonly x1: number;
  readonly y1: number;
  readonly x2: number;
  readonly y2: number;
  /** Label anchor (top-left of the box, clamped into the viewport). */
  readonly labelX: number;
  readonly labelY: number;
  readonly label: string;
  readonly className: string;
  readonly confidence: number;
}

export interface DetectionLike {
  readonly bbox: BboxTuple;
  readonly confidence: number;
  readonly className: string;
}

/**
 * Project detections to the overlay in one step: optional mirror in source
 * space, then contain mapping, then a label anchor that is always readable.
 */
export function projectDetections(
  detections: readonly DetectionLike[],
  sourceWidth: number,
  sourceHeight: number,
  viewWidth: number,
  viewHeight: number,
  mirrored: boolean,
): ProjectedBox[] {
  if (detections.length === 0) return [];
  const fit = computeObjectFitContain(sourceWidth, sourceHeight, viewWidth, viewHeight);
  const projected: ProjectedBox[] = [];
  for (const detection of detections) {
    const sourceBox = mirrored ? flipBboxHorizontal(detection.bbox, sourceWidth) : detection.bbox;
    const [x1, y1, x2, y2] = mapBboxToView(sourceBox, fit);
    const percent = Math.round(detection.confidence * 100);
    projected.push({
      x1,
      y1,
      x2,
      y2,
      labelX: clamp(x1, 0, viewWidth),
      labelY: clamp(y1, 0, viewHeight),
      label: `${detection.className} ${percent}%`,
      className: detection.className,
      confidence: detection.confidence,
    });
  }
  return projected;
}

export function clamp(value: number, min: number, max: number): number {
  return value < min ? min : value > max ? max : value;
}

/** CSS background size that mirrors the video element only (never the canvas). */
export const MIRROR_TRANSFORM = 'scaleX(-1)';
