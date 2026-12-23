/**
 * Frozen YOLO11 post-processing contract (`artifacts/golden_v2/expected.json`).
 *
 * Reference implementation: `scripts/edge_common.py::postprocess`.
 *
 * Raw output is `[1, 4 + nc, 8400]` = `[1, 7, 8400]` and **channel-first**
 * (`raw[c * 8400 + i]`). Reading it row-major (`raw[i * 7 + c]`) silently
 * produces garbage boxes that still look plausible, so the layout is asserted
 * and covered by a dedicated test.
 *
 * Pipeline: decode -> max-class score -> `conf > thr` -> inverse letterbox ->
 * class-agnostic NMS (`cv2.dnn.NMSBoxes` semantics) -> cap at `maxDet`.
 */

import type { LetterboxMeta } from './preprocess';

export const CLASS_NAMES = ['R_mask', 'W_mask', 'N_mask'] as const;
export type ClassName = (typeof CLASS_NAMES)[number];

export const NUM_CLASSES = CLASS_NAMES.length;
export const NUM_ANCHORS = 8400;
export const CONF_THRESHOLD = 0.5;
export const IOU_THRESHOLD = 0.45;
export const MAX_DET = 300;

export type Bbox = [number, number, number, number];

export interface Detection {
  /** `[x1, y1, x2, y2]` in original-image pixels, float, clipped to the image. */
  bbox: Bbox;
  confidence: number;
  classId: number;
  className: ClassName;
}

export interface PostprocessOptions {
  confThreshold?: number;
  iouThreshold?: number;
  maxDet?: number;
  /** Frozen contract is `true` (matches `backend/api/detection.py`). */
  classAgnostic?: boolean;
  numClasses?: number;
  numAnchors?: number;
}

interface Candidate {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  score: number;
  classId: number;
}

/** Python `round(value, digits)` surrogate; ties beyond 1e-4 never move a px-level verdict. */
function roundTo(value: number, digits: number): number {
  const factor = 10 ** digits;
  return Math.round(value * factor) / factor;
}

/**
 * `cv2.dnn.NMSBoxes` semantics: iterate by descending score, keep the current
 * box, suppress every remaining box whose IoU is **strictly greater** than the
 * threshold. Scores are sorted ascending then reversed, mirroring
 * `np.argsort(scores)[::-1]` (ties therefore resolve to the higher index first).
 */
export function nmsClassAgnostic(candidates: readonly Candidate[], iouThreshold: number): number[] {
  if (candidates.length === 0) return [];

  const order: number[] = new Array(candidates.length);
  for (let i = 0; i < candidates.length; i += 1) order[i] = i;
  order.sort((a, b) => (candidates[a].score - candidates[b].score) || (a - b));
  order.reverse();

  const area = candidates.map((box) => Math.max(box.x2 - box.x1, 0) * Math.max(box.y2 - box.y1, 0));
  const keep: number[] = [];
  let ordered = order;

  while (ordered.length > 0) {
    const current = ordered[0];
    keep.push(current);
    if (ordered.length === 1) break;

    const rest = ordered.slice(1);
    const box = candidates[current];
    ordered = rest.filter((index) => {
      const other = candidates[index];
      const interW = Math.max(Math.min(box.x2, other.x2) - Math.max(box.x1, other.x1), 0);
      const interH = Math.max(Math.min(box.y2, other.y2) - Math.max(box.y1, other.y1), 0);
      const inter = interW * interH;
      const union = area[current] + area[index] - inter;
      const iou = union > 0 ? inter / Math.max(union, 1e-9) : 0;
      return iou <= iouThreshold;
    });
  }
  return keep;
}

/**
 * Decode `[1, 4 + nc, 8400]` channel-first raw output into detections expressed
 * in **original image** pixels.
 */
export function postprocessYolo11(
  raw: ArrayLike<number>,
  meta: LetterboxMeta,
  options: PostprocessOptions = {},
): Detection[] {
  const confThreshold = options.confThreshold ?? CONF_THRESHOLD;
  const iouThreshold = options.iouThreshold ?? IOU_THRESHOLD;
  const maxDet = options.maxDet ?? MAX_DET;
  const classAgnostic = options.classAgnostic ?? true;
  const numClasses = options.numClasses ?? NUM_CLASSES;
  const numAnchors = options.numAnchors ?? NUM_ANCHORS;

  const channels = 4 + numClasses;
  const expectedLength = channels * numAnchors;
  if (raw.length !== expectedLength) {
    throw new Error(
      `postprocessYolo11: expected ${expectedLength} values for [1, ${channels}, ${numAnchors}], got ${raw.length}`,
    );
  }

  // --- 1. decode, CHANNEL-FIRST: raw[c * numAnchors + i] -------------------
  const candidates: Candidate[] = [];
  const { scale, left, top, origWidth, origHeight } = meta;

  for (let i = 0; i < numAnchors; i += 1) {
    const cx = raw[i];
    const cy = raw[numAnchors + i];
    const w = raw[2 * numAnchors + i];
    const h = raw[3 * numAnchors + i];

    let bestScore = -Infinity;
    let bestClass = 0;
    for (let c = 0; c < numClasses; c += 1) {
      const score = raw[(4 + c) * numAnchors + i];
      if (score > bestScore) {
        bestScore = score;
        bestClass = c;
      }
    }

    // Strict `>`: identical to `confidences > conf_threshold` in the Python reference.
    if (!(bestScore > confThreshold)) continue;

    // --- 2. inverse letterbox back to original image pixels ---------------
    const x1 = clamp((cx - w / 2 - left) / scale, 0, origWidth);
    const x2 = clamp((cx + w / 2 - left) / scale, 0, origWidth);
    const y1 = clamp((cy - h / 2 - top) / scale, 0, origHeight);
    const y2 = clamp((cy + h / 2 - top) / scale, 0, origHeight);

    candidates.push({ x1, y1, x2, y2, score: bestScore, classId: bestClass });
  }

  if (candidates.length === 0) return [];

  // --- 3. NMS (class-agnostic by contract) -------------------------------
  let keptIndices: number[];
  if (classAgnostic) {
    keptIndices = nmsClassAgnostic(candidates, iouThreshold);
  } else {
    keptIndices = [];
    for (let classId = 0; classId < numClasses; classId += 1) {
      const localIndices: number[] = [];
      const localCandidates: Candidate[] = [];
      for (let i = 0; i < candidates.length; i += 1) {
        if (candidates[i].classId === classId) {
          localIndices.push(i);
          localCandidates.push(candidates[i]);
        }
      }
      for (const local of nmsClassAgnostic(localCandidates, iouThreshold)) {
        keptIndices.push(localIndices[local]);
      }
    }
    keptIndices.sort((a, b) => candidates[b].score - candidates[a].score);
  }

  // --- 4. cap at maxDet, drop degenerate boxes --------------------------
  const detections: Detection[] = [];
  for (const index of keptIndices.slice(0, maxDet)) {
    const candidate = candidates[index];
    if (candidate.x2 <= candidate.x1 || candidate.y2 <= candidate.y1) continue;
    const classId = candidate.classId;
    detections.push({
      bbox: [
        roundTo(candidate.x1, 4),
        roundTo(candidate.y1, 4),
        roundTo(candidate.x2, 4),
        roundTo(candidate.y2, 4),
      ],
      confidence: roundTo(candidate.score, 6),
      classId,
      className: CLASS_NAMES[classId] ?? (`class_${classId}` as ClassName),
    });
  }

  // Deterministic ordering identical to the Python reference.
  detections.sort((a, b) => (b.confidence - a.confidence) || (a.classId - b.classId) || (a.bbox[0] - b.bbox[0]));
  return detections;
}

function clamp(value: number, min: number, max: number): number {
  return value < min ? min : value > max ? max : value;
}
