/**
 * Golden-vector reconciliation helpers (Phase 3 harness).
 *
 * Mirrors `scripts/edge_common.py::match_detections` / `bbox_iou` so the browser
 * numbers can be compared with `artifacts/golden_v2/expected.json` using exactly the
 * same greedy matching rule the Python reference used.
 */

import type { Bbox, Detection } from './engine/postprocess';

export interface TensorStats {
  length: number;
  mean: number;
  std: number;
  min: number;
  max: number;
  first10: number[];
}

/** Mean / std / range / first 10 values of a tensor buffer (float64 accumulation). */
export function summarizeTensor(buffer: Float32Array): TensorStats {
  const length = buffer.length;
  if (length === 0) throw new Error('summarizeTensor: empty buffer');
  let sum = 0;
  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < length; i += 1) {
    const value = buffer[i];
    sum += value;
    if (value < min) min = value;
    if (value > max) max = value;
  }
  const mean = sum / length;
  let squared = 0;
  for (let i = 0; i < length; i += 1) {
    const delta = buffer[i] - mean;
    squared += delta * delta;
  }
  const std = Math.sqrt(squared / length);
  return {
    length,
    mean,
    std,
    min,
    max,
    first10: Array.from(buffer.subarray(0, 10)),
  };
}

export function bboxIou(a: readonly number[], b: readonly number[]): number {
  const interX1 = Math.max(a[0], b[0]);
  const interY1 = Math.max(a[1], b[1]);
  const interX2 = Math.min(a[2], b[2]);
  const interY2 = Math.min(a[3], b[3]);
  const inter = Math.max(0, interX2 - interX1) * Math.max(0, interY2 - interY1);
  const areaA = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
  const areaB = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
  const union = areaA + areaB - inter;
  return union > 0 ? inter / union : 0;
}

export interface DetectionMatchRow {
  row: number;
  status: 'matched' | 'only_in_reference' | 'only_in_candidate';
  refIndex: number | null;
  candIndex: number | null;
  refClassName: string | null;
  candClassName: string | null;
  classMatch: boolean | null;
  iou: number;
  refBbox: Bbox | null;
  candBbox: Bbox | null;
  /** Max absolute per-coordinate deviation over the 4 box edges, in original-image px. */
  maxCoordDevPx: number | null;
  centerDevPx: number | null;
  confDev: number | null;
  refConfidence: number | null;
  candConfidence: number | null;
}

export interface ComparisonSummary {
  refCount: number;
  candCount: number;
  matched: number;
  matchRate: number;
  onlyInReference: number;
  onlyInCandidate: number;
  classMismatch: number;
  meanIou: number;
  minIou: number;
  maxCoordDevPx: number;
  maxCenterDevPx: number;
  maxConfDev: number;
  /** Index (1-based row) of the reference box that produced `maxCoordDevPx`. */
  worstBoxRefIndex: number | null;
}

export interface DetectionComparison {
  rows: DetectionMatchRow[];
  summary: ComparisonSummary;
}

/**
 * Greedy IoU matching: for each reference box take the best unused candidate;
 * accept when `iou >= threshold`. Unmatched entries are appended so the table
 * shows misses and false positives explicitly.
 */
export function compareDetections(
  reference: readonly Detection[],
  candidate: readonly Detection[],
  iouThreshold = 0.5,
): DetectionComparison {
  const used = new Set<number>();
  const pairs: Array<{ refIndex: number; candIndex: number; iou: number }> = [];

  for (let i = 0; i < reference.length; i += 1) {
    let bestIndex = -1;
    let bestIou = 0;
    for (let j = 0; j < candidate.length; j += 1) {
      if (used.has(j)) continue;
      const iou = bboxIou(reference[i].bbox, candidate[j].bbox);
      if (iou > bestIou) {
        bestIou = iou;
        bestIndex = j;
      }
    }
    if (bestIndex >= 0 && bestIou >= iouThreshold) {
      used.add(bestIndex);
      pairs.push({ refIndex: i, candIndex: bestIndex, iou: bestIou });
    }
  }

  const rows: DetectionMatchRow[] = [];
  let classMismatch = 0;
  let maxCoordDevPx = 0;
  let maxCenterDevPx = 0;
  let maxConfDev = 0;
  let worstBoxRefIndex: number | null = null;

  for (const pair of pairs) {
    const ref = reference[pair.refIndex];
    const cand = candidate[pair.candIndex];
    let coordDev = 0;
    for (let k = 0; k < 4; k += 1) {
      coordDev = Math.max(coordDev, Math.abs(ref.bbox[k] - cand.bbox[k]));
    }
    const refCx = (ref.bbox[0] + ref.bbox[2]) / 2;
    const refCy = (ref.bbox[1] + ref.bbox[3]) / 2;
    const candCx = (cand.bbox[0] + cand.bbox[2]) / 2;
    const candCy = (cand.bbox[1] + cand.bbox[3]) / 2;
    const centerDev = Math.max(Math.abs(refCx - candCx), Math.abs(refCy - candCy));
    const confDev = Math.abs(ref.confidence - cand.confidence);
    const classMatch = ref.classId === cand.classId;
    if (!classMatch) classMismatch += 1;
    if (coordDev > maxCoordDevPx) {
      maxCoordDevPx = coordDev;
      worstBoxRefIndex = pair.refIndex + 1;
    }
    maxCenterDevPx = Math.max(maxCenterDevPx, centerDev);
    maxConfDev = Math.max(maxConfDev, confDev);

    rows.push({
      row: rows.length + 1,
      status: 'matched',
      refIndex: pair.refIndex + 1,
      candIndex: pair.candIndex + 1,
      refClassName: ref.className,
      candClassName: cand.className,
      classMatch,
      iou: pair.iou,
      refBbox: ref.bbox,
      candBbox: cand.bbox,
      maxCoordDevPx: coordDev,
      centerDevPx: centerDev,
      confDev,
      refConfidence: ref.confidence,
      candConfidence: cand.confidence,
    });
  }

  for (let i = 0; i < reference.length; i += 1) {
    if (pairs.some((pair) => pair.refIndex === i)) continue;
    const ref = reference[i];
    rows.push({
      row: rows.length + 1,
      status: 'only_in_reference',
      refIndex: i + 1,
      candIndex: null,
      refClassName: ref.className,
      candClassName: null,
      classMatch: null,
      iou: 0,
      refBbox: ref.bbox,
      candBbox: null,
      maxCoordDevPx: null,
      centerDevPx: null,
      confDev: null,
      refConfidence: ref.confidence,
      candConfidence: null,
    });
  }

  for (let j = 0; j < candidate.length; j += 1) {
    if (used.has(j)) continue;
    const cand = candidate[j];
    rows.push({
      row: rows.length + 1,
      status: 'only_in_candidate',
      refIndex: null,
      candIndex: j + 1,
      refClassName: null,
      candClassName: cand.className,
      classMatch: null,
      iou: 0,
      refBbox: null,
      candBbox: cand.bbox,
      maxCoordDevPx: null,
      centerDevPx: null,
      confDev: null,
      refConfidence: null,
      candConfidence: cand.confidence,
    });
  }

  const ious = pairs.map((pair) => pair.iou);
  return {
    rows,
    summary: {
      refCount: reference.length,
      candCount: candidate.length,
      matched: pairs.length,
      matchRate: reference.length > 0 ? pairs.length / reference.length : 1,
      onlyInReference: reference.length - pairs.length,
      onlyInCandidate: candidate.length - pairs.length,
      classMismatch,
      meanIou: ious.length > 0 ? ious.reduce((a, b) => a + b, 0) / ious.length : 0,
      minIou: ious.length > 0 ? Math.min(...ious) : 0,
      maxCoordDevPx,
      maxCenterDevPx,
      maxConfDev,
      worstBoxRefIndex,
    },
  };
}
