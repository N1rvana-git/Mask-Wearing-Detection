import { describe, expect, it } from 'vitest';

import { computeLetterbox } from '../src/engine/preprocess';
import {
  CONF_THRESHOLD,
  IOU_THRESHOLD,
  MAX_DET,
  NUM_ANCHORS,
  NUM_CLASSES,
  postprocessYolo11,
  type Detection,
} from '../src/engine/postprocess';

const NA = NUM_ANCHORS; // 8400
const RAW_LENGTH = (4 + NUM_CLASSES) * NA; // 58800

/** `[1, 7, 8400]` channel-first buffer, all zeros. */
function emptyRaw(): Float32Array {
  return new Float32Array(RAW_LENGTH);
}

/**
 * Write one anchor in the frozen **channel-first** layout:
 *   cx = raw[0*8400 + i], cy = raw[1*8400 + i], w = raw[2*8400 + i], h = raw[3*8400 + i],
 *   s_c = raw[(4+c)*8400 + i]
 */
function setAnchor(
  raw: Float32Array,
  index: number,
  cx: number,
  cy: number,
  w: number,
  h: number,
  scores: readonly [number, number, number],
): void {
  raw[index] = cx;
  raw[NA + index] = cy;
  raw[2 * NA + index] = w;
  raw[3 * NA + index] = h;
  raw[4 * NA + index] = scores[0];
  raw[5 * NA + index] = scores[1];
  raw[6 * NA + index] = scores[2];
}

const goldenMeta = computeLetterbox(1024, 930);
const squareMeta = computeLetterbox(640, 640);

describe('postprocessYolo11 contract constants', () => {
  it('matches the frozen thresholds recorded in expected.json', () => {
    expect(CONF_THRESHOLD).toBe(0.5);
    expect(IOU_THRESHOLD).toBe(0.45);
    expect(MAX_DET).toBe(300);
    expect(NUM_CLASSES).toBe(3);
    expect(NA).toBe(8400);
    expect(RAW_LENGTH).toBe(58800);
  });
});

describe('decode + letterbox inverse', () => {
  it('decodes one anchor and maps it back to original-image pixels', () => {
    const raw = emptyRaw();
    // box in 640 space: centre (320,320), 100x200
    setAnchor(raw, 100, 320, 320, 100, 200, [0.9, 0.1, 0.05]);

    const detections = postprocessYolo11(raw, goldenMeta);

    expect(detections).toHaveLength(1);
    const [detection] = detections;
    // x = (x640 - left)/scale, y = (y640 - top)/scale  (left=0, top=29, scale=0.625)
    expect(detection.bbox[0]).toBeCloseTo(432, 4);
    expect(detection.bbox[1]).toBeCloseTo(305.6, 4);
    expect(detection.bbox[2]).toBeCloseTo(592, 4);
    expect(detection.bbox[3]).toBeCloseTo(625.6, 4);
    expect(detection.confidence).toBeCloseTo(0.9, 6);
    expect(detection.classId).toBe(0);
    expect(detection.className).toBe('R_mask');
  });

  it('reads the raw buffer channel-first (row-major indexing must not decode)', () => {
    const raw = emptyRaw();
    // Real anchor 1, channel-first.
    setAnchor(raw, 1, 100, 200, 40, 60, [0.8, 0, 0]);
    // Decoy values planted at flat offsets a row-major reader (raw[i*7 + c]) would
    // read as anchor 1's box + a 0.99 confidence. They are actually channel-0
    // entries of anchors 7..13 and must be ignored.
    raw[7] = 300;
    raw[8] = 300;
    raw[9] = 20;
    raw[10] = 20;
    raw[11] = 0.99;
    raw[12] = 0;
    raw[13] = 0;

    const detections = postprocessYolo11(raw, goldenMeta);

    expect(detections).toHaveLength(1);
    expect(detections[0].confidence).toBeCloseTo(0.8, 6);
    expect(detections[0].bbox[0]).toBeCloseTo((100 - 20) / 0.625, 4); // 128
    expect(detections[0].bbox[1]).toBeCloseTo((200 - 30 - 29) / 0.625, 4); // 225.6
    expect(detections[0].bbox[2]).toBeCloseTo((100 + 20) / 0.625, 4); // 192
    expect(detections[0].bbox[3]).toBeCloseTo((200 + 30 - 29) / 0.625, 4); // 321.6
  });

  it('clips boxes that run past the image border', () => {
    const raw = emptyRaw();
    setAnchor(raw, 10, 630, 630, 100, 100, [0.9, 0, 0]);

    const [detection] = postprocessYolo11(raw, squareMeta);
    expect(detection.bbox).toEqual([580, 580, 640, 640]);
  });
});

describe('confidence filtering', () => {
  it('keeps strict > semantics (a score of exactly 0.5 is rejected)', () => {
    const raw = emptyRaw();
    setAnchor(raw, 10, 100, 100, 20, 20, [0.5, 0, 0]);
    setAnchor(raw, 2000, 300, 300, 20, 20, [0.5 + 1e-6, 0, 0]);

    const detections = postprocessYolo11(raw, squareMeta);

    expect(detections).toHaveLength(1);
    expect(detections[0].bbox[0]).toBeCloseTo(290, 3);
    expect(detections[0].confidence).toBeGreaterThan(0.5);
  });

  it('returns an empty list when nothing clears the threshold', () => {
    const raw = emptyRaw();
    setAnchor(raw, 42, 320, 320, 50, 50, [0.49, 0.2, 0.1]);
    expect(postprocessYolo11(raw, squareMeta)).toEqual([]);
  });
});

describe('NMS', () => {
  it('suppresses across classes (class-agnostic contract)', () => {
    const raw = emptyRaw();
    // Identical boxes, different classes: IoU = 1 -> only the top score survives.
    setAnchor(raw, 10, 320, 320, 100, 100, [0.9, 0, 0]); // R_mask
    setAnchor(raw, 11, 320, 320, 100, 100, [0, 0, 0.8]); // N_mask

    const detections = postprocessYolo11(raw, squareMeta);

    expect(detections).toHaveLength(1);
    expect(detections[0].classId).toBe(0);
    expect(detections[0].confidence).toBeCloseTo(0.9, 6);
  });

  it('only suppresses when IoU is strictly greater than the threshold', () => {
    const raw = emptyRaw();
    // A = [0,0,100,100] (area 10000)
    setAnchor(raw, 10, 50, 50, 100, 100, [0.9, 0, 0]);
    // B = [0,0,100,45]  (area 4500, intersection 4500, union 10000) -> IoU exactly 0.45
    setAnchor(raw, 11, 50, 22.5, 100, 45, [0.8, 0, 0]);

    expect(postprocessYolo11(raw, squareMeta, { iouThreshold: 0.45 })).toHaveLength(2);

    // Same A against a box with IoU = 0.5 must be suppressed.
    const raw2 = emptyRaw();
    setAnchor(raw2, 10, 50, 50, 100, 100, [0.9, 0, 0]);
    setAnchor(raw2, 11, 50, 25, 100, 50, [0.8, 0, 0]);
    expect(postprocessYolo11(raw2, squareMeta, { iouThreshold: 0.45 })).toHaveLength(1);
  });

  it('keeps overlapping boxes of different classes when class-aware mode is requested', () => {
    const raw = emptyRaw();
    setAnchor(raw, 10, 320, 320, 100, 100, [0.9, 0, 0]);
    setAnchor(raw, 11, 320, 320, 100, 100, [0, 0, 0.8]);

    const detections = postprocessYolo11(raw, squareMeta, { classAgnostic: false });
    expect(detections).toHaveLength(2);
  });
});

describe('maxDet truncation', () => {
  it('caps at 300 boxes and keeps the highest-scoring ones', () => {
    const raw = emptyRaw();
    const total = 400;
    for (let i = 0; i < total; i += 1) {
      const col = i % 20;
      const row = Math.floor(i / 20);
      // 8x8 boxes on a 32px grid: no overlap at all, so NMS keeps every one.
      setAnchor(raw, i, col * 32 + 16, row * 32 + 16, 8, 8, [0.9 - i * 0.0005, 0, 0]);
    }

    const detections = postprocessYolo11(raw, squareMeta);

    expect(detections).toHaveLength(MAX_DET);
    expect(detections[0].confidence).toBeCloseTo(0.9, 6);
    // 300th kept box is i = 299 -> 0.9 - 299 * 0.0005 = 0.7505
    expect(detections[MAX_DET - 1].confidence).toBeCloseTo(0.7505, 4);
  });

  it('drops degenerate boxes after the cap instead of back-filling', () => {
    const raw = emptyRaw();
    setAnchor(raw, 10, 100, 100, 0, 0, [0.9, 0, 0]); // zero area -> skipped
    expect(postprocessYolo11(raw, squareMeta)).toEqual([]);
  });
});

describe('ordering and class names', () => {
  it('sorts by confidence desc, then class id, then bbox[0]', () => {
    const raw = emptyRaw();
    setAnchor(raw, 10, 100, 100, 20, 20, [0.7, 0, 0]); // R_mask
    setAnchor(raw, 11, 300, 100, 20, 20, [0, 0.8, 0]); // W_mask
    setAnchor(raw, 12, 500, 100, 20, 20, [0, 0, 0.9]); // N_mask
    setAnchor(raw, 13, 200, 200, 20, 20, [0, 0.7, 0]); // W_mask, same conf as R -> class 0 first

    const detections = postprocessYolo11(raw, squareMeta);

    expect(detections.map((detection: Detection) => detection.className)).toEqual([
      'N_mask',
      'W_mask',
      'R_mask',
      'W_mask',
    ]);
    expect(detections.map((detection) => detection.classId)).toEqual([2, 1, 0, 1]);
    expect(detections[2].bbox[0]).toBeLessThan(detections[3].bbox[0]);
  });

  it('is pure: two consecutive calls return identical results', () => {
    const raw = emptyRaw();
    setAnchor(raw, 10, 320, 320, 100, 100, [0.9, 0.1, 0.2]);
    expect(postprocessYolo11(raw, squareMeta)).toEqual(postprocessYolo11(raw, squareMeta));
  });
});

describe('input validation', () => {
  it('rejects a buffer that is not [1,7,8400]', () => {
    expect(() => postprocessYolo11(new Float32Array(100), squareMeta)).toThrow(/expected 58800 values/);
  });
});
