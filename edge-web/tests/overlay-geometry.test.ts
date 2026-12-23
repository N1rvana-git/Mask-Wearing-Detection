import { describe, expect, it } from 'vitest';

import {
  computeObjectFitContain,
  flipBboxHorizontal,
  mapBboxToView,
  projectDetections,
} from '../src/app/geometry';

/**
 * Phase 4 §3: overlay geometry.
 *
 * The mirror rule is a hard requirement ("文字标签绝不左右镜像"), and the
 * object-fit maths decides whether boxes land on faces on a 16:9 screen showing
 * a 4:3 camera. Both are pure functions and are pinned here.
 */
describe('object-fit: contain mapping', () => {
  it('letterboxes a 4:3 source into a 16:9-wide viewport with side bars', () => {
    // 640x480 source inside 800x600: 640*1.25 = 800, 480*1.25 = 600 exactly.
    const exact = computeObjectFitContain(640, 480, 800, 600);
    expect(exact.scale).toBe(1.25);
    expect(exact.offsetX).toBe(0);
    expect(exact.offsetY).toBe(0);

    // 1024x930 inside 800x600: height-bound, so horizontal bars appear.
    const fit = computeObjectFitContain(1024, 930, 800, 600);
    expect(fit.scale).toBeCloseTo(600 / 930, 10);
    expect(fit.displayHeight).toBeCloseTo(600, 10);
    expect(fit.displayWidth).toBeCloseTo((1024 * 600) / 930, 10);
    expect(fit.offsetY).toBe(0);
    expect(fit.offsetX).toBeCloseTo((800 - (1024 * 600) / 930) / 2, 10);
  });

  it('centres a portrait source with side bars', () => {
    const fit = computeObjectFitContain(480, 640, 800, 800);
    expect(fit.scale).toBe(1.25);
    expect(fit.displayWidth).toBe(600);
    expect(fit.offsetX).toBe(100);
    expect(fit.offsetY).toBe(0);
  });

  it('maps a box through the mapping without distorting it', () => {
    const fit = computeObjectFitContain(640, 480, 800, 600);
    expect(mapBboxToView([100, 50, 200, 150], fit)).toEqual([125, 62.5, 250, 187.5]);
  });

  it('rejects degenerate sizes instead of dividing by zero', () => {
    expect(() => computeObjectFitContain(0, 480, 800, 600)).toThrow(/source size/);
    expect(() => computeObjectFitContain(640, 480, 0, 600)).toThrow(/viewport/);
  });
});

describe('front-camera mirror correction', () => {
  it('flips x only: x1\' = W - x2, x2\' = W - x1', () => {
    expect(flipBboxHorizontal([100, 50, 200, 150], 640)).toEqual([440, 50, 540, 150]);
    // A box touching the left edge ends up touching the right edge.
    expect(flipBboxHorizontal([0, 10, 64, 20], 640)).toEqual([576, 10, 640, 20]);
  });

  it('is an involution (flipping twice returns the original box)', () => {
    const box = [12.5, 30, 300.25, 400] as const;
    expect(flipBboxHorizontal(flipBboxHorizontal(box, 640), 640)).toEqual([...box]);
  });

  it('mirrors boxes in source space before the contain mapping', () => {
    const source = { width: 640, height: 480 };
    const normal = projectDetections(
      [{ bbox: [100, 50, 200, 150], confidence: 0.85, className: 'R_mask' }],
      source.width,
      source.height,
      640,
      480,
      false,
    );
    const mirrored = projectDetections(
      [{ bbox: [100, 50, 200, 150], confidence: 0.85, className: 'R_mask' }],
      source.width,
      source.height,
      640,
      480,
      true,
    );

    expect(normal[0]).toMatchObject({ x1: 100, x2: 200, y1: 50, y2: 150 });
    expect(mirrored[0]).toMatchObject({ x1: 440, x2: 540, y1: 50, y2: 150 });
  });

  it('never mirrors the label itself, only its anchor', () => {
    const [box] = projectDetections(
      [{ bbox: [100, 50, 200, 150], confidence: 0.856, className: 'R_mask' }],
      640,
      480,
      640,
      480,
      true,
    );
    // Text content is unchanged and would render left-to-right: "R_mask 86%".
    expect(box.label).toBe('R_mask 86%');
    // Only the anchor moved to the mirrored box's left edge.
    expect(box.labelX).toBe(440);
  });

  it('clamps the label anchor into the viewport', () => {
    const [box] = projectDetections(
      [{ bbox: [600, 0, 640, 40], confidence: 0.5, className: 'N_mask' }],
      640,
      480,
      640,
      480,
      true,
    );
    // Mirrored box starts at x=0; label anchor must not be negative.
    expect(box.labelX).toBe(0);
    expect(box.labelY).toBeGreaterThanOrEqual(0);
  });

  it('returns no boxes for an empty detection list', () => {
    expect(projectDetections([], 640, 480, 800, 600, true)).toEqual([]);
  });
});
