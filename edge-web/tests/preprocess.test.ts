import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';

import {
  INPUT_SIZE,
  PAD_VALUE,
  computeLetterbox,
  rgbaToNchwFloat32,
  roundHalfEven,
} from '../src/engine/preprocess';

/**
 * The letterbox contract is frozen in `artifacts/golden_v2/expected.json`. The test
 * reads that file directly (read-only) so the assertions cannot silently drift
 * from the recorded golden vector.
 */
const expected = JSON.parse(
  readFileSync(fileURLToPath(new URL('../../artifacts/golden_v2/expected.json', import.meta.url)), 'utf8'),
) as {
  image: { width: number; height: number };
  preprocess: {
    scale: number;
    left: number;
    top: number;
    pad_value: number;
    pad_x: number;
    pad_y: number;
    tensor_first10: number[];
  };
};

describe('computeLetterbox (frozen contract)', () => {
  it('reproduces expected.json geometry for 1024x930', () => {
    const meta = computeLetterbox(expected.image.width, expected.image.height);

    expect(meta.scale).toBe(0.625); // 640/1024 exactly
    expect(meta.scale).toBe(expected.preprocess.scale);
    expect(meta.left).toBe(0);
    expect(meta.left).toBe(expected.preprocess.left);
    expect(meta.top).toBe(29);
    expect(meta.top).toBe(expected.preprocess.top);
    expect(meta.padY).toBe(29.5);
    expect(meta.padY).toBe(expected.preprocess.pad_y);
    expect(meta.padX).toBe(0);
    expect(meta.newWidth).toBe(640);
    expect(meta.newHeight).toBe(581); // round(930 * 0.625) = round(581.25)
    expect(meta.inputSize).toBe(INPUT_SIZE);
    expect(meta.padValue).toBe(PAD_VALUE);
    expect(meta.padValue).toBe(expected.preprocess.pad_value);
  });

  it('is an identity letterbox for a square 640x640 input', () => {
    const meta = computeLetterbox(640, 640);
    expect(meta.scale).toBe(1);
    expect(meta.newWidth).toBe(640);
    expect(meta.newHeight).toBe(640);
    expect(meta.left).toBe(0);
    expect(meta.top).toBe(0);
    expect(meta.padX).toBe(0);
    expect(meta.padY).toBe(0);
  });

  it('centres a 480x640 portrait image horizontally', () => {
    const meta = computeLetterbox(480, 640);
    expect(meta.scale).toBe(1); // min(640/480, 640/640) = 1
    expect(meta.newWidth).toBe(480);
    expect(meta.newHeight).toBe(640);
    expect(meta.padX).toBe(80);
    expect(meta.left).toBe(80); // round(79.9)
    expect(meta.top).toBe(0); // round(-0.1) -> 0, not -0
    expect(Object.is(meta.top, -0)).toBe(false);
  });

  it('uses Python half-to-even rounding, not Math.round half-up', () => {
    // 641x1280 -> r = 0.5 -> width * r = 320.5 (an exact tie).
    const meta = computeLetterbox(641, 1280);
    expect(meta.scale).toBe(0.5);
    expect(meta.newWidth).toBe(320); // half-to-even (matches Python int(round(x)))
    expect(Math.round(320.5)).toBe(321); // ... which Math.round would have produced
    expect(meta.newHeight).toBe(640);
  });

  it('rejects degenerate input sizes', () => {
    expect(() => computeLetterbox(0, 930)).toThrow(/invalid image size/);
    expect(() => computeLetterbox(1024, -1)).toThrow(/invalid image size/);
  });

  it('roundHalfEven matches Python round() on ties and non-ties', () => {
    expect(roundHalfEven(0.5)).toBe(0);
    expect(roundHalfEven(1.5)).toBe(2);
    expect(roundHalfEven(2.5)).toBe(2);
    expect(roundHalfEven(3.5)).toBe(4);
    expect(roundHalfEven(581.25)).toBe(581);
    expect(roundHalfEven(-0.1)).toBe(0);
  });
});

describe('rgbaToNchwFloat32', () => {
  it('writes an all-pad canvas as exactly 114/255 in every channel', () => {
    const rgba = new Uint8ClampedArray(4 * 4 * 4).fill(PAD_VALUE);
    // Alpha must not leak into the tensor.
    for (let i = 3; i < rgba.length; i += 4) rgba[i] = 255;
    const out = new Float32Array(3 * 4 * 4);

    const returned = rgbaToNchwFloat32(rgba, 4, 4, out);

    expect(returned).toBe(out); // same buffer, no reallocation
    expect(out[0]).toBe(Math.fround(PAD_VALUE / 255));
    expect(Math.abs(out[0] - 0.44705883)).toBeLessThan(1e-8);
    for (let i = 0; i < out.length; i += 1) {
      expect(out[i]).toBe(Math.fround(PAD_VALUE / 255));
    }
  });

  it('lays pixels out as RGB planes (NCHW), not as interleaved RGB', () => {
    // 2x2 image: red, green / blue, pad
    const rgba = new Uint8ClampedArray([
      255, 0, 0, 255,
      0, 255, 0, 255,
      0, 0, 255, 255,
      114, 114, 114, 255,
    ]);
    const out = new Float32Array(3 * 2 * 2);

    rgbaToNchwFloat32(rgba, 2, 2, out);

    const pad = Math.fround(114 / 255);
    expect(Array.from(out)).toEqual([
      // R plane
      1, 0, 0, pad,
      // G plane
      0, 1, 0, pad,
      // B plane
      0, 0, 1, pad,
    ]);
  });

  it('fails loudly on mismatched buffer sizes instead of writing out of bounds', () => {
    const rgba = new Uint8ClampedArray(4 * 4 * 4);
    expect(() => rgbaToNchwFloat32(rgba, 4, 4, new Float32Array(3 * 4 * 3))).toThrow(/out\.length/);
    expect(() => rgbaToNchwFloat32(new Uint8ClampedArray(10), 4, 4, new Float32Array(48))).toThrow(/RGBA values/);
  });

  it('fills exactly the golden tensor budget of 3*640*640 floats', () => {
    const out = new Float32Array(3 * INPUT_SIZE * INPUT_SIZE);
    expect(out.length).toBe(1_228_800);
    expect(out.byteLength).toBe(4_915_200); // 4.9 MB, allocated once per engine
  });

  it('keeps the golden first-10 pad value after a full-size conversion', () => {
    const rgba = new Uint8ClampedArray(INPUT_SIZE * INPUT_SIZE * 4).fill(PAD_VALUE);
    const out = new Float32Array(3 * INPUT_SIZE * INPUT_SIZE);
    rgbaToNchwFloat32(rgba, INPUT_SIZE, INPUT_SIZE, out);
    for (let i = 0; i < 10; i += 1) {
      expect(out[i]).toBeCloseTo(expected.preprocess.tensor_first10[i], 7);
    }
  });
});
