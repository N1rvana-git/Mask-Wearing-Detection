/**
 * 60 fps overlay renderer.
 *
 * Layering: `<video>` (object-fit: contain) and a transparent `<canvas>` are
 * both absolutely positioned over the same box, so the canvas is in the video's
 * CSS pixel space. The backing store is scaled by `devicePixelRatio` and the
 * context is pre-scaled, so every coordinate below is CSS px.
 *
 * Mirroring: only the `<video>` gets `transform: scaleX(-1)` (set from CSS/JS).
 * Boxes are flipped mathematically in source space (`x1' = W - x2`), and the
 * labels are painted afterwards in unmirrored canvas space, so text stays
 * readable - no reversed glyphs.
 *
 * The loop is deliberately *not* tied to inference: it repaints the latest
 * known boxes on every rAF tick, whether or not a new result arrived.
 */

import type { Detection } from '../engine';
import type { WorkerResultMessage } from '../worker/protocol';
import { projectDetections, type ProjectedBox } from './geometry';

export const CLASS_COLORS: Readonly<Record<string, string>> = Object.freeze({
  R_mask: '#22c55e', // properly worn - green
  W_mask: '#f59e0b', // incorrectly worn - amber
  N_mask: '#ef4444', // not worn - red
});

const FALLBACK_COLOR = '#38bdf8';

export interface OverlayRendererOptions {
  canvas: HTMLCanvasElement;
  video: HTMLVideoElement;
  isMirrored: () => boolean;
  /** Called once per rendered rAF frame (feeds the UI FPS meter). */
  onFrame?: (timestamp: number) => void;
}

interface LatestResult {
  frameId: number;
  detections: Detection[];
  width: number;
  height: number;
  receivedAt: number;
}

export class OverlayRenderer {
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;
  private readonly video: HTMLVideoElement;
  private readonly isMirrored: () => boolean;
  private readonly onFrame: ((timestamp: number) => void) | undefined;

  private rafId: number | null = null;
  private latest: LatestResult | null = null;
  private lastProjection: { boxes: ProjectedBox[]; viewWidth: number; viewHeight: number; mirrored: boolean } | null =
    null;
  private cssWidth = 0;
  private cssHeight = 0;
  private dpr = 0;
  private renderedFrames = 0;

  constructor(options: OverlayRendererOptions) {
    this.canvas = options.canvas;
    this.video = options.video;
    this.isMirrored = options.isMirrored;
    this.onFrame = options.onFrame;
    const context = options.canvas.getContext('2d', { alpha: true });
    if (!context) throw new Error('OverlayRenderer: 2d context unavailable');
    this.ctx = context;
    this.applyMirror();
  }

  get lastRenderedFrames(): number {
    return this.renderedFrames;
  }

  get projection(): { boxes: ProjectedBox[]; viewWidth: number; viewHeight: number; mirrored: boolean } | null {
    return this.lastProjection;
  }

  /** Keep the video's CSS mirroring in sync with the UI toggle. */
  applyMirror(): void {
    const mirrored = this.isMirrored();
    this.video.style.transform = mirrored ? 'scaleX(-1)' : '';
    // Only the video element is transformed; the canvas is never flipped.
  }

  /** Store the newest inference result. Never blocks, never renders inline. */
  setResult(message: WorkerResultMessage): void {
    this.latest = {
      frameId: message.frameId,
      detections: message.detections,
      width: message.width,
      height: message.height,
      receivedAt: performance.now(),
    };
  }

  clear(): void {
    this.latest = null;
    this.lastProjection = null;
  }

  start(): void {
    if (this.rafId !== null) return;
    const loop = (timestamp: number): void => {
      this.render(timestamp);
      this.rafId = requestAnimationFrame(loop);
    };
    this.rafId = requestAnimationFrame(loop);
  }

  stop(): void {
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    this.clear();
    this.clearCanvas();
  }

  private resizeIfNeeded(): boolean {
    const cssWidth = Math.max(1, Math.round(this.canvas.clientWidth));
    const cssHeight = Math.max(1, Math.round(this.canvas.clientHeight));
    const dpr = window.devicePixelRatio || 1;
    if (cssWidth === this.cssWidth && cssHeight === this.cssHeight && dpr === this.dpr) return false;
    this.cssWidth = cssWidth;
    this.cssHeight = cssHeight;
    this.dpr = dpr;
    this.canvas.width = Math.round(cssWidth * dpr);
    this.canvas.height = Math.round(cssHeight * dpr);
    return true;
  }

  private clearCanvas(): void {
    const ctx = this.ctx;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
  }

  private render(timestamp: number): void {
    this.resizeIfNeeded();
    const ctx = this.ctx;
    const viewWidth = this.cssWidth;
    const viewHeight = this.cssHeight;

    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, viewWidth, viewHeight);
    this.renderedFrames += 1;
    this.onFrame?.(timestamp);

    const latest = this.latest;
    if (!latest || latest.width <= 0 || latest.height <= 0) {
      this.lastProjection = null;
      return;
    }

    const mirrored = this.isMirrored();
    const boxes = projectDetections(
      latest.detections,
      latest.width,
      latest.height,
      viewWidth,
      viewHeight,
      mirrored,
    );
    this.lastProjection = { boxes, viewWidth, viewHeight, mirrored };

    const ageMs = performance.now() - latest.receivedAt;
    const stale = ageMs > 2000;
    ctx.globalAlpha = stale ? 0.45 : 1;
    for (const box of boxes) {
      this.drawBox(ctx, box, viewWidth, viewHeight);
    }
    ctx.globalAlpha = 1;

    if (stale) {
      ctx.font = '600 12px ui-monospace, SFMono-Regular, Consolas, monospace';
      ctx.fillStyle = 'rgba(248, 113, 113, 0.95)';
      ctx.fillText(`stalled: last result ${(ageMs / 1000).toFixed(1)} s ago`, 10, 18);
    }
  }

  private drawBox(
    ctx: CanvasRenderingContext2D,
    box: ProjectedBox,
    viewWidth: number,
    viewHeight: number,
  ): void {
    const color = CLASS_COLORS[box.className] ?? FALLBACK_COLOR;
    const width = Math.max(1, box.x2 - box.x1);
    const height = Math.max(1, box.y2 - box.y1);

    ctx.lineJoin = 'round';
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.strokeRect(box.x1, box.y1, width, height);

    // Corner accents: make thin boxes readable at 60 fps without heavy fills.
    const accent = Math.min(14, width / 3, height / 3);
    ctx.lineWidth = 3.5;
    ctx.beginPath();
    ctx.moveTo(box.x1, box.y1 + accent);
    ctx.lineTo(box.x1, box.y1);
    ctx.lineTo(box.x1 + accent, box.y1);
    ctx.moveTo(box.x2 - accent, box.y1);
    ctx.lineTo(box.x2, box.y1);
    ctx.lineTo(box.x2, box.y1 + accent);
    ctx.moveTo(box.x1, box.y2 - accent);
    ctx.lineTo(box.x1, box.y2);
    ctx.lineTo(box.x1 + accent, box.y2);
    ctx.moveTo(box.x2 - accent, box.y2);
    ctx.lineTo(box.x2, box.y2);
    ctx.lineTo(box.x2, box.y2 - accent);
    ctx.stroke();

    // --- label (never mirrored: drawn in canvas space, left-to-right) --------
    const fontSize = 13;
    ctx.font = `600 ${fontSize}px ui-monospace, SFMono-Regular, Consolas, monospace`;
    const textWidth = ctx.measureText(box.label).width;
    const padX = 5;
    const padY = 3;
    const labelW = textWidth + padX * 2;
    const labelH = fontSize + padY * 2;
    const labelX = Math.min(Math.max(0, box.labelX), Math.max(0, viewWidth - labelW));
    const above = box.labelY - labelH - 2;
    const labelY = above >= 0 ? above : Math.min(box.labelY + 2, Math.max(0, viewHeight - labelH));

    ctx.fillStyle = 'rgba(2, 6, 23, 0.82)';
    ctx.beginPath();
    ctx.roundRect(labelX, labelY, labelW, labelH, 3);
    ctx.fill();
    ctx.strokeStyle = color;
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.fillStyle = '#f8fafc';
    ctx.textBaseline = 'middle';
    ctx.fillText(box.label, labelX + padX, labelY + labelH / 2 + 0.5);
    ctx.textBaseline = 'alphabetic';
  }
}
