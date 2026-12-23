/**
 * Frame sources for the interaction layer.
 *
 * The pipeline only needs a `CanvasImageSource` plus its intrinsic size, which
 * keeps the camera, a local video file, a still image and the synthetic test
 * stream behind one interface. That is what makes the 10 s / 30 fps E2E
 * reproducible on a machine without a webcam (the synthetic canvas is a real
 * 30 fps pixel producer, not a pre-recorded file).
 */

export type SourceKind = 'camera' | 'video-file' | 'image-file' | 'synthetic' | 'face-stream';

export interface SourceSize {
  width: number;
  height: number;
}

export interface FrameSource {
  readonly kind: SourceKind;
  readonly label: string;
  /** Element handed to `createImageBitmap()`. */
  readonly element: HTMLVideoElement | HTMLImageElement | HTMLCanvasElement;
  start(): Promise<void>;
  stop(): void;
  /** Intrinsic size, or `null` while the first frame is not decodable yet. */
  size(): SourceSize | null;
  isFrameAvailable(): boolean;
}

/** User-facing message for a `getUserMedia` rejection. */
export function describeCameraError(error: unknown): string {
  const name = error instanceof Error ? error.name : String(error);
  switch (name) {
    case 'NotAllowedError':
    case 'SecurityError':
      return '摄像头权限被拒绝：请在浏览器地址栏放开摄像头权限后重试。';
    case 'NotFoundError':
    case 'DevicesNotFoundError':
      return '未检测到可用摄像头设备：可改用「本地文件」或「合成测试流」。';
    case 'NotReadableError':
    case 'TrackStartError':
      return '摄像头被其他应用占用或无法读取，请关闭占用后重试。';
    case 'OverconstrainedError':
      return '当前摄像头不支持所选分辨率，请换一个分辨率预设。';
    default:
      return `摄像头启动失败：${error instanceof Error ? error.message : String(error)}`;
  }
}

export interface CameraOptions {
  facingMode: 'user' | 'environment';
  width: number;
  height: number;
}

export class CameraSource implements FrameSource {
  readonly kind = 'camera' as const;
  readonly element: HTMLVideoElement;
  private stream: MediaStream | null = null;

  constructor(
    private readonly video: HTMLVideoElement,
    private readonly options: CameraOptions,
  ) {
    this.element = video;
    this.video.autoplay = true;
    this.video.muted = true;
    this.video.playsInline = true;
  }

  get label(): string {
    return `摄像头 ${this.options.facingMode === 'user' ? '前置' : '后置'} ${this.options.width}x${this.options.height}`;
  }

  async start(): Promise<void> {
    this.stop();
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error('当前上下文不支持 getUserMedia（需要 https 或 localhost）。');
    }
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        facingMode: { ideal: this.options.facingMode },
        width: { ideal: this.options.width },
        height: { ideal: this.options.height },
      },
    });
    this.stream = stream;
    this.video.srcObject = stream;
    await this.video.play();
    // `videoWidth` is 0 until metadata arrives; wait for it so the first frame
    // is not silently skipped by the capture loop.
    await waitForVideoFrame(this.video, 5000);
  }

  stop(): void {
    const stream = this.stream;
    this.stream = null;
    if (stream) {
      // Every track must be stopped: leaving the camera light on is a privacy bug.
      for (const track of stream.getTracks()) track.stop();
    }
    this.video.srcObject = null;
  }

  size(): SourceSize | null {
    return this.video.videoWidth > 0 && this.video.videoHeight > 0
      ? { width: this.video.videoWidth, height: this.video.videoHeight }
      : null;
  }

  isFrameAvailable(): boolean {
    return this.video.readyState >= 2 /* HAVE_CURRENT_DATA */ && this.video.videoWidth > 0;
  }
}

export class VideoFileSource implements FrameSource {
  readonly kind = 'video-file' as const;
  readonly element: HTMLVideoElement;
  private objectUrl: string | null = null;

  constructor(
    private readonly video: HTMLVideoElement,
    private readonly file: File,
  ) {
    this.element = video;
    this.video.autoplay = true;
    this.video.muted = true;
    this.video.loop = true;
    this.video.playsInline = true;
  }

  get label(): string {
    return `本地视频 ${this.file.name}`;
  }

  async start(): Promise<void> {
    this.stop();
    this.objectUrl = URL.createObjectURL(this.file);
    this.video.srcObject = null;
    this.video.src = this.objectUrl;
    await this.video.play();
    await waitForVideoFrame(this.video, 10000);
  }

  stop(): void {
    this.video.pause();
    this.video.removeAttribute('src');
    this.video.load();
    if (this.objectUrl) {
      URL.revokeObjectURL(this.objectUrl);
      this.objectUrl = null;
    }
  }

  size(): SourceSize | null {
    return this.video.videoWidth > 0 && this.video.videoHeight > 0
      ? { width: this.video.videoWidth, height: this.video.videoHeight }
      : null;
  }

  isFrameAvailable(): boolean {
    return this.video.readyState >= 2 && this.video.videoWidth > 0;
  }
}

export class ImageSource implements FrameSource {
  readonly kind = 'image-file' as const;
  readonly element: HTMLImageElement;
  private objectUrl: string | null = null;

  constructor(
    private readonly image: HTMLImageElement,
    private readonly source: { url?: string; file?: File; label: string },
  ) {
    this.element = image;
  }

  get label(): string {
    return this.source.label;
  }

  async start(): Promise<void> {
    this.stop();
    const url = this.source.url ?? (this.source.file ? URL.createObjectURL(this.source.file) : null);
    if (!url) throw new Error('ImageSource: no url or file provided');
    if (!this.source.url) this.objectUrl = url;
    this.image.src = url;
    if (typeof this.image.decode === 'function') {
      try {
        await this.image.decode();
      } catch {
        await waitForImageLoad(this.image, 10000);
      }
    } else {
      await waitForImageLoad(this.image, 10000);
    }
  }

  stop(): void {
    this.image.removeAttribute('src');
    if (this.objectUrl) {
      URL.revokeObjectURL(this.objectUrl);
      this.objectUrl = null;
    }
  }

  size(): SourceSize | null {
    return this.image.naturalWidth > 0 && this.image.naturalHeight > 0
      ? { width: this.image.naturalWidth, height: this.image.naturalHeight }
      : null;
  }

  isFrameAvailable(): boolean {
    return this.image.complete && this.image.naturalWidth > 0;
  }
}

/**
 * Synthetic 30 fps canvas stream for webcam-less / deterministic E2E runs.
 *
 * It repaints at a fixed 30 Hz (independent of rAF, exactly like a camera would
 * deliver frames) with moving geometry, so the capture path really produces
 * changing pixels and the Canvas 2D readback is not optimised away.
 */
export class SyntheticSource implements FrameSource {
  readonly kind = 'synthetic' as const;
  readonly element: HTMLCanvasElement;
  private timer: number | null = null;
  private frame = 0;

  constructor(
    private readonly canvas: HTMLCanvasElement,
    size: SourceSize = { width: 640, height: 480 },
    private readonly fps = 30,
  ) {
    this.element = canvas;
    this.canvas.width = size.width;
    this.canvas.height = size.height;
  }

  get label(): string {
    return `合成测试流 ${this.canvas.width}x${this.canvas.height} @${this.fps}fps`;
  }

  async start(): Promise<void> {
    this.stop();
    this.frame = 0;
    this.paint();
    this.timer = window.setInterval(() => {
      this.frame += 1;
      this.paint();
    }, Math.max(1, Math.round(1000 / this.fps)));
  }

  stop(): void {
    if (this.timer !== null) {
      window.clearInterval(this.timer);
      this.timer = null;
    }
  }

  size(): SourceSize | null {
    return { width: this.canvas.width, height: this.canvas.height };
  }

  isFrameAvailable(): boolean {
    return this.canvas.width > 0 && this.canvas.height > 0;
  }

  /** Paint one frame of the synthetic scene (also called once before the timer). */
  private paint(): void {
    const ctx = this.canvas.getContext('2d');
    if (!ctx) return;
    const { width: w, height: h } = this.canvas;
    const t = this.frame / this.fps;
    const gradient = ctx.createLinearGradient(0, 0, w, h);
    gradient.addColorStop(0, '#0b1220');
    gradient.addColorStop(1, '#1f2937');
    ctx.fillStyle = gradient;
    ctx.fillRect(0, 0, w, h);

    // Moving "people": rectangles with a head circle, plus a numeric counter so
    // consecutive frames are provably different.
    for (let i = 0; i < 3; i += 1) {
      const phase = t * (0.6 + i * 0.25) + i * 2.1;
      const cx = w * (0.2 + 0.3 * i) + Math.sin(phase) * 40;
      const cy = h * 0.55 + Math.cos(phase * 1.3) * 25;
      const bodyW = 70 + i * 12;
      const bodyH = 130 + i * 10;
      ctx.fillStyle = ['#334155', '#3f3f46', '#1f3a5f'][i];
      ctx.fillRect(cx - bodyW / 2, cy - bodyH / 2, bodyW, bodyH);
      ctx.beginPath();
      ctx.arc(cx, cy - bodyH / 2 - 18, 22, 0, Math.PI * 2);
      ctx.fillStyle = ['#f5d0a9', '#e8b98e', '#f0c9a4'][i];
      ctx.fill();
      // Mask rectangle: green / amber / red, one per figure.
      ctx.fillStyle = ['#22c55e', '#f59e0b', '#ef4444'][i];
      ctx.fillRect(cx - 18, cy - bodyH / 2 - 24, 36, 18);
    }

    ctx.fillStyle = 'rgba(255,255,255,0.85)';
    ctx.font = '600 18px ui-monospace, monospace';
    ctx.fillText(`synthetic frame ${this.frame} t=${t.toFixed(2)}s`, 16, 30);
    // A timer block that changes every frame defeats frame deduplication.
    ctx.fillStyle = `hsl(${(this.frame * 7) % 360} 70% 55%)`;
    ctx.fillRect(w - 90, h - 40, 70, 24);

    if (this.frame === 0) {
      ctx.fillStyle = 'rgba(148,163,184,0.9)';
      ctx.font = '500 14px ui-monospace, monospace';
      ctx.fillText('synthetic 640x480 @30fps test stream', 16, 54);
    }
  }
}

/**
 * E2E endurance source: a genuinely dynamic stream cut from the frozen real
 * face image. Each 30 Hz frame pans/zooms `sample.jpg`, so the network sees a
 * changing real-face image (not the synthetic stick figures) and detections
 * must remain four boxes throughout a multi-minute run.
 */
export class FaceStreamSource implements FrameSource {
  readonly kind = 'face-stream' as const;
  readonly element: HTMLCanvasElement;
  private timer: number | null = null;
  private image: HTMLImageElement | null = null;
  private frame = 0;

  constructor(
    private readonly canvas: HTMLCanvasElement,
    size: SourceSize = { width: 1024, height: 930 },
    private readonly fps = 30,
  ) {
    this.element = canvas;
    this.canvas.width = size.width;
    this.canvas.height = size.height;
  }

  get label(): string {
    return `真实人脸动态流 ${this.canvas.width}x${this.canvas.height} @${this.fps}fps`;
  }

  async start(): Promise<void> {
    this.stop();
    const image = new Image();
    image.decoding = 'async';
    this.image = image;
    const loaded = new Promise<void>((resolve, reject) => {
      const timer = window.setTimeout(() => reject(new Error('真实人脸动态流：sample.jpg 加载超时')), 10_000);
      image.addEventListener(
        'load',
        () => {
          window.clearTimeout(timer);
          resolve();
        },
        { once: true },
      );
      image.addEventListener(
        'error',
        () => {
          window.clearTimeout(timer);
          reject(new Error('真实人脸动态流：sample.jpg 解码失败'));
        },
        { once: true },
      );
    });
    image.src = '/golden/sample.jpg';
    await loaded;
    this.frame = 0;
    this.paint();
    this.timer = window.setInterval(() => {
      this.frame += 1;
      this.paint();
    }, Math.max(1, Math.round(1000 / this.fps)));
  }

  stop(): void {
    if (this.timer !== null) {
      window.clearInterval(this.timer);
      this.timer = null;
    }
    if (this.image) {
      this.image.src = '';
      this.image = null;
    }
  }

  size(): SourceSize | null {
    return { width: this.canvas.width, height: this.canvas.height };
  }

  isFrameAvailable(): boolean {
    return this.image !== null && this.image.complete && this.image.naturalWidth > 0;
  }

  private paint(): void {
    const ctx = this.canvas.getContext('2d', { alpha: false });
    const image = this.image;
    if (!ctx || !image) return;
    const t = this.frame / this.fps;
    const zoom = 1.055;
    const dx = Math.sin(t * 0.7) * 9;
    const dy = Math.cos(t * 0.5) * 7;
    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);
    ctx.save();
    // Cover the canvas: scale about the centre, then pan a few pixels so faces
    // move and consecutive frames are provably different.
    ctx.translate(this.canvas.width / 2 + dx, this.canvas.height / 2 + dy);
    ctx.scale(zoom, zoom);
    ctx.drawImage(
      image,
      -this.canvas.width / 2,
      -this.canvas.height / 2,
      this.canvas.width,
      this.canvas.height,
    );
    ctx.restore();
  }
}

function waitForVideoFrame(video: HTMLVideoElement, timeoutMs: number): Promise<void> {
  if (video.videoWidth > 0) return Promise.resolve();
  return new Promise((resolve, reject) => {
    const timer = window.setTimeout(() => {
      cleanup();
      reject(new Error('等待视频首帧超时（检查文件是否为浏览器可解码的视频）'));
    }, timeoutMs);
    const onReady = (): void => {
      if (video.videoWidth > 0) {
        cleanup();
        resolve();
      }
    };
    const cleanup = (): void => {
      window.clearTimeout(timer);
      video.removeEventListener('loadedmetadata', onReady);
      video.removeEventListener('loadeddata', onReady);
    };
    video.addEventListener('loadedmetadata', onReady);
    video.addEventListener('loadeddata', onReady);
  });
}

function waitForImageLoad(image: HTMLImageElement, timeoutMs: number): Promise<void> {
  if (image.complete && image.naturalWidth > 0) return Promise.resolve();
  return new Promise((resolve, reject) => {
    const timer = window.setTimeout(() => {
      cleanup();
      reject(new Error('图片加载超时'));
    }, timeoutMs);
    const onLoad = (): void => {
      cleanup();
      if (image.naturalWidth > 0) resolve();
      else reject(new Error('图片解码失败'));
    };
    const onError = (): void => {
      cleanup();
      reject(new Error('图片加载失败'));
    };
    const cleanup = (): void => {
      window.clearTimeout(timer);
      image.removeEventListener('load', onLoad);
      image.removeEventListener('error', onError);
    };
    image.addEventListener('load', onLoad);
    image.addEventListener('error', onError);
  });
}
