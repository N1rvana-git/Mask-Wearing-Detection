/**
 * DOM element lookup, source factory and public Phase 4 E2E contract types.
 */

import type { BackendPreference } from '../engine';
import type { WorkerReadyMessage, WorkerStatusMessage } from '../worker/protocol';
import { setNodeText, type HudElements } from './hud';
import type { PipelineStats } from './metrics';
import type { ReconcileResult, StressFrameResult, StressFrameSpec } from './reconcile';
import {
  CameraSource,
  FaceStreamSource,
  ImageSource,
  SyntheticSource,
  VideoFileSource,
  type FrameSource,
} from './sources';

export const STAGE_LABELS: Record<WorkerStatusMessage['stage'], string> = {
  'loading-runtime': '加载 ORT 运行时',
  downloading: '下载模型',
  compiling: '编译会话',
  'warming-up': '预热',
  ready: '就绪',
  error: '初始化失败',
};

export type SourceSpec =
  | { kind: 'camera' }
  | { kind: 'synthetic' }
  | { kind: 'face-stream' }
  | { kind: 'sample-image' }
  | { kind: 'image-file'; file: File }
  | { kind: 'video-file'; file: File };

export interface ClientAudit {
  counters: { results: number; dropped: number; errors: number; status: number; ready: number; disposed: number };
  receivedFrameIds: number[];
}

export interface StopInfo {
  disposed: {
    closedBitmaps: number;
    pendingAtDispose: number;
    inFlightAtDispose: number;
    closeAudit?: {
      processed: number;
      superseded: number;
      notReady: number;
      disposed: number;
      guard: number;
    };
    maxConcurrentPumps?: number;
    messageAudit?: {
      framesReceived: number;
      resultsPosted: number;
      errorsPosted: number;
      droppedPosted: number;
    };
  } | null;
  heapBytesAfter: number | null;
  framesSent: number;
  results: number;
  droppedFrames: number;
}

export interface Phase4Api {
  readonly version: 1;
  start(options?: {
    backend?: BackendPreference;
    source?: 'synthetic' | 'camera' | 'sample-image' | 'face-stream';
  }): Promise<WorkerReadyMessage>;
  stop(): Promise<StopInfo>;
  runSampleOnce(options?: { backend?: BackendPreference }): Promise<ReconcileResult>;
  runFrameBatch(frames: StressFrameSpec[]): Promise<StressFrameResult[]>;
  getStats(): PipelineStats;
  resetStats(): void;
  getState(): {
    running: boolean;
    busy: boolean;
    backend: BackendPreference | null;
    ready: WorkerReadyMessage | null;
    source: string | null;
    mirror: boolean;
    projection: unknown;
    statusLog: string[];
    lifecycle: {
      starts: number;
      stops: number;
      workersDisposed: number;
      workerTerminated: number;
      sourceStops: number;
    };
    clientAudit: ClientAudit | null;
  };
  setMirror(mirror: boolean): void;
  measureHeap(): number | null;
}

export interface AppElements {
  video: HTMLVideoElement;
  still: HTMLImageElement;
  syntheticPreview: HTMLCanvasElement;
  overlay: HTMLCanvasElement;
  viewport: HTMLDivElement;
  placeholder: HTMLDivElement;
  backend: HTMLSelectElement;
  mirror: HTMLInputElement;
  facing: HTMLSelectElement;
  resolution: HTMLSelectElement;
  start: HTMLButtonElement;
  stop: HTMLButtonElement;
  camera: HTMLButtonElement;
  synthetic: HTMLButtonElement;
  sampleImage: HTMLButtonElement;
  pickImage: HTMLButtonElement;
  pickVideo: HTMLButtonElement;
  fileImage: HTMLInputElement;
  fileVideo: HTMLInputElement;
  stageName: HTMLSpanElement;
  stagePercent: HTMLSpanElement;
  stageMessage: HTMLSpanElement;
  progress: HTMLProgressElement;
  error: HTMLDivElement;
  sourceButtons: HTMLButtonElement[];
  hud: HudElements;
}

function mustGet<T extends HTMLElement>(doc: Document, id: string): T {
  const element = doc.getElementById(id);
  if (!element) throw new Error(`Phase 4 app: missing #${id}`);
  return element as T;
}

export function queryAppElements(doc: Document = document): AppElements {
  const camera = mustGet<HTMLButtonElement>(doc, 'btn-camera');
  const synthetic = mustGet<HTMLButtonElement>(doc, 'btn-synthetic');
  const sampleImage = mustGet<HTMLButtonElement>(doc, 'btn-sample');
  const pickImage = mustGet<HTMLButtonElement>(doc, 'btn-image');
  const pickVideo = mustGet<HTMLButtonElement>(doc, 'btn-video');

  return {
    video: mustGet<HTMLVideoElement>(doc, 'video'),
    still: mustGet<HTMLImageElement>(doc, 'still'),
    syntheticPreview: mustGet<HTMLCanvasElement>(doc, 'synthetic-preview'),
    overlay: mustGet<HTMLCanvasElement>(doc, 'overlay'),
    viewport: mustGet<HTMLDivElement>(doc, 'viewport'),
    placeholder: mustGet<HTMLDivElement>(doc, 'placeholder'),
    backend: mustGet<HTMLSelectElement>(doc, 'backend'),
    mirror: mustGet<HTMLInputElement>(doc, 'mirror'),
    facing: mustGet<HTMLSelectElement>(doc, 'facing'),
    resolution: mustGet<HTMLSelectElement>(doc, 'resolution'),
    start: mustGet<HTMLButtonElement>(doc, 'btn-start'),
    stop: mustGet<HTMLButtonElement>(doc, 'btn-stop'),
    camera,
    synthetic,
    sampleImage,
    pickImage,
    pickVideo,
    fileImage: mustGet<HTMLInputElement>(doc, 'file-image'),
    fileVideo: mustGet<HTMLInputElement>(doc, 'file-video'),
    stageName: mustGet<HTMLSpanElement>(doc, 'stage-name'),
    stagePercent: mustGet<HTMLSpanElement>(doc, 'stage-percent'),
    stageMessage: mustGet<HTMLSpanElement>(doc, 'stage-message'),
    progress: mustGet<HTMLProgressElement>(doc, 'stage-progress'),
    error: mustGet<HTMLDivElement>(doc, 'error-banner'),
    sourceButtons: [camera, synthetic, sampleImage, pickImage, pickVideo],
    hud: {
      backend: mustGet<HTMLElement>(doc, 'hud-backend'),
      model: mustGet<HTMLElement>(doc, 'hud-model'),
      init: mustGet<HTMLElement>(doc, 'hud-init'),
      adapter: mustGet<HTMLElement>(doc, 'hud-adapter'),
      coi: mustGet<HTMLElement>(doc, 'hud-coi'),
      threads: mustGet<HTMLElement>(doc, 'hud-threads'),
      pre: mustGet<HTMLElement>(doc, 'hud-pre'),
      infer: mustGet<HTMLElement>(doc, 'hud-infer'),
      post: mustGet<HTMLElement>(doc, 'hud-post'),
      e2e: mustGet<HTMLElement>(doc, 'hud-e2e'),
      inferFps: mustGet<HTMLElement>(doc, 'hud-infer-fps'),
      uiFps: mustGet<HTMLElement>(doc, 'hud-ui-fps'),
      rafP95: mustGet<HTMLElement>(doc, 'hud-raf-p95'),
      dropped: mustGet<HTMLElement>(doc, 'hud-dropped'),
      sent: mustGet<HTMLElement>(doc, 'hud-sent'),
      results: mustGet<HTMLElement>(doc, 'hud-results'),
      queue: mustGet<HTMLElement>(doc, 'hud-queue'),
      longTasks: mustGet<HTMLElement>(doc, 'hud-longtasks'),
      detections: mustGet<HTMLElement>(doc, 'hud-detections'),
      heap: mustGet<HTMLElement>(doc, 'hud-heap'),
      smoothing: mustGet<HTMLElement>(doc, 'hud-smoothing'),
    },
  };
}

export const setText = setNodeText;

export function describeSpec(
  spec: SourceSpec,
  cameraOptions: { facing: string; resolution: string },
): string {
  switch (spec.kind) {
    case 'camera':
      return `摄像头（${cameraOptions.facing === 'user' ? '前置' : '后置'}，${cameraOptions.resolution}）`;
    case 'synthetic':
      return '合成测试流 640×480 @30fps';
    case 'face-stream':
      return '真实人脸动态流 1024×930 @30fps';
    case 'sample-image':
      return '黄金样本 sample.jpg';
    case 'image-file':
      return `本地图片 ${spec.file.name}`;
    case 'video-file':
      return `本地视频 ${spec.file.name}`;
  }
}

export function describeError(error: unknown): string {
  return error instanceof Error ? `${error.name}: ${error.message}` : String(error);
}

/** Show exactly one preview layer (video / still image / synthetic canvas). */
export function showLayer(els: AppElements, layer: 'video' | 'still' | 'synthetic'): void {
  els.video.hidden = layer !== 'video';
  els.still.hidden = layer !== 'still';
  els.syntheticPreview.hidden = layer !== 'synthetic';
}

export async function createFrameSource(
  spec: SourceSpec,
  els: AppElements,
  captureFps: number,
): Promise<FrameSource> {
  switch (spec.kind) {
    case 'camera': {
      const [width, height] = els.resolution.value.split('x').map((part) => Number.parseInt(part, 10));
      const source = new CameraSource(els.video, {
        facingMode: els.facing.value === 'environment' ? 'environment' : 'user',
        width: Number.isFinite(width) ? width : 640,
        height: Number.isFinite(height) ? height : 480,
      });
      await source.start();
      showLayer(els, 'video');
      return source;
    }
    case 'synthetic': {
      const source = new SyntheticSource(els.syntheticPreview, { width: 640, height: 480 }, captureFps);
      await source.start();
      showLayer(els, 'synthetic');
      return source;
    }
    case 'face-stream': {
      const source = new FaceStreamSource(els.syntheticPreview, { width: 1024, height: 930 }, captureFps);
      await source.start();
      showLayer(els, 'synthetic');
      return source;
    }
    case 'sample-image': {
      const source = new ImageSource(els.still, { url: '/golden/sample.jpg', label: '黄金样本 sample.jpg' });
      await source.start();
      showLayer(els, 'still');
      return source;
    }
    case 'image-file': {
      const source = new ImageSource(els.still, { file: spec.file, label: `本地图片 ${spec.file.name}` });
      await source.start();
      showLayer(els, 'still');
      return source;
    }
    case 'video-file': {
      const source = new VideoFileSource(els.video, spec.file);
      await source.start();
      showLayer(els, 'video');
      return source;
    }
  }
}
