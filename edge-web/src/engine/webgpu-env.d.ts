/**
 * Minimal ambient WebGPU types.
 *
 * The project intentionally does not depend on `@webgpu/types`: the engine only
 * needs adapter probing for diagnostics (the actual GPU work happens inside
 * onnxruntime-web). Declaring the three members used here keeps the dependency
 * surface at exactly one runtime package.
 */

interface GPUAdapterInfo {
  readonly vendor: string;
  readonly architecture: string;
  readonly device: string;
  readonly description: string;
}

interface GPUAdapter {
  readonly info?: GPUAdapterInfo;
  requestAdapterInfo?(): Promise<GPUAdapterInfo>;
}

interface GPU {
  requestAdapter(options?: { powerPreference?: 'low-power' | 'high-performance' }): Promise<GPUAdapter | null>;
}

interface Navigator {
  readonly gpu?: GPU;
}

interface PerformanceMemory {
  readonly usedJSHeapSize: number;
  readonly totalJSHeapSize: number;
  readonly jsHeapSizeLimit: number;
}

interface Performance {
  readonly memory?: PerformanceMemory;
}
