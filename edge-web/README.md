# Browser-side mask detection

The browser client runs YOLO11 inference in a Web Worker and renders detections over camera, image, or video input. It supports WebGPU and WebAssembly model routes.

## Quick start

Requirements: Node.js 22.12 or later.

```bash
cd edge-web
npm ci
npm run dev
```

The local server is available at <http://127.0.0.1:5273>. It configures the cross-origin isolation headers needed by the multithreaded WebAssembly runtime.

## Build and test

```bash
npm run typecheck
npm test
npm run build
npm run preview
```

The production static package is assembled with:

```bash
npm run build:prod
npm run serve:static
npm run smoke:static
```

## Runtime assets

- ONNX models are read from `artifacts/edge_v2/` and copied into the assembled package.
- Golden inputs and expected detections are read from `artifacts/golden_v2/`.
- ONNX Runtime Web assets are self-hosted under `/ort/`.
- The Worker transfers image frames and closes each `ImageBitmap` after processing.
- The video pipeline keeps only the latest pending frame instead of building a queue.
