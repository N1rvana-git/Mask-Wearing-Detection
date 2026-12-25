<div align="center">

# YOLO11n Mask-Wearing Detection

### Browser-side inference with a FastAPI fallback for WeChat Mini Program

YOLO11n · WebGPU · WebAssembly · ONNX Runtime · FastAPI

[![CI](https://github.com/N1rvana-git/Mask-Wearing-Detection/actions/workflows/ci.yml/badge.svg)](https://github.com/N1rvana-git/Mask-Wearing-Detection/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Node.js](https://img.shields.io/badge/Node.js-22%2B-339933?logo=nodedotjs&logoColor=white)](https://nodejs.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-005CED?logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![WebGPU](https://img.shields.io/badge/WebGPU-Edge_Inference-6A5ACD)](edge-web/)

[Overview](#overview) · [Features](#features) · [Quick start](#quick-start) · [Evaluation](#evaluation) · [Deployment](#deployment) · [Limitations](#limitations)

</div>

---

## Overview

A real-time, three-class mask-wearing detector built around a lightweight YOLO11n model. The project provides two independent inference paths:

| Client | Inference | Data handling |
| --- | --- | --- |
| Web browser | WebGPU or WebAssembly in a Web Worker | Images are processed locally |
| WeChat Mini Program | FastAPI over WebSocket with ONNX Runtime | Frames are sent to the configured server |

The browser path keeps inference off the UI thread. The Mini Program path uses an in-flight gate to skip frames while a request is pending, avoiding an unbounded queue on slow connections.

![Example mask detection result](docs/audit/assets/final_model/overview.jpg)

### Classes

| ID | Name | Meaning |
| ---: | --- | --- |
| 0 | `R_mask` | Mask worn correctly |
| 1 | `W_mask` | Mask worn incorrectly |
| 2 | `N_mask` | No mask |

## Features

- **Local browser inference:** WebGPU FP16 and WebAssembly FP32 model routes.
- **Responsive video pipeline:** inference runs in a Worker and rendering stays on the main UI loop.
- **Integrity-checked assets:** model and golden-vector manifests support SHA-256 verification.
- **Mini Program fallback:** WebSocket inference with bounded in-flight requests.
- **Deployable service:** Nginx serves the static client and proxies HTTP and WebSocket traffic to FastAPI.

## Quick start

### Browser client

Requirements: Node.js 22.12 or later and a supported browser.

```bash
cd edge-web
npm ci
npm run dev
```

The development server starts at <http://127.0.0.1:5273>. WebGPU availability depends on the browser, operating system, and graphics driver; WebAssembly is the fallback route.

### FastAPI inference service

Requirements: Python 3.11 and an ONNX model compatible with this project.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --require-hashes --no-deps -r requirements-inference.lock
$env:MASK_MODEL_PATH = "C:\models\yolo11n_mask_fp32_sim.onnx"
uvicorn backend.app:app --host 127.0.0.1 --port 5000
```

For production/runtime, install `requirements-inference.lock` as shown above. For development and tests, install the complete dev closure with `pip install --require-hashes --no-deps -r requirements-dev.lock`; it contains the runtime closure plus `pytest`, `httpx`, `black`, `flake8`, and `requests` for maintenance scripts. Both locks pin exact versions and contain SHA-256 hashes for the published distributions, which pip enforces with `--require-hashes`; the `requirements-*.txt` files remain the human-readable direct-dependency manifests.

On macOS or Linux, activate the environment with:

```bash
source .venv/bin/activate
```

The service defaults to `artifacts/edge_v2/yolo11n_mask_fp32_sim.onnx`; set `MASK_MODEL_PATH` to use a model at another location. Once running:

- Health: <http://127.0.0.1:5000/api/health>
- API schema: <http://127.0.0.1:5000/docs>

## API

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Service and model health |
| `GET` | `/api/model/info` | Loaded model details |
| `POST` | `/api/detect` | Detect objects in an uploaded image |
| `POST` | `/api/detect_base64` | Detect objects in a Base64 image |
| `POST` | `/api/batch_detect` | Detect objects in multiple images |
| `WebSocket` | `/ws` | Stream image frames and receive detections |

## Evaluation

The selected model was evaluated on a validation split and a separate test split. The test split was not used for model selection.

| Split | Images | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Validation | 1,003 | 0.8913 | 0.8090 | 0.87185 | 0.54125 |
| Test | 1,046 | 0.8676 | 0.8268 | 0.86937 | 0.47953 |

These are measurements on this project's dataset and do not guarantee performance on other data distributions. Per-class metrics are available in [`val_best.json`](runs/trackA_ablation/Exp0_Baseline/val_best.json) and [`val_test.json`](runs/trackA_ablation/Exp0_Baseline/val_test.json).

## Deployment

Model files and the complete dataset are not distributed with this repository. Before a production build, provide these two authorized, frozen production ONNX files under `artifacts/edge_v2/`:

- `yolo11n_mask_fp16.onnx` — 5,336,328 bytes, SHA-256 `37299c242cf53a9d466f5737ea0077abb33c66f622342d216b2819af9e0fd5e9`
- `yolo11n_mask_fp32_sim.onnx` — 10,605,649 bytes, SHA-256 `61aa6ac5b76fcde222129cec095087e61f5edea02ad9346563d1887afa16fb73`

The expected byte counts and SHA-256 values are recorded in [`artifacts/golden_v2/expected.json`](artifacts/golden_v2/expected.json). `npm run build:prod` runs `edge-web/scripts/bundle-dist.mjs`, which requires both files; the backend `Dockerfile` bakes only `yolo11n_mask_fp32_sim.onnx` into the runtime image by default. No model download URL is provided; supply files you are authorized to use. Once both files are in place, assemble the static client and start the services:

```powershell
cd edge-web
npm ci
npm run build:prod
cd ..
docker compose up -d --build
```

- Web client: <http://localhost:8080/index.html>
- FastAPI health: <http://localhost:5000/api/health>

Configure the published ports with `HTTP_PORT` and `BACKEND_PORT`. Nginx serves the static client and proxies `/api/` and `/ws` to FastAPI.

## Development

```bash
cd edge-web
npm ci
npm run typecheck
npm test
npx vite build
cd ..
node --test Web/tests/*.test.mjs
```

The CI workflow runs the browser-client typecheck, Vitest tests, and Vite build; the full Mini Program unit test suite; backend pytest; and the `deploy-verify` checks for the hashed production dependency builder stage, Docker Compose config, Nginx HTTP and HTTPS configuration (`nginx -t`), and strict CSP headers.

## Repository layout

```text
edge-web/              Browser client, inference worker, and UI
backend/               FastAPI inference service
Web/                   WeChat Mini Program
artifacts/golden_v2/   Golden inputs and expected detections
deployment/nginx/      Static hosting and API proxy configuration
scripts/               Model and verification utilities
```

## Data and limitations

- Dataset images, trained weights, and ONNX models are not included. Supply model files that you are authorized to use.
- Browser inference speed varies by browser, driver, and device.
- The Mini Program fallback sends image frames to the server configured by the operator.
- This project is intended for engineering demonstration and research; it is not a substitute for professional safety or compliance decisions.

## Contributing

Issues and pull requests are welcome. Before submitting changes, run the relevant checks and do not commit datasets, model weights, user images, local IDE settings, or credentials.
