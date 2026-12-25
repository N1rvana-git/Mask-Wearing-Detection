# Phase 5 - slim inference-only image for the mini-program cloud fallback.
#
# Two stages:
#   builder  installs requirements-inference.lock into /install (no torch,
#            no torchvision, no ultralytics, no onnxslim);
#   runtime  python:3.11.11-slim-bookworm + the runtime shared libraries + app code only.
#
# Build:
#   docker build -t mask-detection-backend:phase5 .
#   docker build --build-arg PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple \
#                -t mask-detection-backend:phase5 .
ARG PYTHON_VERSION=3.11.11

FROM python:${PYTHON_VERSION}-slim-bookworm AS builder

ARG PIP_INDEX_URL=https://pypi.org/simple
ENV PIP_INDEX_URL=${PIP_INDEX_URL} \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build
COPY requirements-inference.lock ./
RUN python -m pip install --prefix=/install --require-hashes --no-deps -r requirements-inference.lock


FROM python:${PYTHON_VERSION}-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app

WORKDIR /app

# Only the shared libraries the inference wheels actually need:
#   libglib2.0-0 -> OpenCV headless, libgomp1 -> onnxruntime OpenMP.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /install /usr/local

# Minimum application surface: only the clean-data v2 fp32_sim ONNX is baked in
# (same relative path as the repository so ModelLoader's default resolves);
# datasets, the other artifacts and all training scripts stay outside the image.
COPY backend ./backend
COPY artifacts/edge_v2/yolo11n_mask_fp32_sim.onnx ./artifacts/edge_v2/yolo11n_mask_fp32_sim.onnx

RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p logs \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD python -c "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:5000/api/health', timeout=4).status == 200 else 1)"

CMD ["uvicorn", "backend.app:app", "--host", "0.0.0.0", "--port", "5000", "--workers", "1", "--ws-max-size", "8388608"]
