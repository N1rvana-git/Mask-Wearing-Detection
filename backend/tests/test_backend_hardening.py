"""Focused, model-free tests for the backend hardening fixes.

Run with::

    .venv\\Scripts\\python.exe -m pytest backend/tests -q

No weights are loaded and no network/server is started: the ONNX branch is
exercised through a fake onnxruntime session and the CORS/WebSocket limits are
tested through the pure helpers exposed by ``backend.app``.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import re
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import pytest
from fastapi import HTTPException, WebSocketDisconnect
from PIL import Image, ImageOps
from starlette.middleware.cors import CORSMiddleware
from starlette.websockets import WebSocketState

import backend.app as app_module
import backend.api.detection as detection_module
import backend.utils.model_loader as model_loader_module
from backend.api.detection import MaskDetectionAPI
from backend.utils.model_loader import (
    DEFAULT_ONNX_MODEL_RELATIVE_PATH,
    MODEL_PATH_ENV,
    ModelLoader,
)
from backend.app import (
    INFERENCE_CONCURRENCY,
    MAX_BATCH_FILES,
    MAX_WS_MESSAGE_BYTES,
    Base64ImagePayload,
    _decode_base64_image,
    _env_int,
    _resolve_cors_settings,
    _run_detection,
    _ws_message_too_large,
    app,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _png_bytes(width: int = 8, height: int = 6) -> bytes:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, :, 1] = 200
    ok, buffer = cv2.imencode(".png", image)
    assert ok
    return buffer.tobytes()


def _png_base64(width: int = 8, height: int = 6) -> str:
    return base64.b64encode(_png_bytes(width, height)).decode("ascii")


def _jpeg_bytes(
    width: int = 31, height: int = 17, *, orientation: int | None = None
) -> bytes:
    pixels = np.zeros((height, width, 3), dtype=np.uint8)
    pixels[:, :, 0] = np.arange(width, dtype=np.uint8)[None, :] * 7
    pixels[:, :, 1] = np.arange(height, dtype=np.uint8)[:, None] * 11
    pixels[:, :, 2] = 128
    save_options: Dict[str, Any] = {"format": "JPEG", "quality": 95}
    if orientation is not None:
        exif = Image.Exif()
        exif[0x0112] = orientation
        save_options["exif"] = exif
    buffer = io.BytesIO()
    Image.fromarray(pixels, mode="RGB").save(buffer, **save_options)
    return buffer.getvalue()


class _FakeOrtInput:
    name = "images"


class _FakeOrtSession:
    """Minimal onnxruntime.InferenceSession stand-in."""

    def __init__(self, output: Any, *, raw_outputs: bool = False) -> None:
        self._outputs = output if raw_outputs else [output]
        self.last_feed: Dict[str, np.ndarray] = {}

    def get_inputs(self) -> List[_FakeOrtInput]:
        return [_FakeOrtInput()]

    def run(self, output_names: Any, feed: Dict[str, np.ndarray]) -> Any:
        self.last_feed = feed
        return self._outputs


class _FakeModelLoader:
    model_type = "onnx"

    def __init__(self, output: Any, *, raw_outputs: bool = False) -> None:
        self.ort_session = _FakeOrtSession(output, raw_outputs=raw_outputs)

    def is_loaded(self) -> bool:
        return True


class _StatsLoader:
    def get_model_info(self) -> Dict[str, Any]:
        return {"model_type": "fake"}

    def get_device_info(self) -> Dict[str, Any]:
        return {"device": "cpu"}


def _onnx_output(
    rows: List[Tuple[float, float, float, float, int, float]],
    num_classes: int = 3,
) -> np.ndarray:
    """Build a YOLO-style output array shaped (1, 4+num_classes, N)."""
    data = np.zeros((len(rows), 4 + num_classes), dtype=np.float32)
    for index, (cx, cy, width, height, class_id, score) in enumerate(rows):
        data[index, 0:4] = (cx, cy, width, height)
        data[index, 4 + class_id] = score
    # (N, 4+nc) -> (1, 4+nc, N)
    return np.transpose(data, (1, 0))[None, :, :]


def _full_onnx_output(
    rows: List[Tuple[float, float, float, float, int, float]],
    num_classes: int = 3,
) -> np.ndarray:
    """Build the production (1, 4+nc, 8400) layout with trailing zero anchors."""
    sparse = _onnx_output(rows, num_classes)
    output = np.zeros((1, 4 + num_classes, 8400), dtype=np.float32)
    output[:, :, : sparse.shape[2]] = sparse
    return output


def _make_onnx_api(
    output: Any,
    *,
    max_detections: int = 300,
    raw_outputs: bool = False,
) -> MaskDetectionAPI:
    """Build a MaskDetectionAPI without loading any weights."""
    api = object.__new__(MaskDetectionAPI)
    api.model_loader = _FakeModelLoader(output, raw_outputs=raw_outputs)
    api.conf_threshold = 0.25
    api.iou_threshold = 0.45
    api.max_detections = max_detections
    api.img_size = 640
    api.class_names = {0: "R_mask", 1: "W_mask", 2: "N_mask"}
    api.colors = {"R_mask": (94, 197, 34), "W_mask": (11, 158, 245), "N_mask": (68, 68, 239)}
    api.detection_stats = {
        "total_detections": 0,
        "total_inference_time": 0.0,
        "average_inference_time": 0.0,
    }
    api._stats_lock = threading.Lock()
    api._inference_lock = threading.Lock()
    return api


def _assert_box_in_bounds(box: List[int], width: int, height: int) -> None:
    x1, y1, x2, y2 = box
    assert all(isinstance(value, int) for value in box), box
    assert 0 <= x1 < x2 <= width, box
    assert 0 <= y1 < y2 <= height, box


# ---------------------------------------------------------------------------
# A/B: base64 decoding helpers
# ---------------------------------------------------------------------------
def test_decode_base64_image_accepts_data_url_and_bare_base64() -> None:
    encoded = _png_base64(width=8, height=6)

    from_data_url = _decode_base64_image(f"data:image/png;base64,{encoded}")
    assert from_data_url.shape == (6, 8, 3)

    bare = _decode_base64_image(encoded)
    assert bare.shape == (6, 8, 3)


@pytest.mark.parametrize(
    "bad_payload",
    [
        "data:image/png;base64,bm90IGFuIGltYWdl",  # valid base64, not an image
        "!!!not-base64!!!",  # no decodable image bytes
        "",  # empty payload
    ],
)
def test_decode_base64_image_rejects_invalid_data(bad_payload: str) -> None:
    with pytest.raises(app_module.ImageDecodeError):
        _decode_base64_image(bad_payload)


@pytest.mark.parametrize(
    "orientation",
    [None, 1, 6],
    ids=["no-exif", "orientation-1", "orientation-6"],
)
def test_multipart_and_base64_decode_share_exif_orientation(
    orientation: int | None,
) -> None:
    jpeg = _jpeg_bytes(width=31, height=17, orientation=orientation)
    with Image.open(io.BytesIO(jpeg)) as source:
        expected_rgb = np.array(
            ImageOps.exif_transpose(source).convert("RGB")
        )
    expected_bgr = cv2.cvtColor(expected_rgb, cv2.COLOR_RGB2BGR)
    expected_shape = (31, 17, 3) if orientation == 6 else (17, 31, 3)
    assert expected_bgr.shape == expected_shape

    from_multipart = app_module._open_image(jpeg)
    assert from_multipart.dtype == np.uint8
    assert from_multipart.shape == expected_shape
    assert np.array_equal(from_multipart, expected_bgr)

    encoded = base64.b64encode(jpeg).decode("ascii")
    for payload in (encoded, f"data:image/jpeg;base64,{encoded}"):
        from_base64 = app_module._decode_base64_image(payload)
        assert from_base64.dtype == np.uint8
        assert from_base64.shape == expected_shape
        assert np.array_equal(from_base64, from_multipart)


# ---------------------------------------------------------------------------
# B: ONNX post-processing (clipping + max_detections)
# ---------------------------------------------------------------------------
def test_onnx_postprocess_clips_boxes_and_applies_max_detections() -> None:
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    # ONNX coordinates live on the 640x640 letterbox canvas: for this 640x480
    # image r=1, left=0, top=80, so original-y = canvas-y - 80.
    rows: List[Tuple[float, float, float, float, int, float]] = [
        # Partially outside: left, top, right, bottom -> must be clipped.
        (10.0, 100.0, 100.0, 80.0, 0, 0.9),
        (200.0, 90.0, 80.0, 80.0, 1, 0.9),
        (630.0, 200.0, 100.0, 60.0, 2, 0.9),
        (400.0, 550.0, 80.0, 100.0, 0, 0.9),
        # Fully outside: must be discarded, never returned.
        (-500.0, 280.0, 100.0, 100.0, 1, 0.9),
        (1000.0, 900.0, 100.0, 100.0, 2, 0.9),
        # Degenerate raw box: must be discarded.
        (300.0, 300.0, 0.0, 0.0, 0, 0.9),
        # Normal in-bounds boxes.
        (500.0, 350.0, 60.0, 60.0, 0, 0.9),
        (250.0, 250.0, 50.0, 50.0, 1, 0.9),
        (100.0, 350.0, 50.0, 50.0, 2, 0.9),
    ]
    output = _onnx_output(rows)

    # return_annotated=False used to raise UnboundLocalError in the ONNX branch.
    api = _make_onnx_api(output, max_detections=300)
    result = api.detect_image(image, return_annotated=False)

    assert result["success"] is True
    assert result["annotated_image"] is None
    assert result["image_shape"] == (480, 640, 3)
    detections = result["detections"]
    assert len(detections) >= 4

    for detection in detections:
        _assert_box_in_bounds(detection["bbox"], 640, 480)
        assert detection["class_name"] in api.class_names.values()
        assert isinstance(detection["confidence"], float)
        assert detection["area"] > 0
        center_x, center_y = detection["center"]
        assert 0 <= center_x <= 640
        assert 0 <= center_y <= 480

    # The four partially-out-of-bounds boxes were clipped to the image edges.
    assert 0 in {detection["bbox"][0] for detection in detections}
    assert 0 in {detection["bbox"][1] for detection in detections}
    assert 640 in {detection["bbox"][2] for detection in detections}
    assert 480 in {detection["bbox"][3] for detection in detections}

    # max_detections is applied after NMS.
    limited = _make_onnx_api(output, max_detections=2).detect_image(
        image, return_annotated=False
    )
    assert len(limited["detections"]) == 2
    for detection in limited["detections"]:
        _assert_box_in_bounds(detection["bbox"], 640, 480)


def test_onnx_full_size_valid_output_preserves_detections_and_limit() -> None:
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    rows: List[Tuple[float, float, float, float, int, float]] = [
        # Partially outside the original image: left and right clipping still apply.
        (10.0, 100.0, 100.0, 80.0, 0, 0.9),
        (200.0, 90.0, 80.0, 80.0, 1, 0.9),
        (630.0, 200.0, 100.0, 60.0, 2, 0.9),
        (500.0, 350.0, 60.0, 60.0, 0, 0.9),
        # Fully outside: still discarded rather than returned.
        (-500.0, 280.0, 100.0, 100.0, 1, 0.9),
    ]
    sparse_output = _onnx_output(rows)
    full_output = _full_onnx_output(rows)
    assert full_output.shape == (1, 7, 8400)

    full_result = _make_onnx_api(full_output).detect_image(
        image, return_annotated=False
    )
    sparse_result = _make_onnx_api(sparse_output).detect_image(
        image, return_annotated=False
    )

    assert full_result["success"] is True
    assert len(full_result["detections"]) == 4
    assert full_result["detections"] == sparse_result["detections"]
    for detection in full_result["detections"]:
        _assert_box_in_bounds(detection["bbox"], 640, 480)

    limited_result = _make_onnx_api(
        full_output, max_detections=2
    ).detect_image(image, return_annotated=False)
    assert limited_result["success"] is True
    assert limited_result["detections"] == full_result["detections"][:2]


@pytest.mark.parametrize(
    ("dtype", "score"),
    [
        pytest.param(np.float16, 0.9, id="float16"),
        pytest.param(np.float32, 0.9, id="float32"),
        pytest.param(np.float64, 0.9, id="float64"),
        pytest.param(np.int32, 1.0, id="int32"),
    ],
)
def test_onnx_output_accepts_real_numeric_dtypes(dtype: Any, score: float) -> None:
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    output = _onnx_output([(320.0, 240.0, 100.0, 80.0, 0, score)]).astype(dtype)

    result = _make_onnx_api(output).detect_image(image, return_annotated=False)

    assert result["success"] is True
    assert len(result["detections"]) == 1
    _assert_box_in_bounds(result["detections"][0]["bbox"], 640, 480)


def _invalid_onnx_output_cases() -> List[Any]:
    base = _full_onnx_output([(320.0, 240.0, 100.0, 80.0, 0, 0.9)])
    nan_score = base.copy()
    nan_score[0, 4, 0] = np.nan
    nan_coordinate = base.copy()
    nan_coordinate[0, 0, 0] = np.nan
    positive_inf = base.copy()
    positive_inf[0, 4, 0] = np.inf
    negative_inf = base.copy()
    negative_inf[0, 4, 0] = -np.inf

    return [
        pytest.param(np.zeros((1, 8400, 7), dtype=np.float32), False, id="transposed-layout"),
        pytest.param(np.zeros((2, 7, 8400), dtype=np.float32), False, id="extra-batch"),
        pytest.param(np.zeros((1, 6, 8400), dtype=np.float32), False, id="wrong-channels"),
        pytest.param(np.zeros((7, 8400), dtype=np.float32), False, id="missing-dimension"),
        pytest.param(np.zeros((1, 7, 0), dtype=np.float32), False, id="zero-anchors"),
        pytest.param([], True, id="empty-outputs"),
        pytest.param(None, True, id="outputs-none"),
        pytest.param(42, True, id="outputs-scalar"),
        pytest.param(base, True, id="outputs-ndarray-instead-of-sequence"),
        pytest.param([None], True, id="output-tensor-not-ndarray"),
        pytest.param([base.tolist()], True, id="output-tensor-nested-list"),
        pytest.param(nan_score, False, id="nan-score"),
        pytest.param(nan_coordinate, False, id="nan-coordinate"),
        pytest.param(positive_inf, False, id="positive-inf"),
        pytest.param(negative_inf, False, id="negative-inf"),
        pytest.param(base.astype(object), False, id="object-dtype"),
        pytest.param(base.astype("<U16"), False, id="string-dtype"),
        pytest.param(base.astype(np.complex64), False, id="complex-dtype"),
        pytest.param(base.astype(bool), False, id="bool-dtype"),
    ]


@pytest.mark.parametrize("outputs,raw_outputs", _invalid_onnx_output_cases())
def test_onnx_invalid_output_returns_structured_failure(
    outputs: Any, raw_outputs: bool
) -> None:
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    api = _make_onnx_api(outputs, raw_outputs=raw_outputs)

    result = api.detect_image(image, return_annotated=False)

    assert result["success"] is False
    assert result["error"]
    assert result["detections"] == []
    assert result["detection_count"] == 0


# ---------------------------------------------------------------------------
# Phase 8: v2 default model + ONNX metadata class names (no fallback)
# ---------------------------------------------------------------------------
def test_model_loader_defaults_to_v2_and_honours_env_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv(MODEL_PATH_ENV, raising=False)
    default_loader = ModelLoader(device="cpu")
    expected_default = (Path(__file__).resolve().parents[2] / DEFAULT_ONNX_MODEL_RELATIVE_PATH).resolve()
    assert Path(default_loader.model_path).resolve() == expected_default
    assert expected_default.name == "yolo11n_mask_fp32_sim.onnx"
    assert expected_default.parent.name == "edge_v2"

    override = tmp_path / "custom_model.onnx"
    override.write_bytes(b"placeholder")
    monkeypatch.setenv(MODEL_PATH_ENV, str(override))
    override_loader = ModelLoader(device="cpu")
    assert Path(override_loader.model_path) == override.resolve()


def test_missing_model_is_explicit_error_without_yolo11n_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    missing = tmp_path / "missing.onnx"
    monkeypatch.setenv(MODEL_PATH_ENV, str(missing))
    loader = ModelLoader(device="cpu")
    with pytest.raises(FileNotFoundError, match="automatic fallback to yolo11n.pt is disabled"):
        loader.load_model()
    assert loader.is_loaded() is False
    assert loader.model_path == str(missing.resolve())


def test_onnx_names_come_from_metadata_and_missing_names_is_an_error() -> None:
    class _MetaSession:
        def __init__(self, metadata: Dict[str, str]) -> None:
            self._metadata = metadata

        def get_modelmeta(self) -> Any:
            return type("Meta", (), {"custom_metadata_map": self._metadata})()

    parsed = ModelLoader._parse_onnx_class_names(
        _MetaSession({"names": "{0: 'R_mask', 1: 'W_mask', 2: 'N_mask'}"})
    )
    assert parsed == {0: "R_mask", 1: "W_mask", 2: "N_mask"}
    with pytest.raises(RuntimeError, match="missing required 'names'"):
        ModelLoader._parse_onnx_class_names(_MetaSession({}))
    with pytest.raises(RuntimeError, match="invalid class indices"):
        ModelLoader._parse_onnx_class_names(_MetaSession({"names": "{0: 'R_mask', 2: 'N_mask'}"}))


# ---------------------------------------------------------------------------
# B: statistics under concurrent inference threads
# ---------------------------------------------------------------------------
def test_update_stats_thread_safe_sums_exactly() -> None:
    api = object.__new__(MaskDetectionAPI)
    api.detection_stats = {
        "total_detections": 0,
        "total_inference_time": 0.0,
        "average_inference_time": 0.0,
    }
    api._stats_lock = threading.Lock()
    api.model_loader = _StatsLoader()
    api.conf_threshold = 0.5
    api.iou_threshold = 0.45
    api.max_detections = 300
    api.img_size = 640

    thread_count = 8
    calls_per_thread = 500
    start = threading.Event()
    errors: List[BaseException] = []

    def worker() -> None:
        start.wait()
        try:
            for _ in range(calls_per_thread):
                api._update_stats(1.0)
        except BaseException as exc:  # noqa: BLE001 - surfaced by the assertion below
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(thread_count)]
    for thread in threads:
        thread.start()
    start.set()
    for thread in threads:
        thread.join(timeout=30)
        assert not thread.is_alive(), "stats worker deadlocked"
    assert errors == []

    stats = api.get_stats()
    expected_total = thread_count * calls_per_thread
    assert stats["total_detections"] == expected_total
    assert stats["total_inference_time"] == float(expected_total)
    assert stats["average_inference_time"] == 1.0
    assert stats["model_info"] == {"model_type": "fake"}
    assert stats["device_info"] == {"device": "cpu"}
    assert stats["detection_params"]["max_detections"] == 300

    # get_stats() must return a copy, never the live dict.
    stats["total_detections"] = -1
    assert api.detection_stats["total_detections"] == expected_total


# ---------------------------------------------------------------------------
# A: CORS / payload limits
# ---------------------------------------------------------------------------
def test_cors_middleware_is_not_wildcard_with_credentials() -> None:
    cors_entries = [entry for entry in app.user_middleware if entry.cls is CORSMiddleware]
    assert cors_entries, "CORSMiddleware must be installed"
    options = cors_entries[0].kwargs
    origins = options["allow_origins"]
    assert origins
    assert not ("*" in origins and options["allow_credentials"]), (
        "wildcard origins must not be combined with allow_credentials=True"
    )
    assert options["allow_methods"] == ["*"]
    assert options["allow_headers"] == ["*"]

    # Explicit origins keep credentials enabled.
    parsed, allow_credentials = _resolve_cors_settings(
        "http://example.com, https://other.example"
    )
    assert parsed == ["http://example.com", "https://other.example"]
    assert allow_credentials is True

    # A configured wildcard disables credentials.
    wildcard, wildcard_credentials = _resolve_cors_settings("*")
    assert wildcard == ["*"]
    assert wildcard_credentials is False

    # Empty/unset configuration falls back to localhost-only origins.
    default_origins, default_credentials = _resolve_cors_settings("")
    assert default_origins
    assert default_credentials is True
    assert all(
        "localhost" in origin or "127.0.0.1" in origin for origin in default_origins
    )
    # Vite dev (5273) and preview (4273) must be allowed by the defaults,
    # while existing local development origins stay available.
    assert {
        "http://localhost:5273",
        "http://127.0.0.1:5273",
        "http://localhost:4273",
        "http://127.0.0.1:4273",
    } <= set(default_origins)
    assert {
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5000",
        "http://127.0.0.1:5000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "http://localhost:8080",
        "http://127.0.0.1:8080",
    } <= set(default_origins)
    assert "*" not in default_origins


def test_ws_message_size_helper_enforces_limit() -> None:
    assert MAX_WS_MESSAGE_BYTES >= 1
    at_limit = "a" * MAX_WS_MESSAGE_BYTES
    assert _ws_message_too_large(at_limit) is False
    assert _ws_message_too_large(at_limit + "a") is True

    if MAX_WS_MESSAGE_BYTES >= 2:
        # The cap counts UTF-8 bytes, not characters.
        multibyte = "é" * (MAX_WS_MESSAGE_BYTES // 2 + 1)
        assert _ws_message_too_large(multibyte) is True


def test_env_int_clamps_and_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MASK_TEST_INT", "99")
    assert _env_int("MASK_TEST_INT", 3, 1, 8) == 8

    monkeypatch.setenv("MASK_TEST_INT", "0")
    assert _env_int("MASK_TEST_INT", 3, 1, 8) == 1

    monkeypatch.setenv("MASK_TEST_INT", "not-a-number")
    assert _env_int("MASK_TEST_INT", 3, 1, 8) == 3

    monkeypatch.delenv("MASK_TEST_INT")
    assert _env_int("MASK_TEST_INT", 3, 1, 8) == 3


# ---------------------------------------------------------------------------
# A: initialisation lock + inference semaphore
# ---------------------------------------------------------------------------
def test_ensure_detection_api_initializes_once_under_concurrency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sentinel = object()
    initialized = threading.Event()
    init_calls: List[int] = []
    init_lock = threading.Lock()

    def fake_get_detection_api() -> Any:
        return sentinel if initialized.is_set() else None

    def fake_initialize_detection_api() -> bool:
        with init_lock:
            init_calls.append(1)
        time.sleep(0.05)  # widen the race window
        initialized.set()
        return True

    monkeypatch.setattr(app_module, "detection_api", None)
    monkeypatch.setattr(app_module, "get_detection_api", fake_get_detection_api)
    monkeypatch.setattr(app_module, "initialize_detection_api", fake_initialize_detection_api)

    results: List[Any] = []
    start = threading.Event()

    def worker() -> None:
        start.wait()
        results.append(app_module._ensure_detection_api())

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    start.set()
    for thread in threads:
        thread.join(timeout=30)
        assert not thread.is_alive()

    assert len(init_calls) == 1, "detection API was initialised more than once"
    assert len(results) == 8
    assert all(result is sentinel for result in results)


def test_inference_semaphore_limits_concurrency() -> None:
    class _SlowAPI:
        def __init__(self) -> None:
            self.active = 0
            self.max_active = 0
            self.finished = 0
            self.lock = threading.Lock()

        def detect_image(self, frame: np.ndarray, return_annotated: bool = False) -> Dict[str, Any]:
            with self.lock:
                self.active += 1
                self.max_active = max(self.max_active, self.active)
            time.sleep(0.03)
            with self.lock:
                self.active -= 1
                self.finished += 1
            return {
                "success": True,
                "detections": [],
                "image_shape": frame.shape,
                "detection_count": 0,
            }

    api = _SlowAPI()
    task_count = INFERENCE_CONCURRENCY * 3

    async def run_all() -> List[Dict[str, Any]]:
        frame = np.zeros((4, 4, 3), dtype=np.uint8)
        return await asyncio.gather(
            *[_run_detection(api, frame) for _ in range(task_count)]
        )

    results = asyncio.run(run_all())
    assert len(results) == task_count
    assert api.finished == task_count
    assert api.max_active <= INFERENCE_CONCURRENCY
    assert api.max_active >= min(2, INFERENCE_CONCURRENCY)


# ---------------------------------------------------------------------------
# A: endpoint request limits (called directly, no HTTP server needed)
# ---------------------------------------------------------------------------
class _FakeUploadFile:
    def __init__(self, filename: str, data: bytes) -> None:
        self.filename = filename
        self._data = data
        self.size = len(data)
        self._pos = 0

    async def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            chunk = self._data[self._pos :]
            self._pos = len(self._data)
            return chunk
        chunk = self._data[self._pos : self._pos + size]
        self._pos += len(chunk)
        return chunk


class _EndpointAPI:
    def detect_image(self, frame: np.ndarray, return_annotated: bool = False) -> Dict[str, Any]:
        return {
            "success": True,
            "detections": [],
            "image_shape": frame.shape,
            "detection_count": 0,
            "inference_time": 0.001,
        }


def test_batch_detect_rejects_too_many_files() -> None:
    files = [
        _FakeUploadFile(f"frame_{index}.png", _png_bytes())
        for index in range(MAX_BATCH_FILES + 1)
    ]
    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(app_module.batch_detect(files))
    assert exc_info.value.status_code == 413


def test_upload_size_limit_applies_to_detect_and_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(app_module, "MAX_UPLOAD_BYTES", 1024)
    oversized = _FakeUploadFile("oversized.png", b"x" * 1025)

    with pytest.raises(HTTPException) as detect_exc:
        asyncio.run(app_module.detect_mask(oversized))
    assert detect_exc.value.status_code == 413

    # A partially processed batch must still fail the request, not downgrade
    # the oversized file to a per-file error entry.
    monkeypatch.setattr(app_module, "detection_api", _EndpointAPI())
    with pytest.raises(HTTPException) as batch_exc:
        asyncio.run(
            app_module.batch_detect([_FakeUploadFile("ok.png", _png_bytes()), oversized])
        )
    assert batch_exc.value.status_code == 413


def test_detect_endpoints_decode_and_attach_processing_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(app_module, "detection_api", _EndpointAPI())

    uploaded = asyncio.run(
        app_module.detect_mask(_FakeUploadFile("frame.png", _png_bytes(width=8, height=6)))
    )
    assert uploaded["success"] is True
    assert uploaded["image_shape"] == (6, 8, 3)
    assert uploaded["processing_time"] == uploaded["inference_time"]

    from_base64 = asyncio.run(
        app_module.detect_mask_base64(
            Base64ImagePayload(image=f"data:image/png;base64,{_png_base64()}")
        )
    )
    assert from_base64["success"] is True
    assert from_base64["processing_time"] == from_base64["inference_time"]

    with pytest.raises(HTTPException) as invalid_exc:
        asyncio.run(app_module.detect_mask(_FakeUploadFile("bad.png", b"not-an-image")))
    assert invalid_exc.value.status_code == 400

    with pytest.raises(HTTPException) as empty_exc:
        asyncio.run(app_module.detect_mask(_FakeUploadFile("empty.png", b"")))
    assert empty_exc.value.status_code == 400


# ---------------------------------------------------------------------------
# A: WebSocket contract (fake WebSocket, no real server/model)
# ---------------------------------------------------------------------------
class _FakeWebSocket:
    def __init__(self, messages: List[str]) -> None:
        self._messages = list(messages)
        self.client_state = WebSocketState.CONNECTED
        self.accepted = False
        self.sent: List[Dict[str, Any]] = []
        self.closed: List[int] = []

    async def accept(self) -> None:
        self.accepted = True

    async def receive_text(self) -> str:
        if self._messages:
            return self._messages.pop(0)
        self.client_state = WebSocketState.DISCONNECTED
        raise WebSocketDisconnect()

    async def send_text(self, text: str) -> None:
        self.sent.append(json.loads(text))

    async def close(self, code: int = 1000) -> None:
        self.closed.append(code)
        self.client_state = WebSocketState.DISCONNECTED


def test_websocket_result_includes_image_shape_and_disconnect_is_clean(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeAPI:
        def detect_image(self, frame: np.ndarray, return_annotated: bool = False) -> Dict[str, Any]:
            return {
                "success": True,
                "detections": [
                    {
                        "bbox": [0, 0, 2, 2],
                        "confidence": 0.9,
                        "class_id": 0,
                        "class_name": "R_mask",
                        "center": [1, 1],
                        "area": 4,
                    }
                ],
                "image_shape": frame.shape,
                "detection_count": 1,
                "inference_time": 0.125,
            }

    monkeypatch.setattr(app_module, "detection_api", _FakeAPI())
    websocket = _FakeWebSocket(
        [json.dumps({"type": "frame", "payload": _png_base64(width=8, height=6)})]
    )

    asyncio.run(app_module.websocket_inference(websocket))

    assert websocket.accepted is True
    assert websocket.sent, "no response was sent"
    result = websocket.sent[-1]
    assert result["type"] == "result"
    assert result["image_shape"] == [6, 8, 3]
    assert isinstance(result["image_shape"], list)
    assert result["inference_time"] == 0.125
    assert "fps" not in result
    assert set(result) == {
        "type",
        "success",
        "timestamp",
        "detections",
        "detection_count",
        "inference_time",
        "image_shape",
    }
    # Client disconnected: the handler must not try to close it again.
    assert websocket.closed == []


def test_websocket_rejects_oversized_text(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app_module, "MAX_WS_MESSAGE_BYTES", 16)
    monkeypatch.setattr(app_module, "detection_api", object())

    websocket = _FakeWebSocket(["x" * 17])
    asyncio.run(app_module.websocket_inference(websocket))

    assert websocket.sent == [{"type": "error", "error": "PAYLOAD_TOO_LARGE"}]
    assert websocket.closed == [1009]


# ---------------------------------------------------------------------------
# F-02: real ASGI HTTP + bounded upload + max pixel + error sanitization tests
# ---------------------------------------------------------------------------
def _asgi_request(
    method: str,
    path: str,
    *,
    body: bytes = b"",
    headers: List[Tuple[bytes, bytes]] | None = None,
    chunk_size: int = 16 * 1024,
) -> Tuple[int, Dict[str, str], bytes, int]:
    """Execute a real HTTP request through FastAPI's ASGI stack (no httpx needed)."""

    async def _run() -> Tuple[int, Dict[str, str], bytes, int]:
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": method,
            "scheme": "http",
            "path": path,
            "raw_path": path.encode("ascii"),
            "query_string": b"",
            "headers": list(headers or []),
            "client": ("127.0.0.1", 12345),
            "server": ("127.0.0.1", 5000),
        }
        offset = 0
        bytes_pulled = 0
        done = False

        async def receive() -> Dict[str, Any]:
            nonlocal offset, bytes_pulled, done
            if done:
                return {"type": "http.request", "body": b"", "more_body": False}
            end = min(offset + chunk_size, len(body))
            chunk = body[offset:end]
            offset = end
            bytes_pulled += len(chunk)
            more_body = offset < len(body)
            if not more_body:
                done = True
            return {"type": "http.request", "body": chunk, "more_body": more_body}

        status_code = 0
        resp_headers: Dict[str, str] = {}
        resp_body = bytearray()

        async def send(message: Dict[str, Any]) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
                for key, value in message.get("headers", ()):
                    resp_headers[key.decode("latin-1").lower()] = value.decode("latin-1")
            elif message["type"] == "http.response.body":
                resp_body.extend(message.get("body", b""))

        await app(scope, receive, send)
        return status_code, resp_headers, bytes(resp_body), bytes_pulled

    return asyncio.run(_run())


def _build_multipart_body(
    field_name: str,
    filename: str,
    data: bytes,
    boundary: str = "----MaskHardeningBoundary",
) -> Tuple[bytes, bytes]:
    return _build_multipart_files_body(field_name, [(filename, data)], boundary=boundary)


def _build_multipart_files_body(
    field_name: str,
    files: List[Tuple[str, bytes]],
    boundary: str = "----MaskHardeningBoundary",
) -> Tuple[bytes, bytes]:
    parts = bytearray()
    for filename, data in files:
        parts.extend(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'
                f"Content-Type: image/png\r\n\r\n"
            ).encode("utf-8")
        )
        parts.extend(data)
        parts.extend(b"\r\n")
    parts.extend(f"--{boundary}--\r\n".encode("utf-8"))
    content_type = f"multipart/form-data; boundary={boundary}".encode("ascii")
    return bytes(parts), content_type


class _StreamingUploadFile:
    """Unknown-size upload stream that tracks exact bytes read."""

    def __init__(self, filename: str, data: bytes) -> None:
        self.filename = filename
        self.size = None
        self._data = data
        self._pos = 0
        self.bytes_read = 0
        self.read_calls = 0

    async def read(self, size: int = -1) -> bytes:
        self.read_calls += 1
        if size is None or size < 0:
            chunk = self._data[self._pos :]
        else:
            chunk = self._data[self._pos : self._pos + size]
        self._pos += len(chunk)
        self.bytes_read += len(chunk)
        return chunk


def test_detect_base64_rejects_oversized_payload_via_asgi(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(app_module, "detection_api", _EndpointAPI())
    monkeypatch.setattr(app_module, "MAX_BASE64_PAYLOAD_BYTES", 512)
    monkeypatch.setattr(app_module, "BASE64_JSON_OVERHEAD_BYTES", 256)

    # 1) Valid small base64 payload succeeds through the real ASGI stack.
    valid_body = json.dumps({"image": _png_base64(width=8, height=6)}).encode("utf-8")
    status, _headers, resp_body, _pulled = _asgi_request(
        "POST",
        "/api/detect_base64",
        body=valid_body,
        headers=[
            (b"content-type", b"application/json"),
            (b"content-length", str(len(valid_body)).encode("ascii")),
        ],
    )
    assert status == 200
    assert json.loads(resp_body)["success"] is True

    # 2) Payload exceeding MAX_BASE64_PAYLOAD_BYTES by 1 byte returns 413.
    just_over = json.dumps({"image": "A" * 513}).encode("utf-8")
    status, _headers, _resp_body, _pulled = _asgi_request(
        "POST",
        "/api/detect_base64",
        body=just_over,
        headers=[
            (b"content-type", b"application/json"),
            (b"content-length", str(len(just_over)).encode("ascii")),
        ],
    )
    assert status == 413

    # 3) Huge streamed JSON body without Content-Length aborts early with 413.
    huge_body = json.dumps({"image": "A" * (128 * 1024)}).encode("utf-8")
    status, _headers, _resp_body, pulled = _asgi_request(
        "POST",
        "/api/detect_base64",
        body=huge_body,
        headers=[(b"content-type", b"application/json")],
        chunk_size=512,
    )
    assert status == 413
    assert pulled < len(huge_body), "ASGI middleware must abort oversized stream early"
    assert pulled <= 512 + 256 + 512


def test_bounded_upload_reader_truncates_immediately_at_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(app_module, "MAX_UPLOAD_BYTES", 1024)
    monkeypatch.setattr(app_module, "UPLOAD_READ_CHUNK_BYTES", 256)
    monkeypatch.setattr(app_module, "detection_api", _EndpointAPI())

    # Exact limit succeeds.
    exact_stream = _StreamingUploadFile("exact.bin", b"x" * 1024)
    data = asyncio.run(app_module._read_upload_bounded(exact_stream, 1024))
    assert len(data) == 1024
    assert exact_stream.bytes_read == 1024

    # 1 MiB stream stops at MAX_UPLOAD_BYTES + 1 on /api/detect.
    detect_stream = _StreamingUploadFile("huge.png", b"x" * (1024 * 1024))
    with pytest.raises(HTTPException) as detect_exc:
        asyncio.run(app_module.detect_mask(detect_stream))
    assert detect_exc.value.status_code == 413
    assert detect_stream.bytes_read == 1025

    # 1 MiB stream stops at MAX_UPLOAD_BYTES + 1 on /api/batch_detect.
    batch_stream = _StreamingUploadFile("huge_batch.png", b"x" * (1024 * 1024))
    with pytest.raises(HTTPException) as batch_exc:
        asyncio.run(app_module.batch_detect([batch_stream]))
    assert batch_exc.value.status_code == 413
    assert batch_stream.bytes_read == 1025

    # Real ASGI multipart POST /api/detect enforces 413 on oversized upload.
    mp_body, mp_ct = _build_multipart_body("image", "oversized.png", b"x" * (256 * 1024))
    status, _headers, _resp_body, pulled = _asgi_request(
        "POST",
        "/api/detect",
        body=mp_body,
        headers=[(b"content-type", mp_ct)],
        chunk_size=1024,
    )
    assert status == 413
    assert pulled < len(mp_body), "ASGI middleware must abort oversized /api/detect stream early"
    assert pulled <= 1024 + app_module.MULTIPART_PART_OVERHEAD_BYTES + 2048

    # With Content-Length exceeding the cap, 413 is returned without pulling any body.
    status, _headers, _resp_body, pulled_cl = _asgi_request(
        "POST",
        "/api/detect",
        body=mp_body,
        headers=[
            (b"content-type", mp_ct),
            (b"content-length", str(len(mp_body)).encode("ascii")),
        ],
        chunk_size=1024,
    )
    assert status == 413
    assert pulled_cl == 0


def test_batch_detect_asgi_aborts_oversized_and_too_many_parts_early(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(app_module, "detection_api", _EndpointAPI())

    # 1) Valid multi-file batch succeeds through the real ASGI stack.
    ok_png = _png_bytes(width=8, height=6)
    valid_body, valid_ct = _build_multipart_files_body(
        "images", [("a.png", ok_png), ("b.png", ok_png)]
    )
    status, _headers, resp_body, _pulled = _asgi_request(
        "POST",
        "/api/batch_detect",
        body=valid_body,
        headers=[
            (b"content-type", valid_ct),
            (b"content-length", str(len(valid_body)).encode("ascii")),
        ],
    )
    assert status == 200
    parsed = json.loads(resp_body)
    assert parsed["total_images"] == 2
    assert parsed["processed_images"] == 2

    # 2) Too many parts (40 files x 32 KiB = 1.28 MiB, far below default 16*12MiB byte cap)
    #    must be cut off right after MAX_BATCH_FILES + 1 without pulling the full stream.
    many_files = [(f"f_{i}.png", b"x" * (32 * 1024)) for i in range(40)]
    many_body, many_ct = _build_multipart_files_body("images", many_files)
    status, _headers, _resp_body, pulled_many = _asgi_request(
        "POST",
        "/api/batch_detect",
        body=many_body,
        headers=[(b"content-type", many_ct)],
        chunk_size=8 * 1024,
    )
    assert status == 413
    assert pulled_many < len(many_body)
    # Stopped around the 17th part (~17/40 of stream), never reading all 40 parts.
    assert pulled_many < len(many_body) * 0.6

    # 3) Boundary split across tiny chunks (7 bytes) still cuts off early on too many parts.
    monkeypatch.setattr(app_module, "MAX_BATCH_FILES", 3)
    split_files = [(f"s_{i}.png", b"y" * 256) for i in range(10)]
    split_body, split_ct = _build_multipart_files_body("images", split_files)
    status, _headers, _resp_body, pulled_split = _asgi_request(
        "POST",
        "/api/batch_detect",
        body=split_body,
        headers=[(b"content-type", split_ct)],
        chunk_size=7,
    )
    assert status == 413
    assert pulled_split < len(split_body) * 0.6

    # 4) Single oversized part in /api/batch_detect aborts early before pulling full file.
    monkeypatch.setattr(app_module, "MAX_UPLOAD_BYTES", 1024)
    oversized_body, oversized_ct = _build_multipart_files_body(
        "images", [("big.png", b"z" * (256 * 1024))]
    )
    status, _headers, _resp_body, pulled_big = _asgi_request(
        "POST",
        "/api/batch_detect",
        body=oversized_body,
        headers=[(b"content-type", oversized_ct)],
        chunk_size=1024,
    )
    assert status == 413
    assert pulled_big < len(oversized_body)
    assert pulled_big <= 1024 + app_module.MULTIPART_PART_OVERHEAD_BYTES + 2048


def test_multipart_middleware_blocks_parser_differential_and_non_multipart_bypasses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(app_module, "detection_api", _EndpointAPI())

    # (a) Quoted boundary containing a semicolon (`boundary="abc;def"`) must be
    #     parsed identically to Starlette and cut off both >MAX_BATCH_FILES and
    #     oversized single-part uploads early with 413.
    semicolon_boundary = "abc;def"
    quoted_ct = f'multipart/form-data; boundary="{semicolon_boundary}"'.encode("ascii")
    many_files = [(f"q_{i}.png", b"x" * (16 * 1024)) for i in range(30)]
    many_body, _ = _build_multipart_files_body(
        "images", many_files, boundary=semicolon_boundary
    )
    status, _headers, _resp, pulled = _asgi_request(
        "POST",
        "/api/batch_detect",
        body=many_body,
        headers=[(b"content-type", quoted_ct)],
        chunk_size=4096,
    )
    assert status == 413
    assert pulled < len(many_body) * 0.7

    monkeypatch.setattr(app_module, "MAX_UPLOAD_BYTES", 1024)
    big_quoted_body, _ = _build_multipart_files_body(
        "images", [("big.png", b"x" * (64 * 1024))], boundary=semicolon_boundary
    )
    status, _headers, _resp, pulled = _asgi_request(
        "POST",
        "/api/batch_detect",
        body=big_quoted_body,
        headers=[(b"content-type", quoted_ct)],
        chunk_size=1024,
    )
    assert status == 413
    assert pulled < len(big_quoted_body)
    assert pulled <= 1024 + app_module.MULTIPART_PART_OVERHEAD_BYTES + 2048

    # (b) Embedded bare-LF fake closing boundary (`x\n--BOUND--\n`) inside part 1
    #     must NOT disable tracking: oversized single part and >MAX_BATCH_FILES
    #     parts after the fake marker must still abort early with 413.
    boundary = "----FakeCloseBoundary"
    fake_close = f"x\n--{boundary}--\n".encode("ascii")

    spoof_big_body, spoof_ct = _build_multipart_files_body(
        "images", [("spoof.png", fake_close + b"A" * (64 * 1024))], boundary=boundary
    )
    status, _headers, _resp, pulled = _asgi_request(
        "POST",
        "/api/batch_detect",
        body=spoof_big_body,
        headers=[(b"content-type", spoof_ct)],
        chunk_size=1024,
    )
    assert status == 413
    assert pulled < len(spoof_big_body)
    assert pulled <= 1024 + app_module.MULTIPART_PART_OVERHEAD_BYTES + 2048

    monkeypatch.setattr(app_module, "MAX_UPLOAD_BYTES", 12 * 1024 * 1024)
    monkeypatch.setattr(app_module, "MAX_BATCH_FILES", 4)
    spoof_many_files = [("p0.png", fake_close + b"B" * 4096)] + [
        (f"p{i}.png", b"C" * 4096) for i in range(1, 20)
    ]
    spoof_many_body, spoof_many_ct = _build_multipart_files_body(
        "images", spoof_many_files, boundary=boundary
    )
    status, _headers, _resp, pulled = _asgi_request(
        "POST",
        "/api/batch_detect",
        body=spoof_many_body,
        headers=[(b"content-type", spoof_many_ct)],
        chunk_size=2048,
    )
    assert status == 413
    assert pulled < len(spoof_many_body) * 0.5

    # (c) Non-multipart Content-Type (application/x-www-form-urlencoded) sent to
    #     /api/batch_detect and /api/detect must be rejected immediately with 415
    #     without pulling any request body bytes.
    form_body = b"images=" + (b"a" * (128 * 1024))
    for path in ("/api/batch_detect", "/api/detect"):
        status, _headers, _resp, pulled = _asgi_request(
            "POST",
            path,
            body=form_body,
            headers=[(b"content-type", b"application/x-www-form-urlencoded")],
            chunk_size=4096,
        )
        assert status == 415
        assert pulled == 0

        status_cl, _headers, _resp, pulled_cl = _asgi_request(
            "POST",
            path,
            body=form_body,
            headers=[
                (b"content-type", b"application/x-www-form-urlencoded"),
                (b"content-length", str(len(form_body)).encode("ascii")),
            ],
            chunk_size=4096,
        )
        assert status_cl == 415
        assert pulled_cl == 0


def test_multipart_decode_runs_inside_inference_semaphore(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    orig_open_image = app_module._open_image
    lock = threading.Lock()
    state = {"active": 0, "max_active": 0, "decode_calls": 0}

    def tracked_open_image(contents: bytes) -> np.ndarray:
        with lock:
            state["active"] += 1
            state["decode_calls"] += 1
            state["max_active"] = max(state["max_active"], state["active"])
        try:
            time.sleep(0.03)
            return orig_open_image(contents)
        finally:
            with lock:
                state["active"] -= 1

    class _TrackedAPI:
        def detect_image(self, frame: np.ndarray, return_annotated: bool = False) -> Dict[str, Any]:
            with lock:
                state["active"] += 1
                state["max_active"] = max(state["max_active"], state["active"])
            try:
                time.sleep(0.02)
                return {
                    "success": True,
                    "detections": [],
                    "image_shape": frame.shape,
                    "detection_count": 0,
                    "inference_time": 0.02,
                }
            finally:
                with lock:
                    state["active"] -= 1

    monkeypatch.setattr(app_module, "_open_image", tracked_open_image)
    monkeypatch.setattr(app_module, "detection_api", _TrackedAPI())

    png = _png_bytes(width=8, height=6)
    task_count = INFERENCE_CONCURRENCY * 3

    async def run_concurrent_uploads() -> None:
        detect_tasks = [
            app_module.detect_mask(_FakeUploadFile(f"d_{i}.png", png))
            for i in range(task_count)
        ]
        batch_tasks = [
            app_module.batch_detect([_FakeUploadFile(f"b_{i}.png", png)])
            for i in range(task_count)
        ]
        await asyncio.gather(*detect_tasks, *batch_tasks)

    asyncio.run(run_concurrent_uploads())
    assert state["decode_calls"] == task_count * 2
    assert state["max_active"] <= INFERENCE_CONCURRENCY
    assert state["max_active"] >= min(2, INFERENCE_CONCURRENCY)


def test_over_pixel_image_rejected_before_full_decode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(app_module, "detection_api", _EndpointAPI())
    monkeypatch.setattr(app_module, "MAX_IMAGE_PIXELS", 100)

    # 10x10 == 100 pixels: allowed.
    ok_png = _png_bytes(width=10, height=10)
    assert app_module._open_image(ok_png).shape == (10, 10, 3)
    assert app_module._decode_base64_image(base64.b64encode(ok_png).decode("ascii")).shape == (
        10,
        10,
        3,
    )

    # 12x10 == 120 pixels > 100: rejected across /api/detect, /api/detect_base64, and /ws.
    bomb_png = _png_bytes(width=12, height=10)
    bomb_b64 = base64.b64encode(bomb_png).decode("ascii")

    # Neither decoder may fully load pixels or apply EXIF orientation when the
    # header dimensions already exceed the limit.
    full_decode_calls = 0
    exif_transpose_calls = 0
    pil_to_bgr_calls = 0
    orig_load = Image.Image.load
    orig_exif_transpose = app_module.ImageOps.exif_transpose
    orig_pil_to_bgr = app_module._pil_to_bgr

    def spy_load(image_self: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal full_decode_calls
        full_decode_calls += 1
        return orig_load(image_self, *args, **kwargs)

    def spy_exif_transpose(*args: Any, **kwargs: Any) -> Any:
        nonlocal exif_transpose_calls
        exif_transpose_calls += 1
        return orig_exif_transpose(*args, **kwargs)

    def spy_pil_to_bgr(*args: Any, **kwargs: Any) -> Any:
        nonlocal pil_to_bgr_calls
        pil_to_bgr_calls += 1
        return orig_pil_to_bgr(*args, **kwargs)

    monkeypatch.setattr(Image.Image, "load", spy_load)
    monkeypatch.setattr(app_module.ImageOps, "exif_transpose", spy_exif_transpose)
    monkeypatch.setattr(app_module, "_pil_to_bgr", spy_pil_to_bgr)
    with pytest.raises(app_module.ImageDecodeError):
        app_module._open_image(bomb_png)
    with pytest.raises(app_module.ImageDecodeError):
        app_module._decode_base64_image(bomb_b64)
    assert full_decode_calls == 0
    assert exif_transpose_calls == 0
    assert pil_to_bgr_calls == 0

    # /api/detect via ASGI returns 400.
    mp_body, mp_ct = _build_multipart_body("image", "bomb.png", bomb_png)
    status, _headers, _resp_body, _pulled = _asgi_request(
        "POST",
        "/api/detect",
        body=mp_body,
        headers=[
            (b"content-type", mp_ct),
            (b"content-length", str(len(mp_body)).encode("ascii")),
        ],
    )
    assert status == 400

    # /api/detect_base64 via ASGI returns 400.
    b64_body = json.dumps({"image": bomb_b64}).encode("utf-8")
    status, _headers, _resp_body, _pulled = _asgi_request(
        "POST",
        "/api/detect_base64",
        body=b64_body,
        headers=[
            (b"content-type", b"application/json"),
            (b"content-length", str(len(b64_body)).encode("ascii")),
        ],
    )
    assert status == 400

    # /ws rejects over-pixel frame with INVALID_IMAGE without exposing internals.
    websocket = _FakeWebSocket([json.dumps({"type": "frame", "payload": bomb_b64})])
    asyncio.run(app_module.websocket_inference(websocket))
    assert websocket.sent == [{"type": "error", "error": "INVALID_IMAGE"}]
    assert full_decode_calls == 0
    assert exif_transpose_calls == 0
    assert pil_to_bgr_calls == 0


def test_error_responses_do_not_expose_internal_exception_details(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_marker = "/internal/secret/model_weights.onnx"

    class _ExplodingAPI:
        def detect_image(self, frame: np.ndarray, return_annotated: bool = False) -> Dict[str, Any]:
            raise RuntimeError(f"boom at {secret_marker}")

    monkeypatch.setattr(app_module, "detection_api", _ExplodingAPI())

    # /api/batch_detect per-file error must not leak internal exception text.
    batch_resp = asyncio.run(
        app_module.batch_detect([_FakeUploadFile("ok.png", _png_bytes(width=8, height=6))])
    )
    assert len(batch_resp["results"]) == 1
    assert secret_marker not in batch_resp["results"][0]["error"]
    assert "boom" not in batch_resp["results"][0]["error"]

    # /ws error must not leak internal exception text.
    websocket = _FakeWebSocket(
        [json.dumps({"type": "frame", "payload": _png_base64(width=8, height=6)})]
    )
    asyncio.run(app_module.websocket_inference(websocket))
    assert websocket.sent == [{"type": "error", "error": "DETECTION_FAILED"}]
    assert secret_marker not in json.dumps(websocket.sent)

    # Decode errors on /api/detect_base64 must not echo raw binascii / PIL exception strings.
    b64_bad = json.dumps({"image": "!!!not-base64!!!"}).encode("utf-8")
    status, _headers, resp_body, _pulled = _asgi_request(
        "POST",
        "/api/detect_base64",
        body=b64_bad,
        headers=[
            (b"content-type", b"application/json"),
            (b"content-length", str(len(b64_bad)).encode("ascii")),
        ],
    )
    assert status == 400
    detail = json.loads(resp_body)["detail"]
    assert "Non-base64" not in detail
    assert "Incorrect padding" not in detail


# ---------------------------------------------------------------------------
# F-03: truthful /api/health, single-attempt off-loop init, lifespan, non-200 errors
# ---------------------------------------------------------------------------
def test_health_check_returns_503_when_model_missing_or_unloaded_and_200_when_ready(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class _LoadedStateLoader:
        def __init__(self, loaded: bool) -> None:
            self._loaded = loaded

        def is_loaded(self) -> bool:
            return self._loaded

    class _HealthAPI:
        def __init__(self, loaded: bool) -> None:
            self.model_loader = _LoadedStateLoader(loaded)

    # 1) Missing model file -> HTTP 503 + unhealthy + model_loaded=False.
    monkeypatch.setenv(MODEL_PATH_ENV, str(tmp_path / "missing_model.onnx"))
    monkeypatch.setattr(app_module, "detection_api", None)
    monkeypatch.setattr(detection_module, "_detection_api", None)
    status, _headers, resp_body, _pulled = _asgi_request("GET", "/api/health")
    payload = json.loads(resp_body)
    assert status == 503
    assert payload["status"] == "unhealthy"
    assert payload["model_loaded"] is False
    assert "timestamp" in payload

    # 2) API object exists but model_loader reports unloaded -> HTTP 503.
    monkeypatch.setattr(app_module, "detection_api", _HealthAPI(loaded=False))
    status, _headers, resp_body, _pulled = _asgi_request("GET", "/api/health")
    payload = json.loads(resp_body)
    assert status == 503
    assert payload["status"] == "unhealthy"
    assert payload["model_loaded"] is False

    # 3) Model loaded -> HTTP 200 + healthy + model_loaded=True.
    monkeypatch.setattr(app_module, "detection_api", _HealthAPI(loaded=True))
    status, _headers, resp_body, _pulled = _asgi_request("GET", "/api/health")
    payload = json.loads(resp_body)
    assert status == 200
    assert payload["status"] == "healthy"
    assert payload["model_loaded"] is True


def test_failed_init_attempts_only_once_per_request_no_double_init(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(MODEL_PATH_ENV, str(tmp_path / "missing_model.onnx"))
    monkeypatch.setattr(app_module, "detection_api", None)
    monkeypatch.setattr(detection_module, "_detection_api", None)

    init_calls = 0
    orig_initialize = MaskDetectionAPI.initialize

    def spy_initialize(self: MaskDetectionAPI) -> bool:
        nonlocal init_calls
        init_calls += 1
        return orig_initialize(self)

    monkeypatch.setattr(MaskDetectionAPI, "initialize", spy_initialize)

    # Direct helper call attempts model initialisation once, never twice.
    assert app_module._ensure_detection_api() is None
    assert init_calls == 1

    # GET /api/health attempts initialisation once on failure and returns 503.
    init_calls = 0
    status, _headers, _resp_body, _pulled = _asgi_request("GET", "/api/health")
    assert status == 503
    assert init_calls == 1

    # POST /api/detect_base64 attempts initialisation once on failure and returns 503.
    init_calls = 0
    valid_body = json.dumps({"image": _png_base64(width=8, height=6)}).encode("utf-8")
    status, _headers, _resp_body, _pulled = _asgi_request(
        "POST",
        "/api/detect_base64",
        body=valid_body,
        headers=[
            (b"content-type", b"application/json"),
            (b"content-length", str(len(valid_body)).encode("ascii")),
        ],
    )
    assert status == 503
    assert init_calls == 1


def test_routes_and_lifespan_initialize_off_event_loop_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded_threads: List[int] = []
    cleaned_up: List[bool] = []

    class _LifecycleAPI:
        def cleanup(self) -> None:
            cleaned_up.append(True)

    def fake_ensure_none() -> Any:
        recorded_threads.append(threading.get_ident())
        return None

    monkeypatch.setattr(app_module, "_ensure_detection_api", fake_ensure_none)

    async def exercise_routes() -> int:
        loop_thread = threading.get_ident()
        png = _png_bytes(width=8, height=6)
        b64 = _png_base64(width=8, height=6)

        # /api/health
        app_module.detection_api = None
        resp = await app_module.health_check()
        assert resp.status_code == 503

        # /api/detect
        app_module.detection_api = None
        with pytest.raises(HTTPException) as exc:
            await app_module.detect_mask(_FakeUploadFile("a.png", png))
        assert exc.value.status_code == 503

        # /api/detect_base64
        app_module.detection_api = None
        with pytest.raises(HTTPException) as exc:
            await app_module.detect_mask_base64(Base64ImagePayload(image=b64))
        assert exc.value.status_code == 503

        # /api/batch_detect
        app_module.detection_api = None
        with pytest.raises(HTTPException) as exc:
            await app_module.batch_detect([_FakeUploadFile("a.png", png)])
        assert exc.value.status_code == 503

        # /api/model/info
        app_module.detection_api = None
        with pytest.raises(HTTPException) as exc:
            await app_module.model_info()
        assert exc.value.status_code == 503

        # /ws
        app_module.detection_api = None
        ws = _FakeWebSocket([])
        await app_module.websocket_inference(ws)
        assert ws.closed == [1011]

        return loop_thread

    monkeypatch.setattr(app_module, "detection_api", None)
    loop_thread_id = asyncio.run(exercise_routes())
    assert len(recorded_threads) == 6
    assert all(tid != loop_thread_id for tid in recorded_threads), (
        "route handlers must initialise detection API in a worker thread, not the event loop"
    )

    # Exercise ASGI lifespan startup + shutdown through the real FastAPI app.
    lifespan_threads: List[int] = []
    lifecycle_api = _LifecycleAPI()

    def fake_ensure_lifecycle() -> Any:
        lifespan_threads.append(threading.get_ident())
        app_module.detection_api = lifecycle_api
        return lifecycle_api

    monkeypatch.setattr(app_module, "detection_api", None)
    monkeypatch.setattr(detection_module, "_detection_api", None)
    monkeypatch.setattr(app_module, "_ensure_detection_api", fake_ensure_lifecycle)

    async def run_lifespan() -> int:
        loop_thread = threading.get_ident()
        incoming = [{"type": "lifespan.startup"}, {"type": "lifespan.shutdown"}]
        sent_events: List[str] = []

        async def receive() -> Dict[str, Any]:
            return incoming.pop(0)

        async def send(message: Dict[str, Any]) -> None:
            sent_events.append(message["type"])

        await app({"type": "lifespan", "asgi": {"version": "3.0"}}, receive, send)
        assert sent_events == [
            "lifespan.startup.complete",
            "lifespan.shutdown.complete",
        ]
        return loop_thread

    lifespan_loop_thread = asyncio.run(run_lifespan())
    assert len(lifespan_threads) == 1
    assert lifespan_threads[0] != lifespan_loop_thread
    assert cleaned_up == [True]
    assert app_module.detection_api is None


def test_detect_http_endpoints_reject_unsuccessful_detection_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_marker = "/internal/secret/weights.onnx"

    class _FailingResultAPI:
        def __init__(self, error: str) -> None:
            self._error = error

        def detect_image(self, frame: np.ndarray, return_annotated: bool = False) -> Dict[str, Any]:
            return {
                "success": False,
                "error": self._error,
                "detections": [],
                "detection_count": 0,
            }

    png = _png_bytes(width=8, height=6)
    mp_body, mp_ct = _build_multipart_body("image", "frame.png", png)
    b64_body = json.dumps({"image": _png_base64(width=8, height=6)}).encode("utf-8")

    # 1) Runtime inference failure returning success=False -> HTTP 500 (not 200), sanitized.
    monkeypatch.setattr(
        app_module,
        "detection_api",
        _FailingResultAPI(f"Detection failed: {secret_marker} CUDA illegal memory access"),
    )
    status, _headers, resp_body, _pulled = _asgi_request(
        "POST",
        "/api/detect",
        body=mp_body,
        headers=[
            (b"content-type", mp_ct),
            (b"content-length", str(len(mp_body)).encode("ascii")),
        ],
    )
    assert status == 500
    assert secret_marker not in resp_body.decode("utf-8")
    assert "CUDA" not in resp_body.decode("utf-8")

    status, _headers, resp_body, _pulled = _asgi_request(
        "POST",
        "/api/detect_base64",
        body=b64_body,
        headers=[
            (b"content-type", b"application/json"),
            (b"content-length", str(len(b64_body)).encode("ascii")),
        ],
    )
    assert status == 500
    assert secret_marker not in resp_body.decode("utf-8")
    assert "CUDA" not in resp_body.decode("utf-8")

    # 2) Unloaded model returning success=False + "Model not loaded" -> HTTP 503 (not 200).
    monkeypatch.setattr(app_module, "detection_api", _FailingResultAPI("Model not loaded"))
    status, _headers, _resp_body, _pulled = _asgi_request(
        "POST",
        "/api/detect",
        body=mp_body,
        headers=[
            (b"content-type", mp_ct),
            (b"content-length", str(len(mp_body)).encode("ascii")),
        ],
    )
    assert status == 503

    status, _headers, _resp_body, _pulled = _asgi_request(
        "POST",
        "/api/detect_base64",
        body=b64_body,
        headers=[
            (b"content-type", b"application/json"),
            (b"content-length", str(len(b64_body)).encode("ascii")),
        ],
    )
    assert status == 503


def test_batch_detect_rejects_unsuccessful_detection_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_marker = "secret-internal-detail"

    class _FailingBatchAPI:
        def __init__(self, error: str) -> None:
            self._error = error

        def detect_image(self, frame: np.ndarray, return_annotated: bool = False) -> Dict[str, Any]:
            return {
                "success": False,
                "error": self._error,
                "detections": [],
                "detection_count": 0,
            }

    png = _png_bytes(width=8, height=6)
    batch_body, batch_ct = _build_multipart_files_body(
        "images", [("a.png", png), ("b.png", png)]
    )
    headers = [
        (b"content-type", batch_ct),
        (b"content-length", str(len(batch_body)).encode("ascii")),
    ]

    # 1) Runtime inference failure returning success=False -> HTTP 500, no leak.
    monkeypatch.setattr(
        app_module,
        "detection_api",
        _FailingBatchAPI(f"Detection failed: {secret_marker}"),
    )
    status, _headers, resp_body, _pulled = _asgi_request(
        "POST", "/api/batch_detect", body=batch_body, headers=headers
    )
    assert status == 500
    assert secret_marker not in resp_body.decode("utf-8")

    # 2) Unloaded model returning success=False -> HTTP 503.
    monkeypatch.setattr(
        app_module, "detection_api", _FailingBatchAPI("Model not loaded")
    )
    status, _headers, _resp_body, _pulled = _asgi_request(
        "POST", "/api/batch_detect", body=batch_body, headers=headers
    )
    assert status == 503


def test_websocket_maps_unsuccessful_detection_result_to_error_not_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_marker = "/internal/secret/cuda_crash"

    class _FailingWsAPI:
        def __init__(self, error: str) -> None:
            self._error = error

        def detect_image(self, frame: np.ndarray, return_annotated: bool = False) -> Dict[str, Any]:
            return {
                "success": False,
                "error": self._error,
                "detections": [],
                "detection_count": 0,
            }

    frame_msg = json.dumps({"type": "frame", "payload": _png_base64(width=8, height=6)})
    ping_msg = json.dumps({"type": "ping"})

    # 1) Runtime inference failure -> type="error", DETECTION_FAILED, no secret leak, loop continues.
    monkeypatch.setattr(
        app_module,
        "detection_api",
        _FailingWsAPI(f"Detection failed: {secret_marker}"),
    )
    ws_runtime = _FakeWebSocket([frame_msg, ping_msg])
    asyncio.run(app_module.websocket_inference(ws_runtime))
    assert len(ws_runtime.sent) == 2
    assert ws_runtime.sent[0]["type"] == "error"
    assert ws_runtime.sent[0]["error"] == "DETECTION_FAILED"
    assert "timestamp" in ws_runtime.sent[0]
    assert all(msg.get("type") != "result" for msg in ws_runtime.sent)
    assert secret_marker not in json.dumps(ws_runtime.sent)
    assert ws_runtime.sent[1]["type"] == "pong"

    # 2) Unloaded model -> type="error", MODEL_NOT_LOADED, never type="result".
    monkeypatch.setattr(app_module, "detection_api", _FailingWsAPI("Model not loaded"))
    ws_unloaded = _FakeWebSocket([frame_msg])
    asyncio.run(app_module.websocket_inference(ws_unloaded))
    assert len(ws_unloaded.sent) == 1
    assert ws_unloaded.sent[0]["type"] == "error"
    assert ws_unloaded.sent[0]["error"] == "MODEL_NOT_LOADED"
    assert "timestamp" in ws_unloaded.sent[0]
    assert all(msg.get("type") != "result" for msg in ws_unloaded.sent)


def test_cleanup_detection_api_atomically_detaches_without_zombie_resurrection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _TrackedSingleton:
        def __init__(self) -> None:
            self.cleanup_calls = 0
            self.cleanup_ran_unlocked = False

        def cleanup(self) -> None:
            self.cleanup_calls += 1
            # Wait briefly in case t_ensure grabbed the released lock immediately
            # after detach; a non-reentrant lock still held by this thread would
            # time out and fail the assertion.
            acquired = app_module._detection_api_lock.acquire(timeout=2.0)
            if acquired:
                self.cleanup_ran_unlocked = True
                app_module._detection_api_lock.release()

    stale_api = _TrackedSingleton()
    monkeypatch.setattr(app_module, "detection_api", stale_api)
    monkeypatch.setattr(detection_module, "_detection_api", stale_api)

    in_detach = threading.Event()
    allow_detach_finish = threading.Event()
    orig_detach = detection_module.detach_detection_api

    def delayed_detach() -> Any:
        # At this point app_module.detection_api is already None, while
        # detection_module._detection_api still holds stale_api. Because
        # _cleanup_detection_api holds _detection_api_lock across both steps,
        # a concurrent _ensure_detection_api must wait and never resurrect stale_api.
        in_detach.set()
        allow_detach_finish.wait(timeout=5)
        return orig_detach()

    monkeypatch.setattr(app_module, "detach_detection_api", delayed_detach)
    monkeypatch.setattr(app_module, "initialize_detection_api", lambda: False)

    ensure_results: List[Any] = []

    def cleanup_worker() -> None:
        app_module._cleanup_detection_api()

    def ensure_worker() -> None:
        in_detach.wait(timeout=5)
        ensure_results.append(app_module._ensure_detection_api())

    t_cleanup = threading.Thread(target=cleanup_worker)
    t_ensure = threading.Thread(target=ensure_worker)
    t_cleanup.start()
    t_ensure.start()
    assert in_detach.wait(timeout=5)
    # Give ensure_worker time to hit _detection_api_lock while detach is mid-flight.
    time.sleep(0.05)
    assert ensure_results == [], "_ensure_detection_api bypassed lock during cleanup detach"
    allow_detach_finish.set()

    t_cleanup.join(timeout=10)
    t_ensure.join(timeout=10)
    assert not t_cleanup.is_alive()
    assert not t_ensure.is_alive()

    assert ensure_results == [None], "stale singleton must never be resurrected"
    assert app_module.detection_api is None
    assert detection_module.get_detection_api() is None
    assert stale_api.cleanup_calls == 1
    assert stale_api.cleanup_ran_unlocked is True


# ---------------------------------------------------------------------------
# F-04: root endpoint returns lightweight JSON metadata (no legacy HTML/CDN)
# ---------------------------------------------------------------------------
def test_root_returns_json_metadata_without_legacy_html_or_cdn() -> None:
    status, headers, resp_body, _pulled = _asgi_request("GET", "/")
    assert status == 200
    content_type = headers.get("content-type", "")
    assert content_type.startswith("application/json"), content_type

    body_text = resp_body.decode("utf-8")
    body_lower = body_text.lower()
    for forbidden in (
        "<!doctype",
        "<html",
        "<script",
        "<link",
        "cdn.jsdelivr.net",
        "cdnjs.cloudflare.com",
        "http://",
        "https://",
    ):
        assert forbidden not in body_lower, f"unexpected legacy HTML/CDN marker: {forbidden}"

    payload = json.loads(body_text)
    assert payload == {
        "service": "mask-detection-backend",
        "status": "running",
        "docs": "/docs",
        "health": "/api/health",
    }

    assert not hasattr(app_module, "STATIC_DIR")
    assert not hasattr(app_module, "TEMPLATE_DIR")
    assert not hasattr(app_module, "templates")
    static_status, _static_headers, _static_body, _ = _asgi_request("GET", "/static/app.js")
    assert static_status == 404


# ---------------------------------------------------------------------------
# P2-01: ONNX Runtime provider auto-detection (no torch) + pinned requirements
# ---------------------------------------------------------------------------
def _make_fake_ort_module(
    available_providers: List[str],
    captured_calls: List[Tuple[str, List[str]]],
) -> types.ModuleType:
    fake_ort = types.ModuleType("onnxruntime")

    class _FakeInput:
        name = "images"
        shape = [1, 3, 640, 640]

    class _FakeSession:
        def __init__(self, model_path: str, providers: List[str]) -> None:
            captured_calls.append((model_path, list(providers)))
            self._providers = [p for p in providers if p in available_providers] or [
                "CPUExecutionProvider"
            ]

        def get_providers(self) -> List[str]:
            return list(self._providers)

        def get_inputs(self) -> List[_FakeInput]:
            return [_FakeInput()]

        def get_modelmeta(self) -> Any:
            return type(
                "Meta",
                (),
                {"custom_metadata_map": {"names": "{0: 'R_mask', 1: 'W_mask', 2: 'N_mask'}"}},
            )()

    fake_ort.get_available_providers = lambda: list(available_providers)  # type: ignore[attr-defined]
    fake_ort.InferenceSession = _FakeSession  # type: ignore[attr-defined]
    return fake_ort


def test_model_loader_detects_onnx_cuda_without_torch_and_respects_cpu_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    model_file = tmp_path / "dummy.onnx"
    model_file.write_bytes(b"onnx-placeholder")

    captured: List[Tuple[str, List[str]]] = []
    fake_ort = _make_fake_ort_module(
        ["CUDAExecutionProvider", "CPUExecutionProvider"], captured
    )
    monkeypatch.setattr(model_loader_module, "torch", None)
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    # Auto device probes ORT providers and selects CUDA when available.
    auto_loader = ModelLoader(model_path=str(model_file), device=None)
    assert auto_loader.device.type == "cuda"
    assert auto_loader.device.index == 0
    assert str(auto_loader.device) == "cuda:0"
    assert auto_loader.load_model() is True
    assert captured[-1][1] == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert auto_loader.model_info["providers"] == [
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]
    dev_info = auto_loader.get_device_info()
    assert dev_info["device"] == "cuda:0"
    assert dev_info["device_type"] == "cuda"
    assert dev_info["cuda_available"] is True
    assert dev_info["onnx_providers"] == ["CUDAExecutionProvider", "CPUExecutionProvider"]

    # Explicit device="cpu" forces CPUExecutionProvider even when ORT CUDA exists.
    cpu_loader = ModelLoader(model_path=str(model_file), device="cpu")
    assert cpu_loader.device.type == "cpu"
    assert str(cpu_loader.device) == "cpu"
    assert cpu_loader.load_model() is True
    assert captured[-1][1] == ["CPUExecutionProvider"]
    assert cpu_loader.model_info["providers"] == ["CPUExecutionProvider"]
    assert cpu_loader.get_device_info()["device_type"] == "cpu"
    assert cpu_loader.get_device_info()["cuda_available"] is True


def test_model_loader_never_forces_cuda_provider_when_ort_lacks_cuda(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    model_file = tmp_path / "dummy.onnx"
    model_file.write_bytes(b"onnx-placeholder")

    captured: List[Tuple[str, List[str]]] = []
    fake_ort = _make_fake_ort_module(["CPUExecutionProvider"], captured)
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    # Case 1: torch is absent and ORT only has CPUExecutionProvider.
    monkeypatch.setattr(model_loader_module, "torch", None)
    loader_no_torch = ModelLoader(model_path=str(model_file), device="cuda:0")
    assert loader_no_torch.device.type == "cpu"
    assert str(loader_no_torch.device) == "cpu"
    assert loader_no_torch.load_model() is True
    assert captured[-1][1] == ["CPUExecutionProvider"]
    info_no_torch = loader_no_torch.get_device_info()
    assert info_no_torch["cuda_available"] is False
    assert info_no_torch["onnx_providers"] == ["CPUExecutionProvider"]

    # Case 2: torch reports CUDA available, but ORT is CPU-only -> must NOT pass CUDAExecutionProvider.
    class _FakeTorchDevice:
        def __init__(self, spec: str) -> None:
            if ":" in spec:
                dev_type, idx = spec.split(":", 1)
                self.type = dev_type
                self.index: int | None = int(idx)
            else:
                self.type = spec
                self.index = None

        def __str__(self) -> str:
            return f"{self.type}:{self.index}" if self.index is not None else self.type

    fake_cuda = types.SimpleNamespace(
        is_available=lambda: True,
        get_device_name=lambda idx: f"FakeGPU-{idx}",
        get_device_properties=lambda idx: types.SimpleNamespace(total_memory=1024),
        memory_allocated=lambda idx: 128,
        memory_reserved=lambda idx: 256,
        empty_cache=lambda: None,
    )
    fake_torch = types.SimpleNamespace(cuda=fake_cuda, device=_FakeTorchDevice)
    monkeypatch.setattr(model_loader_module, "torch", fake_torch)

    loader_torch_cuda = ModelLoader(model_path=str(model_file), device="auto")
    assert loader_torch_cuda.device.type == "cuda"
    assert loader_torch_cuda.load_model() is True
    assert captured[-1][1] == ["CPUExecutionProvider"]
    assert loader_torch_cuda.model_info["providers"] == ["CPUExecutionProvider"]
    info_torch_cuda = loader_torch_cuda.get_device_info()
    assert info_torch_cuda["cuda_available"] is True
    assert info_torch_cuda["gpu_name"] == "FakeGPU-0"
    assert info_torch_cuda["onnx_providers"] == ["CPUExecutionProvider"]


_LOCK_HASH_OPTION_RE = re.compile(r"\s+--hash(?:=|\s+)(?P<value>\S+)")
_LOCK_SHA256_RE = re.compile(r"[0-9a-fA-F]{64}")


def _require_exact_pin(requirement: Any, source: str) -> str:
    specifiers = list(requirement.specifier)
    assert len(specifiers) == 1, f"expected one exact pin in {source}: {requirement}"
    specifier = specifiers[0]
    assert specifier.operator == "==", (
        f"expected an exact == pin in {source}: {requirement}"
    )
    assert "*" not in specifier.version, (
        f"wildcard pins are not reproducible in {source}: {requirement}"
    )
    return specifier.version


def _parse_hashed_lock(
    text: str, source: str
) -> Dict[str, Tuple[str, frozenset[str]]]:
    """Parse pip-compile style entries with continued SHA-256 hash options."""
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    pinned: Dict[str, Tuple[str, frozenset[str]]] = {}
    logical_lines: List[str] = []
    pending = ""
    for raw in text.splitlines():
        content = raw.split("#", 1)[0].rstrip()
        if not content.strip():
            continue
        if content.endswith("\\"):
            pending += content[:-1].rstrip() + " "
            continue
        logical_lines.append((pending + content.strip()).strip())
        pending = ""
    assert not pending, f"dangling line continuation in {source}"
    assert logical_lines, f"{source} must not be empty"

    for logical in logical_lines:
        first_hash = _LOCK_HASH_OPTION_RE.search(logical)
        assert first_hash is not None, (
            f"missing SHA-256 hashes for lock entry in {source}: {logical}"
        )
        requirement_text = logical[: first_hash.start()].strip()
        hashes: set[str] = set()
        option_pos = first_hash.start()
        while True:
            option = _LOCK_HASH_OPTION_RE.match(logical, option_pos)
            if option is None:
                break
            value = option.group("value")
            algorithm, separator, digest = value.partition(":")
            assert (
                separator
                and algorithm.lower() == "sha256"
                and _LOCK_SHA256_RE.fullmatch(digest)
            ), f"expected --hash=sha256:<64 hex> in {source}: {value!r}"
            hashes.add(digest.lower())
            option_pos = option.end()
        assert not logical[option_pos:].strip(), (
            f"unexpected lock option in {source}: {logical[option_pos:].strip()!r}"
        )
        assert hashes, f"lock entry in {source} has no SHA-256 hashes: {logical}"

        requirement = Requirement(requirement_text)
        assert requirement.url is None, f"URL requirement in {source}: {requirement_text}"
        assert not requirement.extras, (
            f"extra in a closure lock is ambiguous: {requirement_text}"
        )
        name = canonicalize_name(requirement.name)
        if requirement.marker is not None:
            assert name in {"uvloop", "colorama"}, (
                f"unexpected environment marker in {source}: {requirement_text}"
            )
        version = _require_exact_pin(requirement, source)
        assert name not in pinned, f"duplicate lock entry in {source}: {name}"
        pinned[name] = (version, frozenset(hashes))

    assert pinned, f"{source} must not be empty"
    return pinned


def _assert_dev_lock_covers_inference(
    inference_lock: Dict[str, Tuple[str, frozenset[str]]],
    dev_lock: Dict[str, Tuple[str, frozenset[str]]],
) -> None:
    for name, (version, hashes) in inference_lock.items():
        dev_pin = dev_lock.get(name)
        assert dev_pin is not None, (
            f"{name} is missing from requirements-dev.lock"
        )
        dev_version, dev_hashes = dev_pin
        assert dev_version == version, (
            f"{name} differs between the production and dev locks"
        )
        assert hashes <= dev_hashes, (
            f"requirements-dev.lock does not cover all SHA-256 hashes for {name}"
        )


def test_inference_and_dev_requirements_are_pinned_and_slim() -> None:
    import yaml
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    project_root = Path(__file__).resolve().parents[2]
    files = {
        "inference": project_root / "requirements-inference.txt",
        "inference_lock": project_root / "requirements-inference.lock",
        "dev": project_root / "requirements-dev.txt",
        "dev_lock": project_root / "requirements-dev.lock",
        "dockerfile": project_root / "Dockerfile",
        "ci": project_root / ".github" / "workflows" / "ci.yml",
        "readme": project_root / "README.md",
    }

    training_stack = {
        "torch",
        "torchvision",
        "torchaudio",
        "ultralytics",
        "onnxslim",
    }
    runtime_unneeded = {
        "requests",
        "pytest",
        "httpx",
        "black",
        "flake8",
        "jinja2",
    }
    forbidden_inference = training_stack | runtime_unneeded

    def _parse_manifest(path: Path) -> Tuple[Dict[str, str], List[str]]:
        pinned: Dict[str, str] = {}
        includes: List[str] = []
        for raw in path.read_text(encoding="utf-8").splitlines():
            stripped = raw.split("#", 1)[0].strip()
            if not stripped:
                continue
            if stripped.startswith("-r "):
                includes.append(stripped[3:].strip())
                continue
            assert not stripped.startswith("-"), (
                f"unexpected requirement option in {path.name}: {stripped}"
            )
            requirement = Requirement(stripped)
            assert requirement.url is None, f"URL requirement in {path.name}: {stripped}"
            assert requirement.marker is None, f"unexpected marker in {path.name}: {stripped}"
            version = _require_exact_pin(requirement, path.name)
            name = canonicalize_name(requirement.name)
            assert name not in pinned, f"duplicate direct requirement in {path.name}: {name}"
            pinned[name] = version
        assert pinned, f"{path.name} must not be empty"
        return pinned, includes

    inference_direct, inference_includes = _parse_manifest(files["inference"])
    dev_direct, dev_includes = _parse_manifest(files["dev"])
    inference_lock = _parse_hashed_lock(
        files["inference_lock"].read_text(encoding="utf-8"),
        "requirements-inference.lock",
    )
    dev_lock = _parse_hashed_lock(
        files["dev_lock"].read_text(encoding="utf-8"),
        "requirements-dev.lock",
    )

    assert not inference_includes
    assert dev_includes == ["requirements-inference.txt"]
    assert set(inference_direct) == {
        "fastapi",
        "uvicorn",
        "python-multipart",
        "pydantic",
        "onnxruntime",
        "numpy",
        "opencv-python-headless",
        "pillow",
    }
    assert set(dev_direct) == {"pytest", "httpx", "black", "flake8", "requests"}
    assert set(inference_direct).isdisjoint(forbidden_inference)
    assert set(inference_lock).isdisjoint(forbidden_inference)
    assert set(dev_direct).isdisjoint(training_stack)
    assert set(dev_lock).isdisjoint(training_stack)

    # Both manifests must remain the human-readable direct-dependency entry
    # points for the exact versions in their generated closures.
    for name, version in inference_direct.items():
        pin = inference_lock.get(name)
        assert pin is not None and pin[0] == version, (
            f"{name} in requirements-inference.lock drifted from the manifest"
        )
    for name, version in dev_direct.items():
        pin = dev_lock.get(name)
        assert pin is not None and pin[0] == version, (
            f"{name} in requirements-dev.lock drifted from the manifest"
        )

    # The production lock is a full closure, not just the eight direct packages.
    # The dev closure must contain that same runtime closure with identical
    # versions, plus the test/tooling packages that must never enter production.
    inference_transitive = {
        "annotated-doc",
        "annotated-types",
        "anyio",
        "click",
        "flatbuffers",
        "h11",
        "httptools",
        "idna",
        "opentelemetry-api",
        "packaging",
        "protobuf",
        "pydantic-core",
        "python-dotenv",
        "pyyaml",
        "starlette",
        "typing-inspection",
        "typing-extensions",
        "uvloop",
        "watchfiles",
        "websockets",
    }
    assert inference_transitive <= set(inference_lock)
    _assert_dev_lock_covers_inference(inference_lock, dev_lock)
    assert {"requests", "pytest", "httpx", "black", "flake8"} <= set(dev_lock)

    dockerfile_text = files["dockerfile"].read_text(encoding="utf-8")
    active_dockerfile = [
        line.split("#", 1)[0].strip()
        for line in dockerfile_text.splitlines()
        if line.split("#", 1)[0].strip()
    ]
    assert any(
        re.fullmatch(r"COPY\s+requirements-inference\.lock\s+\./", line)
        for line in active_dockerfile
    ), "Dockerfile must copy the inference lock"
    docker_install_lines = [
        line
        for line in active_dockerfile
        if re.search(r"^RUN\s+python -m pip install\b", line)
    ]
    assert len(docker_install_lines) == 1, (
        "Dockerfile must have exactly one reviewed pip install command"
    )
    docker_install = docker_install_lines[0]
    assert "--require-hashes" in docker_install.split()
    assert "--no-deps" in docker_install.split()
    assert re.search(
        r"(?:^|\s)-r\s+requirements-inference\.lock(?:\s|$)", docker_install
    ), "Dockerfile must install the inference lock"
    assert not any(
        re.search(r"requirements-inference\.txt", line) for line in active_dockerfile
    ), "Dockerfile must not install the unpinned inference manifest"

    workflow = yaml.safe_load(files["ci"].read_text(encoding="utf-8"))
    assert set(workflow["jobs"]) == {"verify", "backend-verify", "deploy-verify"}
    backend_steps = workflow["jobs"]["backend-verify"]["steps"]
    setup_python = next(
        step
        for step in backend_steps
        if str(step.get("uses", "")).startswith("actions/setup-python@")
    )
    assert setup_python["with"]["cache"] == "pip"
    assert setup_python["with"]["cache-dependency-path"] == "requirements-dev.lock"
    install_steps = [
        step for step in backend_steps if step.get("name") == "Install backend dev dependencies"
    ]
    assert len(install_steps) == 1
    install_command = install_steps[0]["run"]
    assert "python -m pip install" in install_command
    assert "--require-hashes" in install_command.split()
    assert "--no-deps" in install_command.split()
    assert "-r requirements-dev.lock" in install_command
    assert "requirements-dev.txt" not in install_command
    assert "--trusted-host" not in install_command
    backend_commands = "\n".join(
        str(step.get("run", "")) for step in backend_steps
    )
    assert "python -m pytest backend/tests -q" in backend_commands
    verify_commands = "\n".join(
        str(step.get("run", "")) for step in workflow["jobs"]["verify"]["steps"]
    )
    for command in (
        "npm ci",
        "npx tsc --noEmit",
        "npx vitest run",
        "npx vite build",
        "node --test Web/tests/*.test.mjs",
    ):
        assert command in verify_commands, f"CI browser/Mini Program check removed: {command}"
    deploy_commands = "\n".join(
        str(step.get("run", "")) for step in workflow["jobs"]["deploy-verify"]["steps"]
    )
    for command in ("docker compose config --quiet", "nginx -t", "Content-Security-Policy"):
        assert command in deploy_commands, f"CI deploy check removed: {command}"

    builder_steps = [
        step
        for step in workflow["jobs"]["deploy-verify"]["steps"]
        if step.get("name") == "Validate backend dependency builder"
    ]
    assert len(builder_steps) == 1, (
        "CI must build the builder stage to install the production lock on Linux"
    )
    builder_command = builder_steps[0].get("run", "")
    assert re.search(r"\bdocker build\b", builder_command)
    assert re.search(r"--target(?:=|\s+)builder\b", builder_command)
    assert "-t mask-detection-backend:deps-check" in builder_command
    assert builder_command.strip().endswith(" .")
    assert any(
        re.search(r"\bAS\s+builder\s*$", line) for line in active_dockerfile
    ), "Dockerfile must keep the builder target used by CI"

    readme_text = files["readme"].read_text(encoding="utf-8")
    assert "do not use hashes" not in readme_text
    assert "SHA-256 hashes" in readme_text
    readme_install_commands = [
        line.strip() for line in readme_text.splitlines() if "pip install " in line
    ]
    assert len(readme_install_commands) == 2
    for command in readme_install_commands:
        assert "--require-hashes" in command
        assert "--no-deps" in command
    assert (
        "pip install --require-hashes --no-deps -r requirements-inference.lock"
        in readme_text
    )
    assert (
        "pip install --require-hashes --no-deps -r requirements-dev.lock"
        in readme_text
    )


def _remove_hashed_lock_entry(text: str, package: str) -> str:
    pattern = re.compile(
        rf"^{re.escape(package)}==[^\n]*\n(?:[ \t]+--hash=[^\n]*\n)+",
        re.MULTILINE,
    )
    mutated, count = pattern.subn("", text, count=1)
    assert count == 1, f"expected one entry for {package}"
    return mutated


def _strip_hashes_from_lock_entry(text: str, package: str) -> str:
    pattern = re.compile(
        rf"^(?P<requirement>{re.escape(package)}==[^\n]*?)[ \t]+\\\n"
        r"(?:[ \t]+--hash=[^\n]*\n)+",
        re.MULTILINE,
    )
    mutated, count = pattern.subn(
        lambda match: match.group("requirement") + "\n", text, count=1
    )
    assert count == 1, f"expected one hashed entry for {package}"
    return mutated


def _replace_first_lock_hash(text: str, digest: str) -> str:
    pattern = re.compile(r"--hash=sha256:[0-9a-f]{64}")
    mutated, count = pattern.subn(f"--hash=sha256:{digest}", text, count=1)
    assert count == 1, "expected at least one SHA-256 hash"
    return mutated


def test_dependency_lock_guard_rejects_in_memory_tampering() -> None:
    project_root = Path(__file__).resolve().parents[2]
    inference_text = (project_root / "requirements-inference.lock").read_text(
        encoding="utf-8"
    )
    dev_text = (project_root / "requirements-dev.lock").read_text(encoding="utf-8")
    inference_lock = _parse_hashed_lock(inference_text, "requirements-inference.lock")
    dev_lock = _parse_hashed_lock(dev_text, "requirements-dev.lock")
    _assert_dev_lock_covers_inference(inference_lock, dev_lock)
    assert {"anyio", "pytest"} <= set(dev_lock)

    # Dropping one package from the dev closure must fail the cross-lock guard.
    missing_package_dev = _parse_hashed_lock(
        _remove_hashed_lock_entry(dev_text, "anyio"),
        "mutated-dev-missing-package.lock",
    )
    with pytest.raises(AssertionError, match=r"missing from requirements-dev\.lock"):
        _assert_dev_lock_covers_inference(inference_lock, missing_package_dev)

    # Removing every hash from one entry must fail parsing.
    no_hash_inference = _strip_hashes_from_lock_entry(inference_text, "anyio")
    with pytest.raises(AssertionError, match="missing SHA-256 hashes"):
        _parse_hashed_lock(no_hash_inference, "mutated-no-hashes.lock")

    # A truncated digest is not a valid 64-character SHA-256 value.
    malformed_hash = _replace_first_lock_hash(inference_text, "0" * 63)
    with pytest.raises(AssertionError, match=r"expected --hash=sha256:<64 hex>"):
        _parse_hashed_lock(malformed_hash, "mutated-short-hash.lock")

    # A syntactically valid but different digest must fail the coverage guard.
    first_digest = re.search(r"--hash=sha256:([0-9a-f]{64})", inference_text)
    assert first_digest is not None
    wrong_digest = "0" * 64 if first_digest.group(1) != "0" * 64 else "1" * 64
    wrong_hash_lock = _parse_hashed_lock(
        _replace_first_lock_hash(inference_text, wrong_digest),
        "mutated-wrong-hash.lock",
    )
    with pytest.raises(AssertionError, match="does not cover all SHA-256 hashes"):
        _assert_dev_lock_covers_inference(wrong_hash_lock, dev_lock)

    duplicate_entry = re.search(
        r"(?m)^anyio==[^\n]*\n(?:[ \t]+--hash=[^\n]*\n)+", dev_text
    )
    assert duplicate_entry is not None
    with pytest.raises(AssertionError, match="duplicate lock entry"):
        _parse_hashed_lock(
            dev_text + "\n" + duplicate_entry.group(0),
            "mutated-duplicate.lock",
        )


# ---------------------------------------------------------------------------
# P3-01: WS Origin (CSWSH), optional MASK_API_KEY auth, WS caps/frames, path redaction
# ---------------------------------------------------------------------------
def _asgi_websocket_handshake(
    path: str,
    *,
    headers: List[Tuple[bytes, bytes]] | None = None,
    query_string: bytes = b"",
    incoming_events: List[Dict[str, Any]] | None = None,
) -> List[Dict[str, Any]]:
    """Execute a real ASGI WebSocket scope through FastAPI's app stack."""

    async def _run() -> List[Dict[str, Any]]:
        scope = {
            "type": "websocket",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "scheme": "ws",
            "path": path,
            "raw_path": path.encode("ascii"),
            "query_string": query_string,
            "headers": list(headers or []),
            "client": ("127.0.0.1", 12345),
            "server": ("127.0.0.1", 5000),
            "subprotocols": [],
        }
        queue: List[Dict[str, Any]] = [{"type": "websocket.connect"}]
        if incoming_events:
            queue.extend(incoming_events)
        queue.append({"type": "websocket.disconnect", "code": 1000})

        sent_events: List[Dict[str, Any]] = []

        async def receive() -> Dict[str, Any]:
            if queue:
                return queue.pop(0)
            return {"type": "websocket.disconnect", "code": 1000}

        async def send(message: Dict[str, Any]) -> None:
            sent_events.append(message)

        await app(scope, receive, send)
        return sent_events

    return asyncio.run(_run())


def test_asgi_websocket_ping_and_result_report_inference_time_without_fps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metadata = {
        "bbox": [1, 1, 7, 5],
        "confidence": 0.9,
        "class_id": 0,
        "class_name": "R_mask",
        "center": [4, 3],
        "area": 24,
    }

    class _TimedAPI:
        def detect_image(
            self, frame: np.ndarray, return_annotated: bool = False
        ) -> Dict[str, Any]:
            return {
                "success": True,
                "detections": [metadata],
                "image_shape": frame.shape,
                "detection_count": 1,
                "inference_time": 0.125,
            }

    monkeypatch.delenv("MASK_API_KEY", raising=False)
    monkeypatch.setattr(app_module, "detection_api", _TimedAPI())
    incoming_events = [
        {"type": "websocket.receive", "text": json.dumps({"type": "ping"})},
        {
            "type": "websocket.receive",
            "text": json.dumps(
                {
                    "type": "frame",
                    "payload": _png_base64(width=8, height=6),
                }
            ),
        },
    ]

    events = _asgi_websocket_handshake("/ws", incoming_events=incoming_events)
    assert events[0]["type"] == "websocket.accept"
    messages = [
        json.loads(event["text"])
        for event in events
        if event["type"] == "websocket.send" and "text" in event
    ]
    assert [message["type"] for message in messages] == ["pong", "result"]

    result = messages[1]
    assert isinstance(result["timestamp"], str)
    assert result["timestamp"]
    assert result["success"] is True
    assert result["detections"] == [metadata]
    assert result["detection_count"] == 1
    assert result["image_shape"] == [6, 8, 3]
    assert result["inference_time"] == 0.125
    assert "fps" not in result


class _RichFakeWebSocket(_FakeWebSocket):
    """Fake WebSocket supporting headers, query_params, and raw ASGI receive()."""

    def __init__(
        self,
        events: List[Dict[str, Any]] | None = None,
        *,
        headers: Dict[str, str] | None = None,
        query_params: Dict[str, str] | None = None,
    ) -> None:
        super().__init__([])
        self._events = list(events or [])
        self.headers = dict(headers or {})
        self.query_params = dict(query_params or {})

    async def receive(self) -> Dict[str, Any]:
        if self._events:
            event = self._events.pop(0)
            if event.get("type") == "websocket.disconnect":
                self.client_state = WebSocketState.DISCONNECTED
            return event
        self.client_state = WebSocketState.DISCONNECTED
        return {"type": "websocket.disconnect", "code": 1000}


def test_ws_origin_validation_blocks_cswsh_before_accept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MASK_API_KEY", raising=False)
    monkeypatch.setattr(app_module, "detection_api", _EndpointAPI())

    # Helper unit checks.
    assert app_module._is_allowed_ws_origin(None) is True
    assert app_module._is_allowed_ws_origin("") is True
    assert app_module._is_allowed_ws_origin("http://localhost:8080") is True
    assert app_module._is_allowed_ws_origin("https://evil.example") is False
    assert app_module._is_allowed_ws_origin("https://evil.example", ["*"]) is True

    # 1) Cross-site Origin rejected with 1008 BEFORE accept().
    evil_ws = _RichFakeWebSocket(
        [{"type": "websocket.receive", "text": json.dumps({"type": "ping"})}],
        headers={"Origin": "https://evil.example"},
    )
    asyncio.run(app_module.websocket_inference(evil_ws))
    assert evil_ws.accepted is False
    assert evil_ws.closed == [1008]
    assert evil_ws.sent == []
    assert app_module._active_ws_connections == 0

    # 2) Allowed Origin accepted.
    allowed_ws = _RichFakeWebSocket(
        [{"type": "websocket.receive", "text": json.dumps({"type": "ping"})}],
        headers={"Origin": "http://localhost:8080"},
    )
    asyncio.run(app_module.websocket_inference(allowed_ws))
    assert allowed_ws.accepted is True
    assert len(allowed_ws.sent) == 1
    assert allowed_ws.sent[0]["type"] == "pong"

    # 3) No Origin header (e.g., WeChat mini-program / CLI) accepted.
    no_origin_ws = _RichFakeWebSocket(
        [{"type": "websocket.receive", "text": json.dumps({"type": "ping"})}],
        headers={},
    )
    asyncio.run(app_module.websocket_inference(no_origin_ws))
    assert no_origin_ws.accepted is True
    assert no_origin_ws.sent[0]["type"] == "pong"

    # 4) Real ASGI WebSocket scope rejects evil Origin before websocket.accept.
    asgi_events = _asgi_websocket_handshake(
        "/ws", headers=[(b"origin", b"https://evil.example")]
    )
    assert [event["type"] for event in asgi_events] == ["websocket.close"]
    assert asgi_events[0]["code"] == 1008


def test_api_key_auth_opt_in_http_and_middleware_ordering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FullAPI(_EndpointAPI):
        def __init__(self) -> None:
            self.model_loader = self

        def is_loaded(self) -> bool:
            return True

        def get_model_info(self) -> Dict[str, Any]:
            return {"model_type": "onnx", "model_path": "artifacts/edge_v2/yolo11n_mask_fp32_sim.onnx"}

    monkeypatch.setattr(app_module, "detection_api", _FullAPI())

    png = _png_bytes(width=8, height=6)
    mp_detect_body, mp_detect_ct = _build_multipart_body("image", "a.png", png)
    mp_batch_body, mp_batch_ct = _build_multipart_files_body("images", [("a.png", png)])
    b64_body = json.dumps({"image": _png_base64(width=8, height=6)}).encode("utf-8")

    # 1) When MASK_API_KEY is unset, all endpoints remain open (100% backward compatible).
    monkeypatch.delenv("MASK_API_KEY", raising=False)
    status, _, _, _ = _asgi_request("GET", "/api/model/info")
    assert status == 200
    status, _, _, _ = _asgi_request(
        "POST",
        "/api/detect_base64",
        body=b64_body,
        headers=[
            (b"content-type", b"application/json"),
            (b"content-length", str(len(b64_body)).encode("ascii")),
        ],
    )
    assert status == 200

    # 2) Enable MASK_API_KEY dynamically.
    secret = "test-prod-api-key-987654"
    monkeypatch.setenv("MASK_API_KEY", secret)

    # Public/health/CORS preflight routes stay open without credentials.
    status, _, _, _ = _asgi_request("GET", "/")
    assert status == 200
    status, _, _, _ = _asgi_request("GET", "/api/health")
    assert status == 200
    status, preflight_headers, _, _ = _asgi_request(
        "OPTIONS",
        "/api/detect",
        headers=[
            (b"origin", b"http://localhost:8080"),
            (b"access-control-request-method", b"POST"),
            (b"access-control-request-headers", b"x-api-key"),
        ],
    )
    assert status == 200
    assert preflight_headers.get("access-control-allow-origin") == "http://localhost:8080"

    # Protected endpoints reject missing or wrong credentials with 401 + WWW-Authenticate.
    protected_requests = [
        ("GET", "/api/model/info", b"", []),
        ("POST", "/api/detect_base64", b64_body, [(b"content-type", b"application/json")]),
        ("POST", "/api/detect", mp_detect_body, [(b"content-type", mp_detect_ct)]),
        ("POST", "/api/batch_detect", mp_batch_body, [(b"content-type", mp_batch_ct)]),
    ]
    for method, path, body, base_headers in protected_requests:
        for bad_headers in (
            [],
            [(b"x-api-key", b"wrong-key")],
            [(b"authorization", b"Bearer wrong-key")],
        ):
            status, resp_headers, resp_body, pulled = _asgi_request(
                method, path, body=body, headers=base_headers + bad_headers
            )
            assert status == 401, (method, path, bad_headers)
            assert json.loads(resp_body) == {"detail": "未授权访问"}
            assert resp_headers.get("www-authenticate") == "Bearer"
            assert pulled == 0, "unauthenticated request must not read request body"

    # Middleware ordering: CORSMiddleware (outer) -> _ApiKeyAuthMiddleware (middle) -> _RequestLimitMiddleware (inner).
    # An unauthenticated oversized non-multipart POST with allowed Origin must get 401 (not 415/413),
    # pull 0 bytes, and still include CORS headers.
    huge_payload = b"X" * (64 * 1024)
    status, resp_headers, _, pulled = _asgi_request(
        "POST",
        "/api/detect",
        body=huge_payload,
        headers=[
            (b"origin", b"http://localhost:8080"),
            (b"content-type", b"application/x-www-form-urlencoded"),
            (b"content-length", str(len(huge_payload)).encode("ascii")),
        ],
    )
    assert status == 401
    assert pulled == 0
    assert resp_headers.get("access-control-allow-origin") == "http://localhost:8080"

    # Valid X-API-Key and Authorization: Bearer credentials succeed across all protected endpoints.
    for auth_header in (
        (b"x-api-key", secret.encode("utf-8")),
        (b"authorization", f"Bearer {secret}".encode("utf-8")),
    ):
        for method, path, body, base_headers in protected_requests:
            status, _, _, _ = _asgi_request(
                method, path, body=body, headers=base_headers + [auth_header]
            )
            assert status == 200, (method, path, auth_header)


def test_api_key_auth_websocket_headers_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "ws-secret-key-xyz"
    monkeypatch.setenv("MASK_API_KEY", secret)
    monkeypatch.setattr(app_module, "detection_api", _EndpointAPI())

    ping_event = [{"type": "websocket.receive", "text": json.dumps({"type": "ping"})}]

    # Missing or wrong credentials, including a valid query token, are rejected
    # with 1008 before accept(), without consuming a connection slot or replying.
    for headers, query_params in (
        ({}, {}),
        ({"X-API-Key": "wrong"}, {}),
        ({"Authorization": "Bearer wrong"}, {}),
        ({}, {"token": secret}),
        ({"X-API-Key": "wrong"}, {"token": secret}),
    ):
        ws = _RichFakeWebSocket(ping_event, headers=headers, query_params=query_params)
        asyncio.run(app_module.websocket_inference(ws))
        assert ws.accepted is False
        assert ws.closed == [1008]
        assert ws.sent == []
        assert app_module._active_ws_connections == 0

    # Valid X-API-Key or Authorization: Bearer headers are accepted.
    for headers, query_params in (
        ({"X-API-Key": secret}, {}),
        ({"Authorization": f"Bearer {secret}"}, {}),
    ):
        ws = _RichFakeWebSocket(ping_event, headers=headers, query_params=query_params)
        asyncio.run(app_module.websocket_inference(ws))
        assert ws.accepted is True
        assert len(ws.sent) == 1
        assert ws.sent[0]["type"] == "pong"

    # Real ASGI WebSocket scope: no credentials or only a valid query token
    # closes with 1008 before accept; valid headers are accepted and answer pong.
    rejected_events = _asgi_websocket_handshake("/ws")
    assert [event["type"] for event in rejected_events] == ["websocket.close"]
    assert rejected_events[0]["code"] == 1008

    query_only_events = _asgi_websocket_handshake(
        "/ws",
        query_string=f"token={secret}".encode("ascii"),
        incoming_events=[{"type": "websocket.receive", "text": json.dumps({"type": "ping"})}],
    )
    assert [event["type"] for event in query_only_events] == ["websocket.close"]
    assert query_only_events[0]["code"] == 1008

    for auth_header in (
        (b"x-api-key", secret.encode("ascii")),
        (b"authorization", f"Bearer {secret}".encode("ascii")),
    ):
        accepted_events = _asgi_websocket_handshake(
            "/ws",
            headers=[auth_header],
            incoming_events=[{"type": "websocket.receive", "text": json.dumps({"type": "ping"})}],
        )
        assert accepted_events[0]["type"] == "websocket.accept"
        assert json.loads(accepted_events[1]["text"])["type"] == "pong"


def test_websocket_max_connections_returns_1013_and_recovers_after_disconnect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MASK_API_KEY", raising=False)
    monkeypatch.setattr(app_module, "detection_api", _EndpointAPI())
    monkeypatch.setattr(app_module, "MAX_WS_CONNECTIONS", 1)
    monkeypatch.setattr(app_module, "_active_ws_connections", 0)

    async def exercise() -> None:
        entered = asyncio.Event()
        release = asyncio.Event()

        class _BlockingWS(_RichFakeWebSocket):
            async def receive(self) -> Dict[str, Any]:
                entered.set()
                await release.wait()
                self.client_state = WebSocketState.DISCONNECTED
                return {"type": "websocket.disconnect", "code": 1000}

        first = _BlockingWS()
        first_task = asyncio.create_task(app_module.websocket_inference(first))
        await entered.wait()
        assert app_module._active_ws_connections == 1

        # Second connection exceeds MAX_WS_CONNECTIONS -> rejected with 1013 before accept().
        second = _RichFakeWebSocket(
            [{"type": "websocket.receive", "text": json.dumps({"type": "ping"})}]
        )
        await app_module.websocket_inference(second)
        assert second.accepted is False
        assert second.closed == [1013]
        assert app_module._active_ws_connections == 1

        # Release first connection -> count returns to 0 and third connection succeeds.
        release.set()
        await first_task
        assert app_module._active_ws_connections == 0

        third = _RichFakeWebSocket(
            [{"type": "websocket.receive", "text": json.dumps({"type": "ping"})}]
        )
        await app_module.websocket_inference(third)
        assert third.accepted is True
        assert third.sent[0]["type"] == "pong"
        assert app_module._active_ws_connections == 0

        # Failure during accept() must also release the slot.
        class _FailingAcceptWS(_RichFakeWebSocket):
            async def accept(self) -> None:
                raise RuntimeError("handshake broken")

        broken = _FailingAcceptWS()
        await app_module.websocket_inference(broken)
        assert app_module._active_ws_connections == 0

    asyncio.run(exercise())


def test_websocket_idle_timeout_and_binary_frame_handling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MASK_API_KEY", raising=False)
    monkeypatch.setattr(app_module, "detection_api", _EndpointAPI())

    # 1) Binary frame returns UNSUPPORTED_FRAME and closes with 1003.
    binary_ws = _RichFakeWebSocket(
        [{"type": "websocket.receive", "bytes": b"\x89PNG\r\n\x1a\n"}]
    )
    asyncio.run(app_module.websocket_inference(binary_ws))
    assert binary_ws.accepted is True
    assert binary_ws.sent == [{"type": "error", "error": "UNSUPPORTED_FRAME"}]
    assert binary_ws.closed == [1003]
    assert app_module._active_ws_connections == 0

    # 2) Idle timeout closes gracefully with 1000.
    monkeypatch.setattr(app_module, "WS_IDLE_TIMEOUT_SECONDS", 0.05)

    class _IdleWS(_RichFakeWebSocket):
        async def receive(self) -> Dict[str, Any]:
            await asyncio.sleep(5.0)
            return {"type": "websocket.disconnect", "code": 1000}

    idle_ws = _IdleWS()
    started = time.perf_counter()
    asyncio.run(app_module.websocket_inference(idle_ws))
    elapsed = time.perf_counter() - started
    assert elapsed < 1.0
    assert idle_ws.accepted is True
    assert idle_ws.closed == [1000]
    assert app_module._active_ws_connections == 0


def test_model_info_sanitizes_absolute_model_path_without_mutating_loader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MASK_API_KEY", raising=False)

    class _PathInfoAPI:
        def __init__(self, raw_info: Dict[str, Any]) -> None:
            self._raw_info = raw_info
            self.model_loader = self

        def get_model_info(self) -> Dict[str, Any]:
            return self._raw_info

    # Case 1: path inside PROJECT_ROOT -> project-relative POSIX path, no drive/root prefix.
    inside_abs = str(
        (app_module.PROJECT_ROOT / "artifacts" / "edge_v2" / "yolo11n_mask_fp32_sim.onnx").resolve()
    )
    inside_raw = {"model_type": "onnx", "model_path": inside_abs}
    monkeypatch.setattr(app_module, "detection_api", _PathInfoAPI(inside_raw))
    status, _, resp_body, _ = _asgi_request("GET", "/api/model/info")
    assert status == 200
    payload = json.loads(resp_body)
    assert payload["model_path"] == "artifacts/edge_v2/yolo11n_mask_fp32_sim.onnx"
    assert inside_raw["model_path"] == inside_abs, "must not mutate underlying ModelLoader info dict"

    # Case 2: POSIX and Windows absolute paths outside PROJECT_ROOT -> basename only.
    for external_abs, expected_name in (
        ("/var/tmp/secret/private_model.onnx", "private_model.onnx"),
        (r"C:\Users\admin\secret\weights.onnx", "weights.onnx"),
    ):
        ext_raw = {"model_type": "onnx", "model_path": external_abs}
        monkeypatch.setattr(app_module, "detection_api", _PathInfoAPI(ext_raw))
        status, _, resp_body, _ = _asgi_request("GET", "/api/model/info")
        assert status == 200
        payload = json.loads(resp_body)
        assert payload["model_path"] == expected_name
        assert ":\\" not in payload["model_path"]
        assert not payload["model_path"].startswith("/")
        assert ext_raw["model_path"] == external_abs
