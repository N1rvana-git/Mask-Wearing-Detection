"""FastAPI backend for the mask detection system (YOLOv11 primary pipeline)."""

from __future__ import annotations

import asyncio
import base64
import hmac
import io
import json
import logging
import os
import sys
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
from fastapi import (
    FastAPI,
    File,
    HTTPException,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.websockets import WebSocketState

try:
    import python_multipart as _multipart
    from python_multipart.exceptions import FormParserError as _FormParserError
    from python_multipart.multipart import parse_options_header as _parse_options_header
except ModuleNotFoundError:  # pragma: no cover
    import multipart as _multipart  # type: ignore[no-redef]
    from multipart.exceptions import FormParserError as _FormParserError  # type: ignore[no-redef]
    from multipart.multipart import parse_options_header as _parse_options_header  # type: ignore[no-redef]

# Ensure project root is on PYTHONPATH for absolute imports
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.api.detection import (  # noqa: E402
    detach_detection_api,
    get_detection_api,
    initialize_detection_api,
)


class Base64ImagePayload(BaseModel):
    image: str


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration helpers (environment driven, deterministic defaults)
# ---------------------------------------------------------------------------
def _env_int(
    name: str,
    default: int,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
) -> int:
    """Read an integer env var, falling back to ``default`` and clamping."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except (TypeError, ValueError):
        logger.warning("Invalid %s=%r, using default %s", name, raw, default)
        return default
    if minimum is not None:
        value = max(minimum, value)
    if maximum is not None:
        value = min(maximum, value)
    return value


DEFAULT_CORS_ORIGINS = [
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
]

INFERENCE_CONCURRENCY = _env_int("MASK_INFERENCE_CONCURRENCY", 3, 1, 8)
MAX_WS_MESSAGE_BYTES = _env_int(
    "MASK_WS_MAX_MESSAGE_BYTES", 8 * 1024 * 1024, 1, 1024 * 1024 * 1024
)
MAX_BASE64_PAYLOAD_BYTES = _env_int(
    "MASK_BASE64_MAX_BYTES", MAX_WS_MESSAGE_BYTES, 1, 1024 * 1024 * 1024
)
MAX_BATCH_FILES = _env_int("MASK_BATCH_MAX_FILES", 16, 1, 1024)
MAX_UPLOAD_BYTES = _env_int(
    "MASK_UPLOAD_MAX_BYTES", 12 * 1024 * 1024, 1, 1024 * 1024 * 1024
)
MAX_IMAGE_PIXELS = _env_int(
    "MASK_MAX_IMAGE_PIXELS", 25_000_000, 1, 500_000_000
)
MAX_WS_CONNECTIONS = _env_int("MASK_WS_MAX_CONNECTIONS", 32, 1, 512)
WS_IDLE_TIMEOUT_SECONDS = _env_int("MASK_WS_IDLE_TIMEOUT_SECONDS", 300, 0, 86400)
UPLOAD_READ_CHUNK_BYTES = 64 * 1024
BASE64_JSON_OVERHEAD_BYTES = 64 * 1024
MULTIPART_OVERHEAD_BYTES = 16 * 1024
MULTIPART_PART_OVERHEAD_BYTES = 4 * 1024
MAX_DETECT_MULTIPART_PARTS = 4


def _parse_cors_origins(raw: Optional[str]) -> List[str]:
    """Parse a comma separated CORS_ORIGINS value (fallback: localhost)."""
    if raw is None:
        raw = os.environ.get("CORS_ORIGINS", "")
    origins = [origin.strip() for origin in raw.split(",") if origin.strip()]
    return origins or list(DEFAULT_CORS_ORIGINS)


def _resolve_cors_settings(raw: Optional[str] = None) -> Tuple[List[str], bool]:
    """Return ``(allow_origins, allow_credentials)``.

    Browsers reject ``Access-Control-Allow-Origin: *`` together with
    ``Access-Control-Allow-Credentials: true``, so a wildcard configuration
    always disables credentials.
    """
    origins = _parse_cors_origins(raw)
    allow_credentials = "*" not in origins
    return origins, allow_credentials


CORS_ORIGINS, CORS_ALLOW_CREDENTIALS = _resolve_cors_settings()

PROTECTED_API_PATHS = frozenset(
    {
        "/api/detect",
        "/api/detect_base64",
        "/api/batch_detect",
        "/api/model/info",
    }
)


def _get_configured_api_key() -> str:
    """Read optional MASK_API_KEY dynamically (empty disables auth)."""
    return os.environ.get("MASK_API_KEY", "").strip()


def _is_authorized_api_key(provided: Optional[str], expected: str) -> bool:
    """Constant-time comparison for shared API key credentials."""
    if not provided or not expected:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


def _is_allowed_ws_origin(
    origin: Optional[str], allowed_origins: Optional[List[str]] = None
) -> bool:
    """Validate WebSocket Origin header against CORS_ORIGINS to prevent CSWSH.

    Non-browser clients (WeChat mini-program, CLI/SDK scripts) typically omit
    the ``Origin`` header and are allowed through.
    """
    if origin is None or not origin.strip():
        return True
    origins = CORS_ORIGINS if allowed_origins is None else allowed_origins
    if "*" in origins:
        return True
    return origin.strip() in origins


def _extract_bearer_token(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    parts = value.strip().split(None, 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        token = parts[1].strip()
        return token or None
    return None


def _extract_api_key_from_asgi_headers(headers) -> Optional[str]:
    bearer_token: Optional[str] = None
    for raw_name, raw_value in headers:
        name = raw_name.lower()
        if name == b"x-api-key":
            try:
                val = raw_value.decode("utf-8").strip()
            except UnicodeDecodeError:
                val = raw_value.decode("latin-1").strip()
            if val:
                return val
        elif name == b"authorization" and bearer_token is None:
            try:
                val = raw_value.decode("utf-8")
            except UnicodeDecodeError:
                val = raw_value.decode("latin-1")
            bearer_token = _extract_bearer_token(val)
    return bearer_token


def _get_mapping_value_ci(mapping, target_key: str) -> Optional[str]:
    if mapping is None:
        return None
    target_lower = target_key.lower()
    getter = getattr(mapping, "get", None)
    if callable(getter):
        val = getter(target_lower)
        if val is not None:
            return str(val)
        val = getter(target_key)
        if val is not None:
            return str(val)
    items_fn = getattr(mapping, "items", None)
    if callable(items_fn):
        for key, value in items_fn():
            if str(key).lower() == target_lower:
                return str(value)
    return None


def _extract_ws_api_key(websocket: WebSocket) -> Optional[str]:
    headers = getattr(websocket, "headers", None)
    x_api_key = _get_mapping_value_ci(headers, "x-api-key")
    if x_api_key and x_api_key.strip():
        return x_api_key.strip()
    auth_header = _get_mapping_value_ci(headers, "authorization")
    bearer = _extract_bearer_token(auth_header)
    if bearer:
        return bearer
    query_params = getattr(websocket, "query_params", None)
    token = _get_mapping_value_ci(query_params, "token")
    if token and token.strip():
        return token.strip()
    return None


def _sanitize_model_path(raw_path: str) -> str:
    """Return a project-relative POSIX path or basename so host paths never leak."""
    if os.name != "nt" and (PureWindowsPath(raw_path).is_absolute() or "\\" in raw_path):
        return PureWindowsPath(raw_path).name
    try:
        resolved = Path(raw_path).resolve()
        relative = resolved.relative_to(PROJECT_ROOT.resolve())
        return relative.as_posix()
    except (ValueError, OSError):
        if "\\" in raw_path:
            return PureWindowsPath(raw_path).name
        return Path(raw_path).name


class _ApiKeyAuthMiddleware:
    """Pure-ASGI optional shared-key auth for inference and metadata endpoints."""

    def __init__(self, asgi_app) -> None:
        self.app = asgi_app

    async def __call__(self, scope, receive, send) -> None:
        if scope.get("type") != "http" or scope.get("method", "").upper() == "OPTIONS":
            await self.app(scope, receive, send)
            return

        path = (scope.get("path") or "").rstrip("/")
        if path not in PROTECTED_API_PATHS:
            await self.app(scope, receive, send)
            return

        expected_key = _get_configured_api_key()
        if not expected_key:
            await self.app(scope, receive, send)
            return

        provided_key = _extract_api_key_from_asgi_headers(scope.get("headers", ()))
        if not _is_authorized_api_key(provided_key, expected_key):
            response = JSONResponse(
                status_code=401,
                content={"detail": "未授权访问"},
                headers={"WWW-Authenticate": "Bearer"},
            )
            await response(scope, receive, send)
            return

        await self.app(scope, receive, send)


class _RequestBodyTooLarge(Exception):
    """Internal sentinel raised when a streamed HTTP request body exceeds its cap."""


class _MultipartLimitExceeded(Exception):
    """Raised inside MultipartParser callbacks to abort parsing immediately."""

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


def _parse_multipart_content_type(headers) -> Tuple[bool, Optional[bytes]]:
    """Parse ``Content-Type`` with the exact same parser Starlette uses.

    Returns ``(is_multipart, boundary_bytes_or_none)``.
    """
    for header_name, header_value in headers:
        if header_name.lower() != b"content-type":
            continue
        media_type, params = _parse_options_header(header_value)
        if media_type != b"multipart/form-data":
            return False, None
        boundary = params.get(b"boundary")
        return True, (boundary if boundary else None)
    return False, None


class _MultipartStreamTracker:
    """O(1)-memory multipart tracker backed by Starlette's own MultipartParser."""

    def __init__(
        self,
        boundary: bytes,
        *,
        max_parts: int,
        max_part_bytes: int,
        max_part_header_bytes: int,
        parts_exceeded_detail: str,
        part_size_exceeded_detail: str,
    ) -> None:
        self._max_parts = max_parts
        self._max_part_bytes = max_part_bytes
        self._max_part_header_bytes = max_part_header_bytes
        self._parts_exceeded_detail = parts_exceeded_detail
        self._part_size_exceeded_detail = part_size_exceeded_detail
        self._part_count = 0
        self._current_part_header_bytes = 0
        self._current_part_data_bytes = 0
        callbacks = {
            "on_part_begin": self._on_part_begin,
            "on_header_field": self._on_header_bytes,
            "on_header_value": self._on_header_bytes,
            "on_part_data": self._on_part_data,
        }
        self._parser = _multipart.MultipartParser(boundary, callbacks)

    def _on_part_begin(self) -> None:
        self._part_count += 1
        if self._part_count > self._max_parts:
            raise _MultipartLimitExceeded(self._parts_exceeded_detail)
        self._current_part_header_bytes = 0
        self._current_part_data_bytes = 0

    def _on_header_bytes(self, _data: bytes, start: int, end: int) -> None:
        self._current_part_header_bytes += end - start
        if self._current_part_header_bytes > self._max_part_header_bytes:
            raise _MultipartLimitExceeded(self._part_size_exceeded_detail)

    def _on_part_data(self, _data: bytes, start: int, end: int) -> None:
        self._current_part_data_bytes += end - start
        if self._current_part_data_bytes > self._max_part_bytes:
            raise _MultipartLimitExceeded(self._part_size_exceeded_detail)

    def feed(self, chunk: bytes) -> Optional[str]:
        """Feed one body chunk; return a 413 detail string when a limit is exceeded."""
        if not chunk:
            return None
        try:
            self._parser.write(chunk)
        except _MultipartLimitExceeded as exc:
            return exc.detail
        except _FormParserError:
            # Invalid multipart syntax: Starlette's MultiPartParser will reject
            # this exact chunk with 400.
            return None
        return None


class _RequestLimitMiddleware:
    """Pure-ASGI request body & multipart part-count caps before body parsing."""

    def __init__(self, asgi_app) -> None:
        self.app = asgi_app

    async def _send_error(
        self, scope, receive, send, status_code: int, detail: str
    ) -> None:
        response = JSONResponse(status_code=status_code, content={"detail": detail})
        await response(scope, receive, send)

    def _resolve_policy(
        self, path: str, headers
    ) -> Optional[
        Tuple[
            Optional[Tuple[int, str]],
            Optional[Tuple[int, str, Optional[_MultipartStreamTracker]]],
        ]
    ]:
        if path == "/api/detect_base64":
            max_payload = MAX_BASE64_PAYLOAD_BYTES
            return None, (
                max_payload + BASE64_JSON_OVERHEAD_BYTES,
                f"Base64 图像载荷超过限制 (最大 {max_payload} 字节)",
                None,
            )
        if path == "/api/detect":
            is_multipart, boundary = _parse_multipart_content_type(headers)
            if not is_multipart:
                return (415, "仅支持 multipart/form-data 上传"), None
            if not boundary:
                return (400, "multipart/form-data 缺少有效 boundary"), None
            max_upload = MAX_UPLOAD_BYTES
            max_body = max_upload + MULTIPART_OVERHEAD_BYTES
            size_detail = f"文件大小超过限制 (最大 {max_upload} 字节)"
            try:
                tracker = _MultipartStreamTracker(
                    boundary,
                    max_parts=MAX_DETECT_MULTIPART_PARTS,
                    max_part_bytes=max_upload,
                    max_part_header_bytes=MULTIPART_PART_OVERHEAD_BYTES,
                    parts_exceeded_detail="上传表单字段数量超过限制",
                    part_size_exceeded_detail=size_detail,
                )
            except (ValueError, _FormParserError):
                return (400, "multipart/form-data boundary 无效"), None
            return None, (max_body, size_detail, tracker)
        if path == "/api/batch_detect":
            is_multipart, boundary = _parse_multipart_content_type(headers)
            if not is_multipart:
                return (415, "仅支持 multipart/form-data 上传"), None
            if not boundary:
                return (400, "multipart/form-data 缺少有效 boundary"), None
            max_files = MAX_BATCH_FILES
            max_upload = MAX_UPLOAD_BYTES
            max_body = (
                max_files * (max_upload + MULTIPART_PART_OVERHEAD_BYTES)
                + MULTIPART_OVERHEAD_BYTES
            )
            size_detail = f"文件大小超过限制 (最大 {max_upload} 字节)"
            parts_detail = f"批量上传文件数量超过限制 (最大 {max_files} 个)"
            try:
                tracker = _MultipartStreamTracker(
                    boundary,
                    max_parts=max_files,
                    max_part_bytes=max_upload,
                    max_part_header_bytes=MULTIPART_PART_OVERHEAD_BYTES,
                    parts_exceeded_detail=parts_detail,
                    part_size_exceeded_detail=size_detail,
                )
            except (ValueError, _FormParserError):
                return (400, "multipart/form-data boundary 无效"), None
            return None, (max_body, size_detail, tracker)
        return None

    async def __call__(self, scope, receive, send) -> None:
        if scope.get("type") != "http" or scope.get("method") != "POST":
            await self.app(scope, receive, send)
            return

        headers = scope.get("headers", ())
        policy = self._resolve_policy(scope.get("path", ""), headers)
        if policy is None:
            await self.app(scope, receive, send)
            return

        immediate_error, limits = policy
        if immediate_error is not None:
            status_code, detail = immediate_error
            await self._send_error(scope, receive, send, status_code, detail)
            return

        if limits is None:
            await self.app(scope, receive, send)
            return

        max_body_bytes, default_detail, multipart_tracker = limits

        for header_name, header_value in headers:
            if header_name.lower() == b"content-length":
                try:
                    declared = int(header_value.decode("ascii").strip())
                except (UnicodeDecodeError, ValueError):
                    break
                if declared > max_body_bytes:
                    await self._send_error(scope, receive, send, 413, default_detail)
                    return
                break

        total_bytes = 0
        response_started = False
        oversized = False
        reject_detail = default_detail

        async def bounded_receive():
            nonlocal total_bytes, oversized, reject_detail
            message = await receive()
            if message.get("type") == "http.request":
                chunk = message.get("body", b"")
                total_bytes += len(chunk)
                if total_bytes > max_body_bytes:
                    oversized = True
                    reject_detail = default_detail
                    raise _RequestBodyTooLarge()
                if multipart_tracker is not None and chunk:
                    tracker_error = multipart_tracker.feed(chunk)
                    if tracker_error is not None:
                        oversized = True
                        reject_detail = tracker_error
                        raise _RequestBodyTooLarge()
            return message

        async def tracking_send(message):
            nonlocal response_started
            if oversized:
                return
            if message.get("type") == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, bounded_receive, tracking_send)
        except _RequestBodyTooLarge:
            pass

        if oversized and not response_started:
            await self._send_error(scope, receive, send, 413, reject_detail)


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    """Load detection API off the event loop at startup and unload on shutdown."""
    api = await _get_ready_api()
    if api is not None:
        logger.info("Detection API initialised during startup")
    else:
        logger.error("Detection API failed to initialise during startup")
    try:
        yield
    finally:
        await run_in_threadpool(_cleanup_detection_api)


app = FastAPI(title="Mask Detection FastAPI", version="1.0.0", lifespan=_lifespan)

app.add_middleware(_RequestLimitMiddleware)
app.add_middleware(_ApiKeyAuthMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=CORS_ALLOW_CREDENTIALS,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Per-loop asyncio.Semaphore: the app may be imported by tests that run several
# event loops (TestClient), and an asyncio primitive must not be shared across
# loops. In production there is exactly one loop.
_inference_semaphore: asyncio.Semaphore = asyncio.Semaphore(INFERENCE_CONCURRENCY)
_inference_semaphore_loop: Optional[asyncio.AbstractEventLoop] = None
_inference_semaphore_lock = threading.Lock()

_active_ws_connections: int = 0
_ws_connections_lock = threading.Lock()


def _get_inference_semaphore() -> asyncio.Semaphore:
    global _inference_semaphore, _inference_semaphore_loop
    loop = asyncio.get_running_loop()
    if _inference_semaphore_loop is loop:
        return _inference_semaphore
    with _inference_semaphore_lock:
        if _inference_semaphore_loop is not loop:
            _inference_semaphore = asyncio.Semaphore(INFERENCE_CONCURRENCY)
            _inference_semaphore_loop = loop
        return _inference_semaphore


def _ws_message_too_large(raw_message: str) -> bool:
    """True when the received WebSocket text payload exceeds the configured cap.

    The fast path compares the Python character count first. Base64/JSON storm
    payloads are ASCII, so an oversized message is rejected without allocating
    and copying a second multi-megabyte UTF-8 buffer on the event-loop thread.
    Only a string that is short enough by character count but multi-byte pays
    for the exact UTF-8 measurement (a multi-byte character cannot be smaller
    than one byte).
    """
    try:
        if len(raw_message) > MAX_WS_MESSAGE_BYTES:
            return True
        size = len(raw_message.encode("utf-8"))
    except (AttributeError, UnicodeEncodeError):
        return True
    return size > MAX_WS_MESSAGE_BYTES


detection_api = None
_detection_api_lock = threading.Lock()


def _ensure_detection_api():
    """Initialise the detection API once (double-checked locking, single attempt)."""
    global detection_api
    api = detection_api
    if api is not None:
        return api

    with _detection_api_lock:
        # Another request may have finished initialising while we waited.
        if detection_api is not None:
            return detection_api

        api = get_detection_api()
        if api is None and initialize_detection_api():
            api = get_detection_api()

        detection_api = api
        if api is None:
            logger.error("Failed to initialise detection API")
        return detection_api


async def _get_ready_api():
    """Return the detection API without blocking the event loop on initialisation."""
    api = detection_api
    if api is not None:
        return api
    return await run_in_threadpool(_ensure_detection_api)


def _cleanup_detection_api() -> None:
    """Atomically detach the loaded detection API on shutdown, then unload it."""
    global detection_api
    apis_to_cleanup = []
    with _detection_api_lock:
        api = detection_api
        detection_api = None
        singleton = detach_detection_api()
        if api is not None:
            apis_to_cleanup.append(api)
        if singleton is not None and singleton is not api:
            apis_to_cleanup.append(singleton)

    for instance in apis_to_cleanup:
        cleanup = getattr(instance, "cleanup", None)
        if callable(cleanup):
            cleanup()


def _raise_for_failed_detection(result: object) -> None:
    """Translate a ``success=False`` detection result into an HTTP error."""
    if isinstance(result, dict) and result.get("success", True):
        return
    error_message = (
        str(result.get("error") or "") if isinstance(result, dict) else "invalid result"
    )
    logger.error("Detection returned unsuccessful result: %s", error_message or "unknown error")
    if error_message == "Model not loaded":
        raise HTTPException(status_code=503, detail="检测模型尚未加载")
    raise HTTPException(status_code=500, detail="目标检测失败")


def _pil_to_bgr(image: Image.Image) -> np.ndarray:
    rgb_image = image.convert("RGB")
    return cv2.cvtColor(np.array(rgb_image), cv2.COLOR_RGB2BGR)


class ImageDecodeError(ValueError):
    """The payload is not a decodable image (maps to a 400 / INVALID_IMAGE)."""


def _validate_image_dimensions(width: int, height: int) -> None:
    if width <= 0 or height <= 0:
        raise ImageDecodeError("无效的图像尺寸")
    if width * height > MAX_IMAGE_PIXELS:
        raise ImageDecodeError("图像像素数超过限制")


def _open_image(contents: bytes) -> np.ndarray:
    """Decode uploaded bytes into a BGR array (CPU-bound; call in threadpool)."""
    try:
        with Image.open(io.BytesIO(contents)) as pil_image:
            width, height = pil_image.size
            _validate_image_dimensions(width, height)
            return _pil_to_bgr(pil_image)
    except ImageDecodeError:
        raise
    except Image.DecompressionBombError as exc:
        logger.warning("Rejected oversized uploaded image: %s", exc)
        raise ImageDecodeError("图像像素数超过限制") from exc
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to read uploaded image: %s", exc)
        raise ImageDecodeError("无法读取图像") from exc


def _decode_base64_image(image_data: str) -> np.ndarray:
    if image_data.startswith("data:image"):
        parts = image_data.split(",", 1)
        if len(parts) != 2:
            raise ImageDecodeError("无法解析图像数据")
        image_data = parts[1]

    if not image_data:
        raise ImageDecodeError("无法解析图像数据")

    try:
        image_bytes = base64.b64decode(image_data, validate=True)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to decode base64 payload: %s", exc)
        raise ImageDecodeError("无法解析图像数据") from exc

    if not image_bytes:
        raise ImageDecodeError("无法解析图像数据")

    # Inspect image header dimensions before full pixel decompression to block
    # decompression bombs without allocating the decoded bitmap.
    try:
        with Image.open(io.BytesIO(image_bytes)) as pil_image:
            width, height = pil_image.size
            _validate_image_dimensions(width, height)
    except ImageDecodeError:
        raise
    except Image.DecompressionBombError as exc:
        logger.warning("Rejected oversized base64 image: %s", exc)
        raise ImageDecodeError("图像像素数超过限制") from exc
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to inspect base64 image header: %s", exc)
        raise ImageDecodeError("无法解析图像数据") from exc

    try:
        np_array = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(np_array, cv2.IMREAD_COLOR)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to decode base64 image with OpenCV: %s", exc)
        raise ImageDecodeError("无法解析图像数据") from exc
    if image is None:
        raise ImageDecodeError("无法解析图像数据")
    _validate_image_dimensions(image.shape[1], image.shape[0])
    return image


def _enforce_upload_size(size: int, max_bytes: Optional[int] = None) -> None:
    limit = MAX_UPLOAD_BYTES if max_bytes is None else max_bytes
    if size > limit:
        raise HTTPException(
            status_code=413,
            detail=f"文件大小超过限制: {size} 字节 (最大 {limit} 字节)",
        )


def _enforce_base64_payload_size(image_data: str) -> None:
    limit = MAX_BASE64_PAYLOAD_BYTES
    try:
        if len(image_data) > limit:
            raise HTTPException(
                status_code=413,
                detail=f"Base64 图像载荷超过限制 (最大 {limit} 字节)",
            )
        size = len(image_data.encode("utf-8"))
    except HTTPException:
        raise
    except (AttributeError, UnicodeEncodeError) as exc:
        raise HTTPException(status_code=400, detail="无法解析Base64图像") from exc
    if size > limit:
        raise HTTPException(
            status_code=413,
            detail=f"Base64 图像载荷超过限制 (最大 {limit} 字节)",
        )


async def _read_upload_bounded(
    upload: UploadFile,
    max_bytes: Optional[int] = None,
) -> bytes:
    """Read an uploaded file in bounded chunks, aborting at ``max_bytes + 1``."""
    limit = MAX_UPLOAD_BYTES if max_bytes is None else max_bytes
    declared_size = getattr(upload, "size", None)
    if isinstance(declared_size, int) and declared_size > limit:
        _enforce_upload_size(declared_size, limit)

    chunks: List[bytes] = []
    total = 0
    while True:
        remaining = limit + 1 - total
        to_read = min(UPLOAD_READ_CHUNK_BYTES, remaining)
        chunk = await upload.read(to_read)
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            _enforce_upload_size(total, limit)
        chunks.append(chunk)
    return b"".join(chunks)


async def _run_detection(api, frame: np.ndarray) -> dict:
    semaphore = _get_inference_semaphore()
    async with semaphore:
        return await run_in_threadpool(lambda: api.detect_image(frame, return_annotated=False))


async def _run_detection_bytes(api, contents: bytes) -> dict:
    """Decode uploaded image bytes + infer under the *same* concurrency slot.

    Keeping ``_open_image`` inside the inference semaphore bounds peak memory
    and CPU from concurrent multipart uploads, matching ``_run_detection_encoded``.
    """
    semaphore = _get_inference_semaphore()
    async with semaphore:
        frame = await run_in_threadpool(_open_image, contents)
        return await run_in_threadpool(lambda: api.detect_image(frame, return_annotated=False))


async def _run_detection_encoded(api, payload: str) -> tuple[dict, np.ndarray]:
    """Decode + infer one base64 frame under the *same* concurrency slot.

    Decoding 20 large JPEGs in parallel consumes just as much CPU as inference;
    letting that bypass the semaphore still buries the event loop under the
    20-client storm. One slot therefore owns decode through postprocess.
    """
    semaphore = _get_inference_semaphore()
    async with semaphore:
        frame = await run_in_threadpool(_decode_base64_image, payload)
        result = await run_in_threadpool(lambda: api.detect_image(frame, return_annotated=False))
        return result, frame


@app.get("/")
async def index():
    return {
        "service": "mask-detection-backend",
        "status": "running",
        "docs": "/docs",
        "health": "/api/health",
    }


@app.get("/api/health")
async def health_check():
    api = await _get_ready_api()
    model_loaded = False
    if api is not None:
        loader = getattr(api, "model_loader", None)
        if loader is not None:
            try:
                model_loaded = bool(loader.is_loaded())
            except Exception as exc:  # noqa: BLE001
                logger.error("Failed to check model load state: %s", exc)
                model_loaded = False
    payload = {
        "status": "healthy" if model_loaded else "unhealthy",
        "timestamp": datetime.now().isoformat(),
        "model_loaded": model_loaded,
    }
    return JSONResponse(status_code=200 if model_loaded else 503, content=payload)


@app.post("/api/detect")
async def detect_mask(image: UploadFile = File(...)):
    if not image.filename:
        raise HTTPException(status_code=400, detail="没有选择文件")
    contents = await _read_upload_bounded(image, MAX_UPLOAD_BYTES)
    if not contents:
        raise HTTPException(status_code=400, detail="上传的文件为空")

    api = await _get_ready_api()
    if api is None:
        raise HTTPException(status_code=503, detail="检测服务尚未初始化")

    try:
        # Image decode + inference share one semaphore slot to bound memory/CPU.
        result = await _run_detection_bytes(api, contents)
    except ImageDecodeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    _raise_for_failed_detection(result)
    if "inference_time" in result:
        result["processing_time"] = result["inference_time"]
    return result


@app.post("/api/detect_base64")
async def detect_mask_base64(payload: Base64ImagePayload):
    _enforce_base64_payload_size(payload.image)
    api = await _get_ready_api()
    if api is None:
        raise HTTPException(status_code=503, detail="检测服务尚未初始化")

    try:
        # Base64 decode + image decode + inference share one semaphore slot.
        result, _frame = await _run_detection_encoded(api, payload.image)
    except ImageDecodeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _raise_for_failed_detection(result)
    if "inference_time" in result:
        result["processing_time"] = result["inference_time"]
    return result


@app.post("/api/batch_detect")
async def batch_detect(images: List[UploadFile] = File(...)):
    if not images:
        raise HTTPException(status_code=400, detail="没有上传图像文件")
    if len(images) > MAX_BATCH_FILES:
        raise HTTPException(
            status_code=413,
            detail=f"批量上传文件数量超过限制 (最大 {MAX_BATCH_FILES} 个)",
        )

    api = await _get_ready_api()
    if api is None:
        raise HTTPException(status_code=503, detail="检测服务尚未初始化")

    results = []
    for idx, upload in enumerate(images):
        if not upload.filename:
            continue
        try:
            contents = await _read_upload_bounded(upload, MAX_UPLOAD_BYTES)
            detection_result = await _run_detection_bytes(api, contents)
            _raise_for_failed_detection(detection_result)
            if "inference_time" in detection_result:
                detection_result["processing_time"] = detection_result["inference_time"]
            detection_result["filename"] = upload.filename
            detection_result["index"] = idx
            results.append(detection_result)
        except HTTPException:
            # Request-level errors (413/500/503) must not be downgraded to a
            # per-file error entry.
            raise
        except ImageDecodeError as exc:
            logger.warning("处理文件 %s 时图像解析失败: %s", upload.filename, exc)
            results.append(
                {
                    "filename": upload.filename,
                    "index": idx,
                    "error": str(exc),
                }
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("处理文件 %s 时发生错误: %s", upload.filename, exc)
            results.append(
                {
                    "filename": upload.filename,
                    "index": idx,
                    "error": "图像处理失败",
                }
            )

    return {
        "total_images": len(images),
        "processed_images": len(results),
        "results": results,
    }


@app.get("/api/model/info")
async def model_info():
    api = await _get_ready_api()
    if api is None:
        raise HTTPException(status_code=503, detail="检测服务尚未初始化")
    try:
        raw_info = api.model_loader.get_model_info()
    except Exception as exc:  # noqa: BLE001
        logger.error("获取模型信息时发生错误: %s", exc)
        raise HTTPException(status_code=500, detail="获取模型信息失败") from exc
    if isinstance(raw_info, dict):
        sanitized = dict(raw_info)
        model_path = sanitized.get("model_path")
        if isinstance(model_path, str) and model_path:
            sanitized["model_path"] = _sanitize_model_path(model_path)
        return sanitized
    return raw_info


def _ws_client_connected(websocket: WebSocket) -> bool:
    return websocket.client_state != WebSocketState.DISCONNECTED


async def _safe_ws_send(websocket: WebSocket, payload: dict) -> bool:
    """Send JSON over a WebSocket without leaking disconnect races.

    Returns False when the client is already gone (or the send failed); the
    caller should then stop its loop instead of raising a Task exception.
    """
    if not _ws_client_connected(websocket):
        return False
    try:
        await websocket.send_text(json.dumps(payload, ensure_ascii=False))
        return True
    except (RuntimeError, WebSocketDisconnect) as exc:
        logger.info("WebSocket send skipped after disconnect: %s", exc)
        return False
    except Exception as exc:  # noqa: BLE001 - never crash the connection task
        logger.warning("WebSocket send failed: %s", exc)
        return False


async def _safe_ws_close(websocket: WebSocket, code: int = 1000) -> None:
    """Close a WebSocket once, tolerating an already-disconnected client."""
    if not _ws_client_connected(websocket):
        return
    # Starlette keeps client_state=CONNECTED after a server-initiated close and
    # only flips application_state, so avoid a guaranteed RuntimeError on the
    # second close attempt.
    if getattr(websocket, "application_state", WebSocketState.CONNECTED) == WebSocketState.DISCONNECTED:
        return
    try:
        await websocket.close(code=code)
    except RuntimeError as exc:
        logger.info("WebSocket close skipped after disconnect: %s", exc)
    except Exception as exc:  # noqa: BLE001
        logger.warning("WebSocket close failed: %s", exc)


@app.websocket("/ws")
async def websocket_inference(websocket: WebSocket):
    global _active_ws_connections

    ws_headers = getattr(websocket, "headers", None)
    origin = _get_mapping_value_ci(ws_headers, "origin")
    if not _is_allowed_ws_origin(origin):
        logger.warning("Rejected WebSocket connection from disallowed Origin: %r", origin)
        await _safe_ws_close(websocket, code=1008)
        return

    expected_key = _get_configured_api_key()
    if expected_key:
        provided_key = _extract_ws_api_key(websocket)
        if not _is_authorized_api_key(provided_key, expected_key):
            logger.warning("Rejected unauthorized WebSocket connection")
            await _safe_ws_close(websocket, code=1008)
            return

    with _ws_connections_lock:
        if _active_ws_connections >= MAX_WS_CONNECTIONS:
            slot_acquired = False
        else:
            _active_ws_connections += 1
            slot_acquired = True

    if not slot_acquired:
        logger.warning(
            "Rejected WebSocket connection: max concurrent connections (%d) reached",
            MAX_WS_CONNECTIONS,
        )
        await _safe_ws_close(websocket, code=1013)
        return

    try:
        await websocket.accept()
        logger.info("WebSocket client connected")
        api = await _get_ready_api()
        if api is None:
            await _safe_ws_send(websocket, {
                "type": "error",
                "error": "Detection API initialisation failed",
            })
            await _safe_ws_close(websocket, code=1011)
            return

        receive_fn = getattr(websocket, "receive", None)
        while True:
            try:
                if callable(receive_fn):
                    receive_coro = receive_fn()
                else:
                    receive_coro = websocket.receive_text()

                if WS_IDLE_TIMEOUT_SECONDS > 0:
                    received = await asyncio.wait_for(
                        receive_coro, timeout=WS_IDLE_TIMEOUT_SECONDS
                    )
                else:
                    received = await receive_coro
            except asyncio.TimeoutError:
                logger.info(
                    "WebSocket idle timeout (%ss) reached, closing connection",
                    WS_IDLE_TIMEOUT_SECONDS,
                )
                await _safe_ws_close(websocket, code=1000)
                break
            except WebSocketDisconnect:
                logger.info("WebSocket client disconnected")
                break
            except RuntimeError as exc:
                # Starlette raises RuntimeError when receive() is called after
                # the disconnect message has already been consumed.
                logger.info("WebSocket receive skipped after disconnect: %s", exc)
                break

            if callable(receive_fn):
                if not isinstance(received, dict):
                    await _safe_ws_send(
                        websocket, {"type": "error", "error": "UNSUPPORTED_FRAME"}
                    )
                    await _safe_ws_close(websocket, code=1003)
                    break
                if received.get("type") == "websocket.disconnect":
                    logger.info("WebSocket client disconnected")
                    break
                if received.get("bytes") is not None and received.get("text") is None:
                    logger.warning("WebSocket received unsupported binary frame")
                    await _safe_ws_send(
                        websocket, {"type": "error", "error": "UNSUPPORTED_FRAME"}
                    )
                    await _safe_ws_close(websocket, code=1003)
                    break
                raw_message = received.get("text")
                if not isinstance(raw_message, str):
                    await _safe_ws_send(
                        websocket, {"type": "error", "error": "UNSUPPORTED_FRAME"}
                    )
                    await _safe_ws_close(websocket, code=1003)
                    break
            else:
                raw_message = received

            if _ws_message_too_large(raw_message):
                logger.warning("WebSocket message exceeds %d bytes", MAX_WS_MESSAGE_BYTES)
                await _safe_ws_send(websocket, {"type": "error", "error": "PAYLOAD_TOO_LARGE"})
                await _safe_ws_close(websocket, code=1009)
                break

            try:
                message = json.loads(raw_message)
            except json.JSONDecodeError:
                if not await _safe_ws_send(websocket, {"type": "error", "error": "INVALID_JSON"}):
                    break
                continue

            if not isinstance(message, dict):
                if not await _safe_ws_send(websocket, {"type": "error", "error": "UNSUPPORTED_MESSAGE"}):
                    break
                continue

            msg_type = message.get("type")
            if msg_type == "ping":
                if not await _safe_ws_send(websocket, {
                    "type": "pong",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }):
                    break
                continue
            if msg_type != "frame":
                if not await _safe_ws_send(websocket, {"type": "error", "error": "UNSUPPORTED_MESSAGE"}):
                    break
                continue

            frame_payload = message.get("payload")
            if not frame_payload or not isinstance(frame_payload, str):
                if not await _safe_ws_send(websocket, {"type": "error", "error": "EMPTY_PAYLOAD"}):
                    break
                continue

            start = time.perf_counter()
            try:
                # Decode and inference both run in the threadpool under one
                # semaphore slot; neither may block the event loop.
                result, frame = await _run_detection_encoded(api, frame_payload)
            except ImageDecodeError as exc:
                logger.warning("WebSocket invalid image payload: %s", exc)
                if not await _safe_ws_send(
                    websocket, {"type": "error", "error": "INVALID_IMAGE"}
                ):
                    break
                continue
            except Exception as exc:  # noqa: BLE001
                logger.exception("WebSocket detection failed: %s", exc)
                if not await _safe_ws_send(
                    websocket, {"type": "error", "error": "DETECTION_FAILED"}
                ):
                    break
                continue

            if not isinstance(result, dict) or not result.get("success", True):
                raw_error = (
                    str(result.get("error") or "")
                    if isinstance(result, dict)
                    else "invalid result"
                )
                logger.error(
                    "WebSocket detection returned unsuccessful result: %s",
                    raw_error or "unknown error",
                )
                error_code = (
                    "MODEL_NOT_LOADED"
                    if raw_error == "Model not loaded"
                    else "DETECTION_FAILED"
                )
                if not await _safe_ws_send(
                    websocket,
                    {
                        "type": "error",
                        "error": error_code,
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    },
                ):
                    break
                continue

            inference_time = result.get("inference_time", time.perf_counter() - start)
            detections = result.get("detections", [])
            detection_count = result.get("detection_count", len(detections))
            image_shape = result.get("image_shape") or frame.shape
            response = {
                "type": "result",
                "success": result.get("success", True),
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "detections": detections,
                "detection_count": detection_count,
                "inference_time": inference_time,
                "fps": (1.0 / inference_time) if inference_time else None,
                # The mini-program overlay needs H, W (C optional) to scale boxes.
                "image_shape": list(image_shape),
            }
            response.pop("annotated_image", None)
            if not await _safe_ws_send(websocket, response):
                break
    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected")
    except Exception as exc:  # noqa: BLE001
        logger.error("WebSocket main loop error: %s", exc)
        await _safe_ws_close(websocket, code=1011)
    finally:
        with _ws_connections_lock:
            _active_ws_connections = max(0, _active_ws_connections - 1)
        # No-op for clients that already disconnected; closes cleanly otherwise.
        await _safe_ws_close(websocket)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.app:app", host="0.0.0.0", port=5000, reload=True)
