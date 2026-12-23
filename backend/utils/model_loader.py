"""
Universal model loader
Priority: YOLOv11 (Ultralytics)
"""

from __future__ import annotations

import ast
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

try:  # Phase 5: the inference-only image must import without torch installed.
    import torch
except ImportError:  # pragma: no cover - exercised by the inference-only smoke
    torch = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

SUPPORTED_MODEL_TYPES = ("yolov11",)
DEFAULT_PREDICT_CONF = 0.5
DEFAULT_PREDICT_IOU = 0.45
DEFAULT_PREDICT_MAX_DET = 300
DEFAULT_IMAGE_SIZE = 640
DEFAULT_ONNX_MODEL_RELATIVE_PATH = Path("artifacts") / "edge_v2" / "yolo11n_mask_fp32_sim.onnx"
MODEL_PATH_ENV = "MASK_MODEL_PATH"


def _get_onnx_available_providers() -> List[str]:
    """Safely query ONNX Runtime execution providers without requiring torch."""
    try:
        import onnxruntime as ort

        return list(ort.get_available_providers())
    except Exception:  # noqa: BLE001 - optional runtime or driver probe failure
        return []


class _PseudoDevice:
    """Minimal stand-in for ``torch.device`` when torch is absent.

    Only the tiny surface the loader/detection code touches is implemented, so
    the ONNX path keeps working in the slim cloud image without pulling PyTorch.
    """

    def __init__(self, device_type: str = "cpu", index: Optional[int] = None) -> None:
        self.type = device_type
        self.index = index

    def __str__(self) -> str:
        if self.index is not None:
            return f"{self.type}:{self.index}"
        return self.type

    def __repr__(self) -> str:
        return str(self)

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, _PseudoDevice)
            and self.type == other.type
            and self.index == other.index
        )



@dataclass
class PredictConfig:
    """Configuration used when running inference."""

    conf: float = DEFAULT_PREDICT_CONF
    iou: float = DEFAULT_PREDICT_IOU
    max_det: int = DEFAULT_PREDICT_MAX_DET
    imgsz: int = DEFAULT_IMAGE_SIZE

    def update(self, **kwargs: Any) -> None:
        for key, value in kwargs.items():
            if hasattr(self, key) and value is not None:
                setattr(self, key, value)


class ModelLoader:
    """Generic loader that supports YOLOv11 models."""
    def __init__(
        self,
        model_path: Optional[str] = None,
        device: Optional[str] = None,
        model_type: str = "auto",
    ) -> None:
        self.project_root = Path(__file__).resolve().parents[2]
        # Kept as an attribute for compatibility; the Phase 8 default lives in
        # artifacts/edge_v2 and is never auto-discovered from legacy weights.
        self.weights_dir = self.project_root / "weights"

        self.device = self._resolve_device(device)
        self.predict_config = PredictConfig()

        self.model_path = model_path or self._get_default_model_path()
        self.model_type = "yolov11" # Default to yolov11/onnx

        self.model: Any = None
        self.ort_session: Any = None
        self.model_info: Dict[str, Any] = {}
        self._loaded = False

        logger.info("ModelLoader initialised")
        logger.info("  model_path: %s", self.model_path)
        logger.info("  device: %s", self.device)

    def _resolve_device(self, device: Optional[str]) -> torch.device:
        if torch is None:
            requested = device.strip().lower() if isinstance(device, str) else None
            if requested == "cpu":
                logger.info("torch is not installed; using explicit CPU pseudo-device")
                return _PseudoDevice("cpu")  # type: ignore[return-value]

            available_providers = _get_onnx_available_providers()
            ort_cuda = "CUDAExecutionProvider" in available_providers

            if device is None or requested in ("", "auto"):
                if ort_cuda:
                    logger.info(
                        "torch is not installed; ONNX Runtime CUDAExecutionProvider available, using cuda:0"
                    )
                    return _PseudoDevice("cuda", 0)  # type: ignore[return-value]
                logger.info("torch is not installed; using CPU pseudo-device (ONNX-only inference)")
                return _PseudoDevice("cpu")  # type: ignore[return-value]

            if requested == "cuda" or (requested is not None and requested.startswith("cuda:")):
                index = 0
                if ":" in requested:
                    raw_index = requested.split(":", 1)[1]
                    try:
                        index = int(raw_index)
                        if index < 0:
                            raise ValueError("negative device index")
                    except ValueError:
                        logger.warning("Invalid device %s, falling back to CPU", device)
                        return _PseudoDevice("cpu")  # type: ignore[return-value]
                if ort_cuda:
                    logger.info(
                        "torch is not installed; ONNX Runtime CUDAExecutionProvider available, using cuda:%d",
                        index,
                    )
                    return _PseudoDevice("cuda", index)  # type: ignore[return-value]
                logger.warning(
                    "CUDA requested (%s) but ONNX Runtime CUDAExecutionProvider is unavailable; falling back to CPU",
                    device,
                )
                return _PseudoDevice("cpu")  # type: ignore[return-value]

            logger.warning("Unsupported device %s without torch; falling back to CPU", device)
            return _PseudoDevice("cpu")  # type: ignore[return-value]
        if device is None or device == "auto":
            if torch.cuda.is_available():
                logger.info("CUDA available, using GPU")
                return torch.device("cuda:0")
            logger.info("CUDA not available, using CPU")
            return torch.device("cpu")

        try:
            return torch.device(device)
        except (TypeError, RuntimeError) as exc:  # noqa: BLE001
            logger.warning("Invalid device %s, falling back to CPU (%s)", device, exc)
            return torch.device("cpu")

    def _get_default_model_path(self) -> str:
        """Resolve the deployed v2 ONNX model, with MASK_MODEL_PATH override."""

        override = os.environ.get(MODEL_PATH_ENV, "").strip()
        if override:
            override_path = Path(override).expanduser()
            if not override_path.is_absolute():
                override_path = (self.project_root / override_path).resolve()
            logger.info("Using %s override: %s", MODEL_PATH_ENV, override_path)
            return str(override_path)

        default_path = (self.project_root / DEFAULT_ONNX_MODEL_RELATIVE_PATH).resolve()
        return str(default_path)

    @staticmethod
    def _parse_onnx_class_names(session: Any) -> Dict[int, str]:
        """Read the Ultralytics ``names`` metadata; never invent defaults here."""

        metadata = session.get_modelmeta().custom_metadata_map or {}
        raw_names = metadata.get("names")
        if not raw_names:
            raise RuntimeError(
                "ONNX metadata is missing required 'names'; refusing to guess class names"
            )
        try:
            parsed = ast.literal_eval(raw_names) if isinstance(raw_names, str) else raw_names
        except (ValueError, SyntaxError) as exc:
            raise RuntimeError(f"ONNX metadata 'names' is not parseable: {raw_names!r}") from exc
        if isinstance(parsed, dict):
            names = {int(key): str(value) for key, value in parsed.items()}
        elif isinstance(parsed, (list, tuple)):
            names = {index: str(value) for index, value in enumerate(parsed)}
        else:
            raise RuntimeError(f"ONNX metadata 'names' has unsupported type: {type(parsed).__name__}")
        if not names or sorted(names) != list(range(len(names))):
            raise RuntimeError(f"ONNX metadata 'names' has invalid class indices: {names!r}")
        return names

    def load_model(self, model_path: Optional[str] = None) -> bool:
        if self._loaded and not model_path:
            logger.info("Model already loaded, skipping reload.")
            return True
            
        if model_path:
            self.model_path = model_path
            
        logger.info("Loading model: %s", self.model_path)

        model_file = Path(self.model_path)
        if not model_file.is_file():
            message = (
                f"Model file not found: {model_file}. "
                f"Set {MODEL_PATH_ENV} to an existing model or restore the Phase 8 v2 ONNX artifact; "
                "automatic fallback to yolo11n.pt is disabled."
            )
            logger.error(message)
            raise FileNotFoundError(message)

        if model_file.suffix.lower() == ".onnx":
            return self._load_onnx_model()
        return self._load_pt_model()

    def _load_onnx_model(self) -> bool:
        try:
            import onnxruntime as ort
            logger.info("Loading ONNX model via onnxruntime...")

            available_providers = _get_onnx_available_providers()
            if self.device.type == "cuda" and "CUDAExecutionProvider" in available_providers:
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            else:
                providers = ["CPUExecutionProvider"]

            self.ort_session = ort.InferenceSession(self.model_path, providers=providers)
            get_providers = getattr(self.ort_session, "get_providers", None)
            active_providers = (
                list(get_providers()) if callable(get_providers) else list(providers)
            )
            self.model_type = "onnx"
            names = self._parse_onnx_class_names(self.ort_session)

            # Basic info
            inputs = self.ort_session.get_inputs()
            input_shape = inputs[0].shape
            self.model_info = {
                "model_path": self.model_path,
                "model_type": "ONNX",
                "device": str(self.device),
                "providers": active_providers,
                "input_shape": input_shape,
                "class_names": names,
                "num_classes": len(names),
            }

            self._loaded = True
            logger.info(f"ONNX model loaded: {self.model_path}")
            print(f"ONNX model class names (metadata.names): {names}", flush=True)
            return True
        except Exception as e:
            logger.error(f"ONNX load failed: {e}")
            raise

    def _load_pt_model(self) -> bool:
        if torch is None:
            logger.error(
                "torch is not installed; PyTorch/Ultralytics weights cannot be loaded. "
                "Use an .onnx weight with requirements-inference.txt, or install "
                "requirements-train.txt."
            )
            return False
        try:
            from ultralytics import YOLO
        except ImportError:
            logger.error("ultralytics is not installed. Please run: pip install ultralytics")
            return False

        self.model = YOLO(self.model_path)
        try:
            self.model.to(self.device)
        except Exception as exc:
            logger.warning("Could not move model to target device, keeping default (%s)", exc)

        names = getattr(self.model, "names", {0: "R_mask", 1: "W_mask", 2: "N_mask"})
        
        self.model_info = {
            "model_path": self.model_path,
            "model_type": "YOLOv11",
            "device": str(self.device),
            "class_names": names,
            "num_classes": len(names),
        }

        self._loaded = True
        logger.info("YOLOv11 model loaded successfully")
        return True

    def is_loaded(self) -> bool:
        if self.model_type == "onnx":
            return self._loaded and self.ort_session is not None
        return self._loaded and self.model is not None

    def get_model(self) -> Any:
        if not self.is_loaded():
            logger.warning("Model is not loaded")
            return None
        if self.model_type == "onnx":
            return self.ort_session
        return self.model

    def get_model_info(self) -> Dict[str, Any]:
        return self.model_info.copy()

    def get_device_info(self) -> Dict[str, Any]:
        onnx_providers = _get_onnx_available_providers()
        torch_cuda = bool(torch is not None and torch.cuda.is_available())
        ort_cuda = "CUDAExecutionProvider" in onnx_providers
        cuda_available = bool(torch_cuda or ort_cuda)
        info: Dict[str, Any] = {
            "device": str(self.device),
            "device_type": self.device.type,
            "cuda_available": cuda_available,
            "onnx_providers": onnx_providers,
        }

        if torch_cuda and self.device.type == "cuda":
            index = self.device.index or 0
            info.update(
                {
                    "gpu_name": torch.cuda.get_device_name(index),
                    "gpu_memory_total": torch.cuda.get_device_properties(index).total_memory,
                    "gpu_memory_allocated": torch.cuda.memory_allocated(index),
                    "gpu_memory_reserved": torch.cuda.memory_reserved(index),
                }
            )
        return info

    def set_confidence_threshold(self, conf: float) -> None:
        self.predict_config.conf = conf

    def set_iou_threshold(self, iou: float) -> None:
        self.predict_config.iou = iou

    def set_max_detections(self, max_det: int) -> None:
        self.predict_config.max_det = max_det

    def set_image_size(self, imgsz: int) -> None:
        self.predict_config.imgsz = imgsz

    def unload_model(self) -> None:
        """Release the loaded backend and free its memory.

        Safe to call repeatedly and safe when nothing is loaded: the detection
        API's ``cleanup()`` calls this unconditionally at shutdown.
        """
        if not self._loaded and self.model is None and self.ort_session is None:
            logger.info("No model loaded, nothing to unload")
            return

        logger.info("Unloading model: %s (%s)", self.model_path, self.model_type)
        try:
            # Drop references first so the GC can reclaim the buffers.
            self.ort_session = None
            self.model = None
            self.model_info = {}
            if torch is not None and torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception as exc:  # noqa: BLE001 - cache flush is best effort
                    logger.warning("torch.cuda.empty_cache() failed: %s", exc)
        finally:
            self._loaded = False
        logger.info("Model unloaded")
