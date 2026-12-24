"""
Mask detection API built around YOLOv11 as the primary model.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from backend.utils.model_loader import ModelLoader

logger = logging.getLogger(__name__)

DEFAULT_IMAGE_SIZE = 640
DEFAULT_CONFIDENCE = 0.5
DEFAULT_IOU = 0.45
DEFAULT_MAX_DETECTIONS = 300


class MaskDetectionAPI:
    """High level detection API that wraps the model loader."""

    def __init__(self, model_path: Optional[str] = None, device: Optional[str] = None):
        self.model_loader = ModelLoader(model_path=model_path, device=device)

        self.conf_threshold = DEFAULT_CONFIDENCE
        self.iou_threshold = DEFAULT_IOU
        self.max_detections = DEFAULT_MAX_DETECTIONS
        self.img_size = DEFAULT_IMAGE_SIZE

        self.class_names: Dict[int, str] = {
            0: "R_mask",  # 正确佩戴
            1: "W_mask",  # 佩戴不规范
            2: "N_mask",  # 未佩戴
        }
        
        self.colors = {
            "R_mask": (94, 197, 34),   # BGR for #22c55e green
            "W_mask": (11, 158, 245),  # BGR for #f59e0b amber
            "N_mask": (68, 68, 239),   # BGR for #ef4444 red
        }

        # Guards detection_stats: inference runs on threadpool workers, so the
        # read-modify-write counters below must not interleave.
        self._stats_lock = threading.Lock()
        # ONNX Runtime's CUDA execution provider is not re-entrant across
        # threads for one session (concurrent run() calls produced CUDA 700
        # illegal-memory-access failures under the 20-client storm). The
        # asyncio semaphore still bounds the queue; this lock serialises the
        # actual session.run()/predict() call.
        self._inference_lock = threading.Lock()

        self.detection_stats = {
            "total_detections": 0,
            "total_inference_time": 0.0,
            "average_inference_time": 0.0,
        }

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------
    def initialize(self) -> bool:
        try:
            if not self.model_loader.load_model():
                logger.error("Failed to load model")
                return False

            # Sync detection parameters to loader
            self.model_loader.set_confidence_threshold(self.conf_threshold)
            self.model_loader.set_iou_threshold(self.iou_threshold)
            self.model_loader.set_max_detections(self.max_detections)
            self.model_loader.set_image_size(self.img_size)

            info = self.model_loader.get_model_info()
            names = info.get("class_names")
            if isinstance(names, dict):
                self.class_names = {int(k): v for k, v in names.items()}
            elif isinstance(names, (list, tuple)):
                self.class_names = {idx: name for idx, name in enumerate(names)}

            logger.info("Loaded model classes: %s", list(self.class_names.values())[:10])
            logger.info("Detection API initialised using %s", info.get("model_type", "unknown model"))
            return True
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to initialise detection API: %s", exc)
            return False

    # ------------------------------------------------------------------
    # Detection entry points
    # ------------------------------------------------------------------
    def detect_image(self, image: np.ndarray, return_annotated: bool = True) -> Dict[str, Any]:
        if not self.model_loader.is_loaded():
            logger.error("Model is not loaded")
            return self._create_error_result("Model not loaded")

        start_time = time.time()
        try:
            with self._inference_lock:
                result = self._detect_with_yolov11(image, return_annotated)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Detection failed: %s", exc)
            return self._create_error_result(f"Detection failed: {exc}")

        inference_time = time.time() - start_time
        result["inference_time"] = inference_time
        self._update_stats(inference_time)

        logger.info(
            "Detection finished: %d objects, %.2f ms",
            result.get("detection_count", 0),
            inference_time * 1000,
        )
        # print("[DEBUG] 推理结果:", result)
        return result

    def detect_batch(self, images: List[np.ndarray], return_annotated: bool = True) -> List[Dict[str, Any]]:
        results = []
        for index, image in enumerate(images):
            logger.info("Processing image %d/%d", index + 1, len(images))
            results.append(self.detect_image(image, return_annotated=return_annotated))
        return results

    # ------------------------------------------------------------------
    # YOLOv11 path
    # ------------------------------------------------------------------
    def _detect_with_yolov11(self, image: np.ndarray, return_annotated: bool) -> Dict[str, Any]:
        # Always defined, even when the ONNX branch does not annotate.
        annotated_image: Optional[np.ndarray] = None

        # 1. ONNX 推理分支
        if self.model_loader.model_type == "onnx":
            ort_session = self.model_loader.ort_session
            input_name = ort_session.get_inputs()[0].name
            
            # 图像预处理：固定 640x640 letterbox（pad=114），与
            # artifacts/golden_v2/expected.json 的 preprocess.notes / edge_common.py 一致。
            img_h, img_w = image.shape[:2]
            if img_h <= 0 or img_w <= 0:
                raise ValueError(f"invalid image shape: {image.shape}")
            size = int(self.img_size)
            ratio = min(size / img_w, size / img_h)
            new_w = int(round(img_w * ratio))
            new_h = int(round(img_h * ratio))
            resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            left = int(round((size - new_w) / 2 - 0.1))
            top = int(round((size - new_h) / 2 - 0.1))
            canvas = np.full((size, size, 3), 114, dtype=np.uint8)
            canvas[top : top + new_h, left : left + new_w] = resized
            img = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
            img = img.astype(np.float32) / 255.0
            img = np.ascontiguousarray(np.expand_dims(np.transpose(img, (2, 0, 1)), axis=0))
            
            # 执行推理
            outputs = ort_session.run(None, {input_name: img})
            raw = self._validate_onnx_outputs(outputs)
            
            # 2. 后处理 (Decoding & NMS)
            # 输出形状通常是 (1, 4+nc, 8400) -> 需要转置为 (1, 8400, 4+nc)
            pred = np.transpose(raw, (0, 2, 1))
            data = pred[0] # 取第一个 batch, 形状 (8400, 7) [cx, cy, w, h, score_cls1, score_cls2, score_cls3]
            
            boxes: List[List[float]] = []
            confidences: List[float] = []
            class_ids: List[int] = []
            
            # 提取数据
            # data[:, 0:4] 是坐标
            # data[:, 4:] 是类别概率
            scores = data[:, 4:]
            # 获取每个框的最大类别分数和索引
            max_scores = np.max(scores, axis=1)
            argmax_indices = np.argmax(scores, axis=1)
            
            # 过滤低置信度
            mask = max_scores > self.conf_threshold
            filtered_boxes = data[mask, 0:4]
            filtered_scores = max_scores[mask]
            filtered_classes = argmax_indices[mask]
            
            # 转换坐标 & 收集用于 NMS 的数据
            if img_w > 0 and img_h > 0:
                for i in range(len(filtered_boxes)):
                    cx, cy, w, h = (float(value) for value in filtered_boxes[i])

                    # letterbox 逆变换：先减去贴图原点，再除以统一缩放比 r。
                    x1 = ((cx - w / 2.0) - left) / ratio
                    y1 = ((cy - h / 2.0) - top) / ratio
                    x2 = ((cx + w / 2.0) - left) / ratio
                    y2 = ((cy + h / 2.0) - top) / ratio

                    # 裁剪到原图范围内，完全越界的框在裁剪后会退化并被丢弃
                    x1 = min(max(x1, 0.0), float(img_w))
                    y1 = min(max(y1, 0.0), float(img_h))
                    x2 = min(max(x2, 0.0), float(img_w))
                    y2 = min(max(y2, 0.0), float(img_h))

                    box_w = x2 - x1
                    box_h = y2 - y1
                    if box_w <= 0.0 or box_h <= 0.0:
                        continue

                    boxes.append([x1, y1, box_w, box_h])
                    confidences.append(float(filtered_scores[i]))
                    class_ids.append(int(filtered_classes[i]))

            # 执行 NMS (非极大值抑制)
            if boxes:
                indices = cv2.dnn.NMSBoxes(boxes, confidences, self.conf_threshold, self.iou_threshold)
            else:
                indices = []

            detections: List[Dict[str, Any]] = []
            max_detections = max(0, int(self.max_detections or 0))
            if len(indices) > 0:
                # max_detections is applied after NMS, as in the PyTorch path.
                for i in indices.flatten()[:max_detections]:
                    xf, yf, wf, hf = (float(value) for value in boxes[int(i)])

                    # Final integer box, re-clipped: 0 <= x1 < x2 <= W (same for y).
                    x1 = max(0, min(img_w - 1, int(np.floor(xf))))
                    y1 = max(0, min(img_h - 1, int(np.floor(yf))))
                    x2 = max(0, min(img_w, int(np.ceil(xf + wf))))
                    y2 = max(0, min(img_h, int(np.ceil(yf + hf))))
                    if x2 <= x1 or y2 <= y1:
                        continue

                    class_id = class_ids[int(i)]
                    conf = confidences[int(i)]
                    class_name = self.class_names.get(class_id, f"class_{class_id}")
                    
                    detections.append({
                        "bbox": [x1, y1, x2, y2], # 转为 [x1, y1, x2, y2]
                        "confidence": conf,
                        "class_id": class_id,
                        "class_name": class_name,
                        "center": [x1 + (x2 - x1) // 2, y1 + (y2 - y1) // 2],
                        "area": (x2 - x1) * (y2 - y1),
                    })

            if return_annotated:
                annotated_image = self._annotate_image(image.copy(), detections)
                
            return {
                "success": True,
                "detections": detections,
                "image_shape": image.shape,
                "detection_count": len(detections),
                "annotated_image": annotated_image if return_annotated else None,
            }

        # PyTorch/Ultralytics 分支
        model = self.model_loader.get_model()
        device_arg = str(self.model_loader.device)
        half_precision = self.model_loader.device.type == "cuda"

        results = model.predict(
            source=image,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            max_det=self.max_detections,
            imgsz=self.img_size,
            device=device_arg,
            half=half_precision,
            verbose=False,
        )
        
        detections: List[Dict[str, Any]] = []

        if results:
            result = results[0]
            names = result.names if hasattr(result, "names") else self.class_names
            boxes = getattr(result, "boxes", None)
            if boxes is not None and len(boxes) > 0:
                boxes_xyxy = boxes.xyxy.cpu().numpy()
                confidences = boxes.conf.cpu().numpy()
                classes = boxes.cls.cpu().numpy().astype(int)

                for idx, coords in enumerate(boxes_xyxy):
                    x1, y1, x2, y2 = coords.tolist()
                    conf = float(confidences[idx])
                    class_id = int(classes[idx])
                    class_name = names[class_id] if isinstance(names, dict) else names[class_id]
                    detections.append(
                        {
                            "bbox": [int(x1), int(y1), int(x2), int(y2)],
                            "confidence": conf,
                            "class_id": class_id,
                            "class_name": class_name,
                            "center": [int((x1 + x2) / 2), int((y1 + y2) / 2)],
                            "area": int((x2 - x1) * (y2 - y1)),
                        }
                    )

            if return_annotated:
                annotated_image = result.plot()

        return {
            "success": True,
            "detections": detections,
            "image_shape": image.shape,
            "detection_count": len(detections),
            "annotated_image": annotated_image if return_annotated else None,
        }

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------
    def _validate_onnx_outputs(self, outputs: Any) -> np.ndarray:
        """Reject malformed ONNX results before any shape-dependent postprocessing."""
        if not isinstance(outputs, (list, tuple)):
            raise TypeError("ONNX outputs must be a list or tuple")
        if not outputs:
            raise ValueError("ONNX outputs must not be empty")

        raw = outputs[0]
        if not isinstance(raw, np.ndarray):
            raise TypeError("ONNX output tensor must be a numpy.ndarray")
        if raw.ndim != 3:
            raise ValueError(f"ONNX output must be 3-D, got shape {raw.shape}")
        if raw.shape[0] != 1:
            raise ValueError(f"ONNX output batch size must be 1, got shape {raw.shape}")
        expected_channels = 4 + len(self.class_names)
        if raw.shape[1] != expected_channels:
            raise ValueError(
                f"ONNX output channels must be {expected_channels}, got shape {raw.shape}"
            )
        if raw.shape[2] <= 0:
            raise ValueError(f"ONNX output anchors must be positive, got shape {raw.shape}")
        if raw.dtype.kind not in "fiu":
            raise TypeError(f"ONNX output dtype must be real numeric, got {raw.dtype}")
        if not bool(np.isfinite(raw).all()):
            raise ValueError("ONNX output contains non-finite values")
        return raw

    def _annotate_image(self, image: np.ndarray, detections: List[Dict[str, Any]]) -> np.ndarray:
        for detection in detections:
            x1, y1, x2, y2 = detection["bbox"]
            class_name = detection["class_name"]
            confidence = detection["confidence"]
            color = self.colors.get(class_name, (255, 255, 255))

            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            label = f"{class_name}: {confidence:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            cv2.rectangle(image, (x1, y1 - label_size[1] - 10), (x1 + label_size[0], y1), color, -1)
            cv2.putText(
                image,
                label,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )
        return image

    def _create_error_result(self, message: str) -> Dict[str, Any]:
        return {
            "success": False,
            "error": message,
            "detections": [],
            "detection_count": 0,
        }

    def _update_stats(self, inference_time: float) -> None:
        with self._stats_lock:
            self.detection_stats["total_detections"] += 1
            self.detection_stats["total_inference_time"] += inference_time
            self.detection_stats["average_inference_time"] = (
                self.detection_stats["total_inference_time"] / max(1, self.detection_stats["total_detections"])
            )

    def get_stats(self) -> Dict[str, Any]:
        # Copy under the lock so a concurrent _update_stats() cannot expose a
        # half-updated (detections/inference-time) pair.
        with self._stats_lock:
            stats = self.detection_stats.copy()
        stats.update(
            {
                "model_info": self.model_loader.get_model_info(),
                "device_info": self.model_loader.get_device_info(),
                "detection_params": {
                    "conf_threshold": self.conf_threshold,
                    "iou_threshold": self.iou_threshold,
                    "max_detections": self.max_detections,
                    "img_size": self.img_size,
                },
            }
        )
        return stats

    def set_detection_params(
        self,
        conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
        max_detections: Optional[int] = None,
        img_size: Optional[int] = None,
    ) -> None:
        if conf_threshold is not None:
            self.conf_threshold = conf_threshold
            self.model_loader.set_confidence_threshold(conf_threshold)
        if iou_threshold is not None:
            self.iou_threshold = iou_threshold
            self.model_loader.set_iou_threshold(iou_threshold)
        if max_detections is not None:
            self.max_detections = max_detections
            self.model_loader.set_max_detections(max_detections)
        if img_size is not None:
            self.img_size = img_size
            self.model_loader.set_image_size(img_size)

        logger.info(
            "Detection params updated: conf=%.2f, iou=%.2f, max_det=%d, img_size=%d",
            self.conf_threshold,
            self.iou_threshold,
            self.max_detections,
            self.img_size,
        )

    def reset_stats(self) -> None:
        with self._stats_lock:
            self.detection_stats = {
                "total_detections": 0,
                "total_inference_time": 0.0,
                "average_inference_time": 0.0,
            }

    def cleanup(self) -> None:
        self.model_loader.unload_model()


_detection_api: Optional[MaskDetectionAPI] = None
_detection_api_lock = threading.Lock()


def get_detection_api() -> Optional[MaskDetectionAPI]:
    """Return the initialised singleton API without triggering lazy initialisation."""
    with _detection_api_lock:
        return _detection_api


def initialize_detection_api(model_path: Optional[str] = None, device: Optional[str] = None) -> bool:
    """Create and initialise the singleton detection API in a single attempt."""
    global _detection_api
    with _detection_api_lock:
        try:
            api = MaskDetectionAPI(model_path=model_path, device=device)
            if not api.initialize():
                return False
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to initialise detection API: %s", exc)
            return False
        _detection_api = api
        return True


def detach_detection_api() -> Optional[MaskDetectionAPI]:
    """Atomically clear and return the module-level singleton without unloading yet."""
    global _detection_api
    with _detection_api_lock:
        api = _detection_api
        _detection_api = None
        return api


def reset_detection_api() -> None:
    """Unload and clear the module-level singleton detection API."""
    api = detach_detection_api()
    if api is not None:
        api.cleanup()
