#!/usr/bin/env python
"""Shared preprocessing / postprocessing helpers for the Phase 2 edge models.

This module is deliberately dependency-light (numpy + OpenCV + ONNX Runtime) so
that the *exact same* maths can be replicated in the browser (JS/WebGPU) later.
It is the reference implementation of the frozen pre/post-processing contract:

    preprocess : BGR -> RGB, letterbox to 640x640 (pad = 114), /255.0, CHW, NCHW
    postprocess: transpose [1,7,8400] -> [8400,7], sigmoid-free max-class score,
                 conf filter, box decode, class-agnostic NMS (cv2.dnn.NMSBoxes
                 semantics, to stay aligned with backend/api/detection.py),
                 then cap at max_det.

NOTE: ``backend/api/detection.py`` truncates coordinates to ``int`` before NMS;
this reference keeps float coordinates (sub-pixel accurate) and reports the
documented <=1 px difference.
"""
from __future__ import annotations

import hashlib
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import cv2
import numpy as np

# --------------------------------------------------------------------------
# Project layout
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_VAL = PROJECT_ROOT / "data" / "combined_dataset" / "images" / "val"
ARTIFACTS = PROJECT_ROOT / "artifacts"
EDGE_DIR = ARTIFACTS / "edge"
GOLDEN_DIR = ARTIFACTS / "golden"
SOURCE_DIR = ARTIFACTS / "source"

# The upstream val split of the same 3-class mask dataset family. Used only to
# top up the (nearly empty) repo-local val folder -- see phase2 report §3.
TOPUP_VAL = Path(r"E:/graduation_project/all-maskdataset/datasets/images/val")

# Phase 8 (v2) layout. v1 constants stay above so Phase 2/3 commands continue
# to resolve to the frozen historical artifacts by default.
RUNS_ROOT = PROJECT_ROOT / "runs" / "trackA_ablation"
EDGE_V2_DIR = ARTIFACTS / "edge_v2"
GOLDEN_V2_DIR = ARTIFACTS / "golden_v2"
V2_SOURCE_PT = RUNS_ROOT / "Exp0_Baseline" / "weights" / "best.pt"
V2_REFERENCE_PT = V2_SOURCE_PT
V2_PROJECT_WEIGHTS_PT = PROJECT_ROOT / "weights" / "best.pt"
COMBINED_V3_ROOT = Path(r"E:/graduation_project/all-maskdataset/combined_v3")
COMBINED_V3_TEST_IMAGES = COMBINED_V3_ROOT / "images" / "test"
COMBINED_V3_TEST_LABELS = COMBINED_V3_ROOT / "labels" / "test"
V2_POOL_LIMIT = 20
V2_GOLDEN_MIN_AREA_FRACTION = 0.02
GOLDEN_V1_SAMPLE_SHA256 = "a4a893e10944124ecf2d809fb521ba1251bb60866b4a95cc1e91f75b58c1af1b"
LEGACY_GOLDEN_SAMPLE = ARTIFACTS / "golden" / "sample.jpg"  # read-only cross-generation vector

MODEL_NAMES = {
    "fp32_sim": "yolo11n_mask_fp32_sim.onnx",
    "fp16": "yolo11n_mask_fp16.onnx",
    "int8_qdq": "yolo11n_mask_int8_qdq.onnx",
}

CLASS_NAMES = {0: "R_mask", 1: "W_mask", 2: "N_mask"}

# --------------------------------------------------------------------------
# Frozen contract constants
# --------------------------------------------------------------------------
INPUT_SIZE = 640
PAD_VALUE = 114
CONF_THRESHOLD = 0.5
IOU_THRESHOLD = 0.45
MAX_DET = 300
CLASS_AGNOSTIC_NMS = True  # matches cv2.dnn.NMSBoxes used by backend/api/detection.py


@dataclass(frozen=True)
class GenerationSpec:
    """All generation-dependent inputs/outputs, resolved in one place."""

    name: str
    source_pt: Path
    reference_pt: Path
    edge_dir: Path
    golden_dir: Path


def get_generation(generation: str = "v1") -> GenerationSpec:
    """Return the frozen v1 layout or the Phase 8 v2 layout.

    v1 deliberately keeps the historical reference checkpoint
    (``weights/best.pt``) used by the Phase 2 evaluation report. v2 uses the
    clean-data Exp0 checkpoint for export, evaluation, calibration and golden
    reference inference alike.
    """

    if generation == "v1":
        return GenerationSpec(
            name="v1",
            source_pt=SOURCE_DIR / "best.pt",
            reference_pt=V2_PROJECT_WEIGHTS_PT,
            edge_dir=EDGE_DIR,
            golden_dir=GOLDEN_DIR,
        )
    if generation == "v2":
        return GenerationSpec(
            name="v2",
            source_pt=V2_SOURCE_PT,
            reference_pt=V2_REFERENCE_PT,
            edge_dir=EDGE_V2_DIR,
            golden_dir=GOLDEN_V2_DIR,
        )
    raise ValueError(f"unknown generation: {generation!r} (expected v1 or v2)")


def display_path(path: Path) -> str:
    """Stable POSIX-form path for reports (relative inside the project)."""

    resolved = path.resolve()
    root = PROJECT_ROOT.resolve()
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError:
        return resolved.as_posix()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --------------------------------------------------------------------------
# Image pool selection (deterministic)
# --------------------------------------------------------------------------
def primary_val_images() -> list[Path]:
    return sorted(DATA_VAL.glob("*.jpg"))


def topup_val_images() -> list[Path]:
    if not TOPUP_VAL.is_dir():
        return []
    return sorted(TOPUP_VAL.glob("*.jpg"))


def _dedupe(paths: Iterable[Path]) -> list[Path]:
    seen: set[str] = set()
    out: list[Path] = []
    for path in paths:
        digest = sha256_file(path)
        if digest in seen:
            continue
        seen.add(digest)
        out.append(path)
    return out


def select_calibration_images(count: int = 64, seed: int = 42) -> list[dict[str, Any]]:
    """64 real images: all 4 repo-local val images first, then seed=42 top-up."""
    primary = primary_val_images()
    picked = [{"path": p, "source": "data/combined_dataset/images/val"} for p in primary]
    remaining = [p for p in topup_val_images() if p not in set(primary)]
    need = max(0, count - len(picked))
    rng = random.Random(seed)
    topup = rng.sample(remaining, min(need, len(remaining)))
    picked += [{"path": p, "source": "all-maskdataset/datasets/images/val"} for p in sorted(topup)]
    return picked


def select_test_images(count: int = 10, seed: int = 42) -> list[dict[str, Any]]:
    """10 real images: 4 repo-local + 6 aspect-ratio-stratified top-up images.

    The top-up part deliberately covers very wide (>=2.0), wide (1.4-2.0),
    portrait (0.7-0.9) and very tall (<=0.7) aspect ratios so that Stretch vs
    Letterbox differences are actually measurable.
    """
    primary = primary_val_images()
    picked = [{"path": p, "source": "data/combined_dataset/images/val"} for p in primary]
    need = max(0, count - len(picked))

    primary_set = set(primary)
    candidates = [p for p in topup_val_images() if p not in primary_set]
    aspects: dict[Path, float] = {}
    for path in candidates:
        thumb = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_8)
        aspects[path] = 1.0 if thumb is None else thumb.shape[1] / float(thumb.shape[0])
    buckets: dict[str, list[Path]] = {
        "very_wide": [p for p in candidates if aspects[p] >= 2.0],
        "wide": [p for p in candidates if 1.4 <= aspects[p] < 2.0],
        "portrait": [p for p in candidates if 0.7 < aspects[p] <= 0.9],
        "very_tall": [p for p in candidates if aspects[p] <= 0.7],
    }
    rng = random.Random(seed)
    plan = ["very_wide", "wide", "wide", "portrait", "very_tall", "very_tall"]
    chosen: list[Path] = []
    for bucket in plan[:need]:
        pool = [p for p in buckets.get(bucket, []) if p not in chosen]
        if not pool:
            continue
        chosen.append(rng.choice(pool))
    if len(chosen) < need:  # fallback: any remaining image
        rest = [p for p in candidates if p not in chosen]
        chosen += rng.sample(rest, min(need - len(chosen), len(rest)))
    picked += [{"path": p, "source": "all-maskdataset/datasets/images/val"} for p in chosen]
    return picked


def evaluation_images(spec: GenerationSpec, count: int = 10, seed: int = 42) -> list[dict[str, Any]]:
    """Evaluation/probe image pool for a generation.

    v1 keeps the historical 10-image selection. v2 uses the first sorted
    ``images/test`` entries of the clean combined_v3 dataset (at most 20).
    """

    if spec.name == "v1":
        return select_test_images(count, seed)
    paths = sorted(COMBINED_V3_TEST_IMAGES.glob("*.jpg"))[: min(V2_POOL_LIMIT, count)]
    return [{"path": path, "source": "all-maskdataset/combined_v3/images/test"} for path in paths]


def calibration_pool(spec: GenerationSpec, count: int = 64, seed: int = 42) -> list[dict[str, Any]]:
    """Calibration image pool for a generation (seed is recorded for both)."""

    if spec.name == "v1":
        return select_calibration_images(count, seed)
    paths = sorted(COMBINED_V3_TEST_IMAGES.glob("*.jpg"))[: min(V2_POOL_LIMIT, count)]
    return [{"path": path, "source": "all-maskdataset/combined_v3/images/test"} for path in paths]


def fp16_probe_images(spec: GenerationSpec) -> list[Path]:
    """Historical v1 FP16 probe used the 4 local val images; v2 uses its 20-image pool."""

    if spec.name == "v1":
        return primary_val_images()
    return [item["path"] for item in evaluation_images(spec, V2_POOL_LIMIT, 42)]


def annotated_golden_candidates(
    spec: GenerationSpec,
    class_id: int,
    min_area_fraction: float = V2_GOLDEN_MIN_AREA_FRACTION,
) -> list[dict[str, Any]]:
    """Sorted v2 test images with a target-class box covering >=2% of the image.

    Ultralytics label rows are ``class cx cy w h`` in normalised coordinates,
    so ``w*h`` is already the box-area / image-area fraction.
    """

    if spec.name != "v2":
        raise ValueError("annotated golden selection is only defined for v2")
    if not (0.0 < min_area_fraction <= 1.0):
        raise ValueError(f"invalid min_area_fraction: {min_area_fraction}")

    candidates: list[dict[str, Any]] = []
    for image_path in sorted(COMBINED_V3_TEST_IMAGES.glob("*.jpg")):
        label_path = COMBINED_V3_TEST_LABELS / f"{image_path.stem}.txt"
        if not label_path.is_file():
            continue
        total_target = 0
        qualifying_target = 0
        total_instances = 0
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            total_instances += 1
            if int(float(parts[0])) != class_id:
                continue
            total_target += 1
            if float(parts[3]) * float(parts[4]) >= min_area_fraction:
                qualifying_target += 1
        if qualifying_target:
            candidates.append(
                {
                    "path": image_path,
                    "label_path": label_path,
                    "filename": image_path.name,
                    "class_id": class_id,
                    "target_instances_total": total_target,
                    "qualifying_instances": qualifying_target,
                    "all_instances": total_instances,
                }
            )
    return candidates


def write_sha256_manifest(directory: Path, names: Sequence[str]) -> Path:
    """Write the conventional ``<sha256>  <filename>`` manifest for v2."""

    lines = [f"{sha256_file(directory / name)}  {name}" for name in names]
    target = directory / "MANIFEST.sha256"
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines) + "\n")
    return target


# --------------------------------------------------------------------------
# Preprocessing protocols
# --------------------------------------------------------------------------
@dataclass
class PreprocessMeta:
    mode: str
    width: int
    height: int
    scale: float
    pad_x: float
    pad_y: float
    left: int
    top: int
    input_size: int = INPUT_SIZE
    pad_value: int = PAD_VALUE

    def as_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "width": self.width,
            "height": self.height,
            "scale": self.scale,
            "pad_x": self.pad_x,
            "pad_y": self.pad_y,
            "left": self.left,
            "top": self.top,
            "input_size": self.input_size,
            "pad_value": self.pad_value,
        }


def _to_tensor(bgr: np.ndarray) -> np.ndarray:
    """BGR uint8 HWC -> RGB float32 [0,1] NCHW, contiguous."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.ascontiguousarray(np.transpose(rgb, (2, 0, 1))[None])


def preprocess_letterbox(image: np.ndarray, size: int = INPUT_SIZE, pad_value: int = PAD_VALUE):
    """Protocol B: aspect-preserving resize to long side ``size`` + grey padding."""
    height, width = image.shape[:2]
    ratio = min(size / width, size / height)
    new_w, new_h = int(round(width * ratio)), int(round(height * ratio))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_x, pad_y = (size - new_w) / 2.0, (size - new_h) / 2.0
    canvas = np.full((size, size, 3), pad_value, dtype=np.uint8)
    left, top = int(round(pad_x - 0.1)), int(round(pad_y - 0.1))
    canvas[top:top + new_h, left:left + new_w] = resized
    meta = PreprocessMeta("letterbox", width, height, ratio, pad_x, pad_y, left, top, size, pad_value)
    return _to_tensor(canvas), meta


def preprocess_stretch(image: np.ndarray, size: int = INPUT_SIZE):
    """Protocol A: direct stretch to size x size (backend/api/detection.py)."""
    height, width = image.shape[:2]
    resized = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
    meta = PreprocessMeta("stretch", width, height, size / width, 0.0, 0.0, 0, 0, size, PAD_VALUE)
    return _to_tensor(resized), meta


def preprocess(image: np.ndarray, mode: str, size: int = INPUT_SIZE):
    if mode == "letterbox":
        return preprocess_letterbox(image, size)
    if mode == "stretch":
        return preprocess_stretch(image, size)
    raise ValueError(f"unknown preprocess mode: {mode}")


# --------------------------------------------------------------------------
# Postprocessing
# --------------------------------------------------------------------------
def nms_class_agnostic(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """cv2.dnn.NMSBoxes semantics: boxes are xyxy floats, class-unaware."""
    if len(boxes) == 0:
        return []
    ordered = np.argsort(scores)[::-1]
    keep: list[int] = []
    area = np.clip(boxes[:, 2] - boxes[:, 0], 0, None) * np.clip(boxes[:, 3] - boxes[:, 1], 0, None)
    while ordered.size:
        current = int(ordered[0])
        keep.append(current)
        if ordered.size == 1:
            break
        rest = ordered[1:]
        inter_x1 = np.maximum(boxes[current, 0], boxes[rest, 0])
        inter_y1 = np.maximum(boxes[current, 1], boxes[rest, 1])
        inter_x2 = np.minimum(boxes[current, 2], boxes[rest, 2])
        inter_y2 = np.minimum(boxes[current, 3], boxes[rest, 3])
        inter = np.clip(inter_x2 - inter_x1, 0, None) * np.clip(inter_y2 - inter_y1, 0, None)
        union = area[current] + area[rest] - inter
        iou = np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)
        ordered = rest[iou <= iou_threshold]
    return keep


def nms_class_aware(
    boxes: np.ndarray, scores: np.ndarray, class_ids: np.ndarray, iou_threshold: float
) -> list[int]:
    """Standard YOLO NMS: classes never suppress each other (Ultralytics default)."""
    keep: list[int] = []
    for class_id in np.unique(class_ids):
        mask = np.flatnonzero(class_ids == class_id)
        for local in nms_class_agnostic(boxes[mask], scores[mask], iou_threshold):
            keep.append(int(mask[local]))
    keep.sort(key=lambda i: -float(scores[i]))
    return keep


def _inverse_coords(boxes_cxcywh: np.ndarray, meta: PreprocessMeta) -> np.ndarray:
    """Map 640x640 boxes back to original image pixels."""
    cx, cy, w, h = boxes_cxcywh.T
    x1 = cx - w / 2.0
    y1 = cy - h / 2.0
    x2 = cx + w / 2.0
    y2 = cy + h / 2.0
    if meta.mode == "letterbox":
        x1 = (x1 - meta.left) / meta.scale
        x2 = (x2 - meta.left) / meta.scale
        y1 = (y1 - meta.top) / meta.scale
        y2 = (y2 - meta.top) / meta.scale
    else:  # stretch
        sx, sy = meta.width / meta.input_size, meta.height / meta.input_size
        x1, x2 = x1 * sx, x2 * sx
        y1, y2 = y1 * sy, y2 * sy
    boxes = np.stack([x1, y1, x2, y2], axis=1)
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, meta.width)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, meta.height)
    return boxes


def postprocess(
    raw: np.ndarray,
    meta: PreprocessMeta,
    conf_threshold: float = CONF_THRESHOLD,
    iou_threshold: float = IOU_THRESHOLD,
    max_det: int = MAX_DET,
    class_agnostic: bool = CLASS_AGNOSTIC_NMS,
) -> list[dict[str, Any]]:
    """Decode ``[1, 4+nc, 8400]`` raw output into detections in original pixels."""
    pred = raw[0] if raw.ndim == 3 else raw  # [7, 8400]
    pred = pred.T  # [8400, 7] -> cx, cy, w, h, cls0, cls1, cls2
    scores = pred[:, 4:]
    class_ids = np.argmax(scores, axis=1)
    confidences = scores[np.arange(scores.shape[0]), class_ids]

    keep = confidences > conf_threshold
    if not np.any(keep):
        return []
    boxes = pred[keep, 0:4]
    scores_kept = confidences[keep]
    classes_kept = class_ids[keep]

    boxes_xyxy = _inverse_coords(boxes, meta)
    if class_agnostic:
        indices = nms_class_agnostic(boxes_xyxy, scores_kept, iou_threshold)
    else:
        indices = nms_class_aware(boxes_xyxy, scores_kept, classes_kept, iou_threshold)

    detections = []
    for idx in indices[:max_det]:
        x1, y1, x2, y2 = (float(v) for v in boxes_xyxy[idx])
        if x2 <= x1 or y2 <= y1:
            continue
        class_id = int(classes_kept[idx])
        detections.append(
            {
                "bbox": [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)],
                "confidence": round(float(scores_kept[idx]), 6),
                "class_id": class_id,
                "class_name": CLASS_NAMES.get(class_id, f"class_{class_id}"),
            }
        )
    detections.sort(key=lambda d: (-d["confidence"], d["class_id"], d["bbox"][0]))
    return detections


# --------------------------------------------------------------------------
# Detection comparison helpers
# --------------------------------------------------------------------------
def bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    inter_x1, inter_y1 = max(a[0], b[0]), max(a[1], b[1])
    inter_x2, inter_y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def match_detections(
    reference: list[dict[str, Any]],
    candidate: list[dict[str, Any]],
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Greedy IoU matching of two detection lists (class recorded separately)."""
    used: set[int] = set()
    pairs: list[tuple[int, int, float]] = []
    for i, ref in enumerate(reference):
        best_j, best_iou = -1, 0.0
        for j, cand in enumerate(candidate):
            if j in used:
                continue
            iou = bbox_iou(ref["bbox"], cand["bbox"])
            if iou > best_iou:
                best_j, best_iou = j, iou
        if best_j >= 0 and best_iou >= iou_threshold:
            used.add(best_j)
            pairs.append((i, best_j, best_iou))

    coord_dev: list[float] = []
    center_dev: list[float] = []
    conf_dev: list[float] = []
    class_mismatch = 0
    for i, j, _ in pairs:
        ref, cand = reference[i], candidate[j]
        for k in range(4):
            coord_dev.append(abs(ref["bbox"][k] - cand["bbox"][k]))
        ref_cx = (ref["bbox"][0] + ref["bbox"][2]) / 2.0
        ref_cy = (ref["bbox"][1] + ref["bbox"][3]) / 2.0
        cand_cx = (cand["bbox"][0] + cand["bbox"][2]) / 2.0
        cand_cy = (cand["bbox"][1] + cand["bbox"][3]) / 2.0
        center_dev.append(max(abs(ref_cx - cand_cx), abs(ref_cy - cand_cy)))
        conf_dev.append(abs(ref["confidence"] - cand["confidence"]))
        if ref["class_id"] != cand["class_id"]:
            class_mismatch += 1

    matched = len(pairs)
    return {
        "reference_count": len(reference),
        "candidate_count": len(candidate),
        "matched": matched,
        "match_rate": matched / len(reference) if reference else 1.0,
        "only_in_reference": len(reference) - matched,
        "only_in_candidate": len(candidate) - matched,
        "class_mismatch": class_mismatch,
        "mean_iou": float(np.mean([p[2] for p in pairs])) if pairs else 0.0,
        "min_iou": float(np.min([p[2] for p in pairs])) if pairs else 0.0,
        "max_coord_dev_px": max(coord_dev) if coord_dev else 0.0,
        "max_center_dev_px": max(center_dev) if center_dev else 0.0,
        "max_conf_dev": max(conf_dev) if conf_dev else 0.0,
    }


# --------------------------------------------------------------------------
# ONNX Runtime helpers
# --------------------------------------------------------------------------
def load_session(model_path: Path, intra_op_threads: int = 4) -> Any:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = intra_op_threads
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])


def run_session(session: Any, tensor: np.ndarray) -> np.ndarray:
    input_name = session.get_inputs()[0].name
    return session.run(None, {input_name: tensor})[0]


def log(message: str) -> None:
    print(message, flush=True)


def warn(message: str) -> None:
    print(message, file=sys.stderr, flush=True)
