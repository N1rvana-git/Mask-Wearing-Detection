#!/usr/bin/env python
"""Read-only backend parity check against the three golden v2 vectors.

Run inside the inference-only environment (no Torch, no server process):

    .\\.venv-inference\\Scripts\\python.exe scripts/backend_golden_parity.py

MaskDetectionAPI is constructed with its Phase 8 default (v2 fp32_sim ONNX)
or a MASK_MODEL_PATH override. For each expected*.json the backend's real
letterbox + ONNX + clipping/NMS path must produce the same detection count,
zero class flips, and <= 1 px coordinate deviation from the recorded fp32_sim
reference detections. Exit code 0 means all three vectors passed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import cv2  # noqa: E402
import edge_common as ec  # noqa: E402

from backend.api.detection import MaskDetectionAPI  # noqa: E402

GOLDEN_DIR = PROJECT_ROOT / "artifacts" / "golden_v2"
EXPECTED_FILES = ("expected.json", "expected_r_mask.json", "expected_w_mask.json")
MAX_COORD_DEV_PX = 1.0


def _print_detections(detections: list[dict[str, Any]]) -> None:
    for index, item in enumerate(detections):
        print(
            f"      #{index} class_id={item['class_id']} class_name={item['class_name']} "
            f"confidence={float(item['confidence']):.6f} bbox={list(item['bbox'])}"
        )


def main() -> int:
    print("=" * 78)
    print(" BACKEND <-> GOLDEN V2 PARITY (MaskDetectionAPI, read-only)")
    print("=" * 78)
    api = MaskDetectionAPI()
    print(f"backend  : initialized={api.initialize()} model_path={api.model_loader.model_path}")
    if not api.model_loader.is_loaded():
        print("RESULT: FAIL - backend model did not load")
        return 1
    info = api.model_loader.get_model_info()
    print(f"model    : type={info.get('model_type')} input_shape={info.get('input_shape')}")
    print(f"classes  : {info.get('class_names')}")
    print(f"contract : conf={api.conf_threshold} iou={api.iou_threshold} max_detections={api.max_detections} size={api.img_size}")
    if info.get("model_type") != "ONNX":
        print("RESULT: FAIL - expected the ONNX backend path")
        return 1

    failures: list[str] = []
    passed = 0
    for expected_name in EXPECTED_FILES:
        expected_path = GOLDEN_DIR / expected_name
        print("-" * 78)
        print(f"[vector] {expected_name}")
        if not expected_path.is_file():
            print(f"  FAIL missing {expected_path}")
            failures.append(f"{expected_name}: missing")
            continue
        expected = json.loads(expected_path.read_text(encoding="utf-8"))
        image_path = GOLDEN_DIR / expected["image"]["filename"]
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"  FAIL cannot decode {image_path}")
            failures.append(f"{expected_name}: image decode")
            continue
        reference = expected["models"]["fp32_sim"]["detections"]
        result = api.detect_image(image, return_annotated=False)
        if result.get("success") is not True:
            print(f"  FAIL backend returned {result.get('error')}")
            failures.append(f"{expected_name}: backend error")
            continue

        # Backend detections already arrive in YOLO score order; sort by the
        # same stable key used by expected.json before IoU matching.
        actual = sorted(
            result["detections"],
            key=lambda d: (-float(d["confidence"]), int(d["class_id"]), d["bbox"][0]),
        )
        match = ec.match_detections(reference, actual, iou_threshold=0.5)
        count_ok = len(actual) == len(reference)
        classes_ok = match["class_mismatch"] == 0
        all_matched = match["matched"] == len(reference) == len(actual)
        coords_ok = match["max_coord_dev_px"] <= MAX_COORD_DEV_PX
        print(f"  image: {expected['image']['filename']} ({expected['image']['width']}x{expected['image']['height']})")
        print(f"  image_shape={result.get('image_shape')} detection_count={len(actual)} reference_count={len(reference)}")
        print("    reference fp32_sim detections:")
        _print_detections(reference)
        print("    backend detections:")
        _print_detections(actual)
        print(
            "  checks: "
            f"count {'PASS' if count_ok else 'FAIL'} ({len(actual)} == {len(reference)}); "
            f"matched {'PASS' if all_matched else 'FAIL'} ({match['matched']}/{len(reference)}); "
            f"class zero-flip {'PASS' if classes_ok else 'FAIL'} (mismatch={match['class_mismatch']}); "
            f"coord <= {MAX_COORD_DEV_PX:g}px {'PASS' if coords_ok else 'FAIL'} "
            f"(max={match['max_coord_dev_px']:.6f}px, meanIoU={match['mean_iou']:.6f})"
        )
        if not (count_ok and all_matched and classes_ok and coords_ok):
            failures.append(
                f"{expected_name}: count={len(actual)}/{len(reference)} matched={match['matched']} "
                f"class_mismatch={match['class_mismatch']} max_coord_dev_px={match['max_coord_dev_px']}"
            )
        else:
            passed += 1

    print("=" * 78)
    if failures:
        print(f"RESULT: FAIL ({len(failures)} vector(s)): {failures}")
        return 1
    print(f"RESULT: PASS - backend matched {passed}/3 golden v2 vectors (count, classes, <=1 px)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
