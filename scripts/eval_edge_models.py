#!/usr/bin/env python
"""Edge measurement harness: Stretch vs Letterbox, three-precision comparison,
and the frozen golden test vector (v1 default, clean-data v2 optional).

Produces:
    artifacts/edge_v2/eval_report.json   full machine-readable measurements
    artifacts/golden_v2/sample.jpg       frozen cross-generation sample
    artifacts/golden_v2/r_mask.jpg       + expected_r_mask.json (v2)
    artifacts/golden_v2/w_mask.jpg       + expected_w_mask.json (v2)

Usage
-----
    python scripts/eval_edge_models.py
    python scripts/eval_edge_models.py --generation v2
    python scripts/eval_edge_models.py --golden-only
    python scripts/eval_edge_models.py --skip-golden
"""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import edge_common as ec  # noqa: E402

GOLDEN_NAME = "m1_13_Interview_Interview_On_Location_13_1014.jpg"

WARMUP = 5
TIMED = 50

GOLDEN_CLASS_FILES = (
    (0, "R_mask", "r_mask.jpg", "expected_r_mask.json"),
    (1, "W_mask", "w_mask.jpg", "expected_w_mask.json"),
)


def latency(session: Any, tensor: np.ndarray) -> dict[str, float]:
    for _ in range(WARMUP):
        ec.run_session(session, tensor)
    samples: list[float] = []
    for _ in range(TIMED):
        start = time.perf_counter()
        ec.run_session(session, tensor)
        samples.append((time.perf_counter() - start) * 1000.0)
    arr = np.array(samples)
    return {
        "mean_ms": float(arr.mean()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
        "std_ms": float(arr.std()),
        "runs": TIMED,
        "warmup": WARMUP,
    }


def ultralytics_reference(image_path: Path, model_path: Path) -> list[dict[str, Any]]:
    """Ultralytics default inference (letterbox + class-aware NMS) as ground reference."""
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    results = model.predict(
        source=str(image_path),
        imgsz=ec.INPUT_SIZE,
        conf=ec.CONF_THRESHOLD,
        iou=ec.IOU_THRESHOLD,
        max_det=ec.MAX_DET,
        verbose=False,
    )
    boxes = results[0].boxes
    detections = []
    for i in range(len(boxes)):
        cls_id = int(boxes.cls[i].item())
        detections.append(
            {
                "bbox": [round(float(v), 3) for v in boxes.xyxy[i].tolist()],
                "confidence": round(float(boxes.conf[i].item()), 6),
                "class_id": cls_id,
                "class_name": ec.CLASS_NAMES.get(cls_id, f"class_{cls_id}"),
            }
        )
    detections.sort(key=lambda d: (-d["confidence"], d["class_id"], d["bbox"][0]))
    return detections


def aggregate_matches(records: list[dict[str, Any]]) -> dict[str, Any]:
    total_ref = sum(r["reference_count"] for r in records)
    total_cand = sum(r["candidate_count"] for r in records)
    matched = sum(r["matched"] for r in records)
    ious = [r["mean_iou"] for r in records if r["matched"]]
    return {
        "reference_boxes": total_ref,
        "candidate_boxes": total_cand,
        "matched_boxes": matched,
        "match_rate": matched / total_ref if total_ref else 1.0,
        "mean_iou": float(np.mean(ious)) if ious else 0.0,
        "min_iou": min((r["min_iou"] for r in records if r["matched"]), default=0.0),
        "max_coord_dev_px": max((r["max_coord_dev_px"] for r in records), default=0.0),
        "max_center_dev_px": max((r["max_center_dev_px"] for r in records), default=0.0),
        "max_conf_dev": max((r["max_conf_dev"] for r in records), default=0.0),
        "class_mismatch": sum(r["class_mismatch"] for r in records),
        "only_in_reference": sum(r["only_in_reference"] for r in records),
        "only_in_candidate": sum(r["only_in_candidate"] for r in records),
    }


def pytorch_same_canvas_check(
    test_images: list[dict[str, Any]], session: Any, reference_pt: Path
) -> list[dict[str, Any]]:
    """PyTorch vs ONNX on the *identical* 640x640 letterbox tensor.

    This isolates export fidelity from geometry.  Ultralytics ``predict`` uses
    stride-aligned rect inference (``LetterBox(auto=True, stride=32)``), which
    for a 1024x930 image produces a 640x608 canvas -- not the 640x640 canvas a
    static ONNX model requires.  Comparing against the Ultralytics reference
    therefore conflates two things; this check removes the geometry term.
    """
    import torch
    from ultralytics import YOLO

    net = YOLO(str(reference_pt)).model
    net.eval()
    net.fuse()
    rows: list[dict[str, Any]] = []
    for item in test_images:
        image = ec.cv2.imread(str(item["path"]), ec.cv2.IMREAD_COLOR)
        if image is None:
            continue
        tensor, meta = ec.preprocess_letterbox(image, ec.INPUT_SIZE, ec.PAD_VALUE)
        with torch.no_grad():
            out = net(torch.from_numpy(tensor))
        raw_pt = out[0] if isinstance(out, (tuple, list)) else out
        raw_pt = raw_pt.detach().cpu().numpy()
        raw_onnx = ec.run_session(session, tensor)
        det_pt = ec.postprocess(raw_pt, meta)
        det_onnx = ec.postprocess(raw_onnx, meta)
        match = ec.match_detections(det_pt, det_onnx, 0.5)
        rows.append({
            "image": item["path"].name,
            "raw_max_abs_diff": float(np.abs(raw_pt.astype(np.float64) - raw_onnx.astype(np.float64)).max()),
            "pt_boxes": len(det_pt),
            "onnx_boxes": len(det_onnx),
            **match,
        })
    return rows


def run_eval(spec: ec.GenerationSpec) -> dict[str, Any]:
    test_count = 10 if spec.name == "v1" else ec.V2_POOL_LIMIT
    test_images = ec.evaluation_images(spec, test_count, 42)
    models = {
        name: ec.load_session(spec.edge_dir / filename)
        for name, filename in ec.MODEL_NAMES.items()
    }

    # ---------- Step 3.1: Stretch vs Letterbox on fp32_sim ----------
    ec.log("=" * 78)
    ec.log(f" STEP 3.1  Stretch vs Letterbox on yolo11n_mask_fp32_sim.onnx ({len(test_images)} real images)")
    ec.log("=" * 78)
    protocol_rows: list[dict[str, Any]] = []
    for item in test_images:
        path = item["path"]
        image = ec.cv2.imread(str(path), ec.cv2.IMREAD_COLOR)
        if image is None:
            continue
        reference = ultralytics_reference(path, spec.reference_pt)
        row: dict[str, Any] = {
            "image": path.name,
            "source": item["source"],
            "width": image.shape[1],
            "height": image.shape[0],
            "aspect_ratio": round(image.shape[1] / image.shape[0], 4),
            "reference_boxes": len(reference),
            "reference_mean_conf": round(float(np.mean([d["confidence"] for d in reference])) if reference else 0.0, 6),
        }
        for mode in ("stretch", "letterbox"):
            tensor, meta = ec.preprocess(image, mode)
            raw = ec.run_session(models["fp32_sim"], tensor)
            detections = ec.postprocess(raw, meta)
            match = ec.match_detections(reference, detections, 0.5)
            row[mode] = {
                "boxes": len(detections),
                "mean_conf": round(float(np.mean([d["confidence"] for d in detections])) if detections else 0.0, 6),
                **match,
            }
        protocol_rows.append(row)
        ec.log(
            f"  {path.name[:48]:48s} AR={row['aspect_ratio']:.3f} ref={row['reference_boxes']:2d} | "
            f"stretch={row['stretch']['boxes']:2d} (IoU {row['stretch']['mean_iou']:.3f}, "
            f"match {row['stretch']['match_rate']:.2f}) | letterbox={row['letterbox']['boxes']:2d} "
            f"(IoU {row['letterbox']['mean_iou']:.3f}, match {row['letterbox']['match_rate']:.2f})"
        )

    protocol_agg = {
        mode: {
            "boxes": sum(r[mode]["boxes"] for r in protocol_rows),
            "mean_conf": round(float(np.mean([r[mode]["mean_conf"] for r in protocol_rows])), 6),
            **aggregate_matches([r[mode] for r in protocol_rows]),
        }
        for mode in ("stretch", "letterbox")
    }
    for mode, agg in protocol_agg.items():
        ec.log(
            f"  [{mode:9s}] boxes={agg['boxes']:3d} mean_conf={agg['mean_conf']:.4f} "
            f"match_rate={agg['match_rate']:.4f} mean_IoU={agg['mean_iou']:.4f} "
            f"min_IoU={agg['min_iou']:.4f} class_mismatch={agg['class_mismatch']}"
        )

    letterbox_wins = (
        protocol_agg["letterbox"]["match_rate"] >= protocol_agg["stretch"]["match_rate"]
        and protocol_agg["letterbox"]["mean_iou"] >= protocol_agg["stretch"]["mean_iou"]
    )
    # v2 is the frozen dual-end deployment contract: always fixed 640x640
    # letterbox (pad=114), independent of the exploratory delta summary.
    chosen_mode = "letterbox" if spec.name == "v2" or letterbox_wins else "stretch"

    # ---------- Step 3.1b: export fidelity on an identical canvas ----------
    ec.log("")
    ec.log("  same-canvas check (PyTorch best.pt vs fp32_sim on the identical 640x640 letterbox tensor):")
    same_canvas = pytorch_same_canvas_check(test_images, models["fp32_sim"], spec.reference_pt)
    for row in same_canvas:
        ec.log(f"    {row['image'][:44]:44s} raw_max_abs={row['raw_max_abs_diff']:.6f} "
               f"pt={row['pt_boxes']} onnx={row['onnx_boxes']} match={row['match_rate']:.2f}")
    ec.log(f"    worst raw_max_abs={max(r['raw_max_abs_diff'] for r in same_canvas):.6f} | "
           f"detection parity={all(r['match_rate'] == 1.0 and r['pt_boxes'] == r['onnx_boxes'] for r in same_canvas)}")

    # ---------- Step 3.2: three precisions, chosen protocol ----------
    ec.log("")
    ec.log("=" * 78)
    ec.log(f" STEP 3.2  FP32_sim / FP16 / INT8_qdq end-to-end under protocol='{chosen_mode}'")
    ec.log("=" * 78)

    raw_stats: dict[str, list[float]] = {"fp16": [], "int8_qdq": []}
    det_records: dict[str, list[dict[str, Any]]] = {"fp16": [], "int8_qdq": []}
    per_image: list[dict[str, Any]] = []

    for item in test_images:
        path = item["path"]
        image = ec.cv2.imread(str(path), ec.cv2.IMREAD_COLOR)
        if image is None:
            continue
        tensor, meta = ec.preprocess(image, chosen_mode)

        raws = {name: ec.run_session(models[name], tensor) for name in ec.MODEL_NAMES}
        dets = {name: ec.postprocess(raws[name], meta) for name in ec.MODEL_NAMES}

        entry: dict[str, Any] = {
            "image": path.name,
            "width": image.shape[1],
            "height": image.shape[0],
            "fp32_sim_boxes": len(dets["fp32_sim"]),
        }
        for name in ("fp16", "int8_qdq"):
            diff = np.abs(raws[name].astype(np.float64) - raws["fp32_sim"].astype(np.float64))
            raw_stats[name].append(float(diff.max()))
            match = ec.match_detections(dets["fp32_sim"], dets[name], 0.5)
            det_records[name].append(match)
            entry[name] = {
                "raw_max_abs_diff": float(diff.max()),
                "boxes": len(dets[name]),
                **match,
            }
        per_image.append(entry)
        ec.log(
            f"  {path.name[:44]:44s} fp32={entry['fp32_sim_boxes']:2d} | "
            f"fp16 diff={entry['fp16']['raw_max_abs_diff']:.4f} match={entry['fp16']['match_rate']:.2f} "
            f"dev={entry['fp16']['max_center_dev_px']:.2f}px | "
            f"int8 diff={entry['int8_qdq']['raw_max_abs_diff']:.4f} match={entry['int8_qdq']['match_rate']:.2f} "
            f"dev={entry['int8_qdq']['max_center_dev_px']:.2f}px"
        )

    precision = {}
    fp32_bytes = (spec.edge_dir / ec.MODEL_NAMES["fp32_sim"]).stat().st_size
    for name in ec.MODEL_NAMES:
        path = spec.edge_dir / ec.MODEL_NAMES[name]
        entry = {
            "file": path.name,
            "bytes": path.stat().st_size,
            "size_mb": round(path.stat().st_size / 1_000_000, 3),
            "sha256": ec.sha256_file(path),
            "compression_vs_fp32": round(fp32_bytes / path.stat().st_size, 3),
        }
        if name != "fp32_sim":
            entry["raw_max_abs_diff_max"] = max(raw_stats[name])
            entry["raw_max_abs_diff_mean"] = float(np.mean(raw_stats[name]))
            entry["detection"] = aggregate_matches(det_records[name])
        precision[name] = entry

    ec.log("")
    for name, entry in precision.items():
        ec.log(f"  [{name:9s}] {entry['size_mb']:.3f} MB (x{entry['compression_vs_fp32']:.2f} vs fp32) "
               f"sha256={entry['sha256'][:16]}...")
        if name != "fp32_sim":
            agg = entry["detection"]
            ec.log(f"             raw max_abs_diff max={entry['raw_max_abs_diff_max']:.4f} "
                   f"mean={entry['raw_max_abs_diff_mean']:.4f} | boxes={agg['candidate_boxes']} "
                   f"match_rate={agg['match_rate']:.4f} coord_dev={agg['max_coord_dev_px']:.2f}px "
                   f"center_dev={agg['max_center_dev_px']:.2f}px conf_dev={agg['max_conf_dev']:.4f} "
                   f"class_mismatch={agg['class_mismatch']} missed={agg['only_in_reference']} extra={agg['only_in_candidate']}")

    # ---------- latency ----------
    ec.log("")
    ec.log("=" * 78)
    ec.log(f" CPU LATENCY (warmup {WARMUP}, timed {TIMED}, 640x640 float32, CPUExecutionProvider, 4 threads)")
    ec.log("=" * 78)
    lat_image = ec.cv2.imread(str(test_images[0]["path"]), ec.cv2.IMREAD_COLOR)
    lat_tensor, _ = ec.preprocess(lat_image, chosen_mode)
    latencies = {}
    for name in ec.MODEL_NAMES:
        stats = latency(models[name], lat_tensor)
        latencies[name] = stats
        precision[name]["latency"] = stats
        ec.log(f"  [{name:9s}] mean={stats['mean_ms']:.2f} ms | p50={stats['p50_ms']:.2f} | "
               f"p95={stats['p95_ms']:.2f} | min={stats['min_ms']:.2f} | max={stats['max_ms']:.2f}")

    if spec.name == "v1":
        dataset_note = (
            "data/combined_dataset/images/val contains only 4 real images in this workspace; "
            "the 10-image test set = those 4 + 6 aspect-ratio-stratified images from "
            "E:/graduation_project/all-maskdataset/datasets/images/val (same 3-class mask dataset family)."
        )
        reference_note = (
            "weight reference = weights/best.pt via ultralytics predict, which uses "
            "LetterBox(auto=True, stride=32) -> a 640x608 canvas for 1024x930 inputs, "
            "while the static ONNX models require 640x640. The same-canvas check below "
            "removes that geometry term."
        )
    else:
        dataset_note = (
            "clean combined_v3/images/test, sorted by filename, first 20 images; "
            "the frozen deployment contract is fixed 640x640 letterbox (pad=114)."
        )
        reference_note = (
            f"weight reference = {ec.display_path(spec.reference_pt)} via ultralytics predict, which uses "
            "LetterBox(auto=True, stride=32); the static ONNX models require 640x640. "
            "The same-canvas check below removes that geometry term."
        )
    reference_path = ec.display_path(spec.reference_pt)
    report = {
        "generated_at": datetime.now().astimezone().isoformat(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu": platform.processor(),
            "numpy": np.__version__,
            "onnxruntime": __import__("onnxruntime").__version__,
            "postprocess_nms": "class-agnostic (cv2.dnn.NMSBoxes semantics, backend-aligned)",
            "conf_threshold": ec.CONF_THRESHOLD,
            "iou_threshold": ec.IOU_THRESHOLD,
            "max_det": ec.MAX_DET,
        },
        "dataset_note": dataset_note,
        "reference_model": {
            "path": reference_path,
            "sha256": ec.sha256_file(spec.reference_pt),
            "inference": "ultralytics default letterbox (pad=114) + class-aware NMS",
        },
        "protocol_comparison": {
            "rows": protocol_rows,
            "aggregate": protocol_agg,
            "chosen": chosen_mode,
            "reference_note": reference_note,
            "pytorch_same_canvas": same_canvas,
        },
        "precision_comparison": precision,
        "per_image_precision": per_image,
    }
    if spec.name == "v2":
        report["generation"] = "v2"
    return report


def _write_expected_payload(
    spec: ec.GenerationSpec,
    target_image: Path,
    expected_filename: str,
    original_path: str,
    mode: str,
    eval_report: dict[str, Any],
) -> dict[str, Any]:
    """Run all three v2 (or v1) ONNX variants on one image and freeze the result."""

    image = ec.cv2.imread(str(target_image), ec.cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"cannot decode golden image: {target_image}")
    tensor, meta = ec.preprocess(image, mode)

    models_payload: dict[str, Any] = {}
    for name, filename in ec.MODEL_NAMES.items():
        model_path = spec.edge_dir / filename
        session = ec.load_session(model_path)
        raw = ec.run_session(session, tensor)
        detections = ec.postprocess(raw, meta)
        models_payload[name] = {
            "file": ec.display_path(model_path),
            "sha256": ec.sha256_file(model_path),
            "bytes": model_path.stat().st_size,
            "raw_output_shape": list(raw.shape),
            "raw_output_dtype": str(raw.dtype),
            "raw_output_stats": {
                "min": round(float(raw.min()), 6),
                "max": round(float(raw.max()), 6),
                "mean": round(float(raw.mean()), 6),
            },
            "detections": detections,
        }
        ec.log(f"  [{name:9s}] {target_image.name} golden detections: {len(detections)} "
               f"({', '.join(d['class_name'] + '@' + str(d['confidence']) for d in detections)})")

    payload = {
        "schema_version": 1,
        "generated_at": datetime.now().astimezone().isoformat(),
        "image": {
            "filename": target_image.name,
            "original_path": original_path,
            "width": int(image.shape[1]),
            "height": int(image.shape[0]),
            "sha256": ec.sha256_file(target_image),
        },
        "preprocess": {
            "mode": meta.mode,
            "input_size": [meta.input_size, meta.input_size],
            "pad_value": meta.pad_value,
            "scale": round(meta.scale, 8),
            "pad_x": meta.pad_x,
            "pad_y": meta.pad_y,
            "left": meta.left,
            "top": meta.top,
            "color_order": "RGB",
            "normalize": "/255.0 -> [0,1]",
            "tensor_shape": list(tensor.shape),
            "tensor_dtype": str(tensor.dtype),
            "tensor_mean": round(float(tensor.mean()), 8),
            "tensor_std": round(float(tensor.std()), 8),
            "tensor_first10": [round(float(v), 8) for v in tensor.reshape(-1)[:10]],
            "notes": (
                "letterbox: r = min(640/w, 640/h); new_w=round(w*r), new_h=round(h*r); "
                "left=int(round((640-new_w)/2 - 0.1)), top=int(round((640-new_h)/2 - 0.1)); "
                "canvas filled with 114 then resize(dst, INTER_LINEAR) pasted at (left, top)"
            ),
        },
        "postprocess": {
            "conf_threshold": ec.CONF_THRESHOLD,
            "iou_threshold": ec.IOU_THRESHOLD,
            "max_det": ec.MAX_DET,
            "class_agnostic_nms": ec.CLASS_AGNOSTIC_NMS,
            "nms_backend_alignment": "cv2.dnn.NMSBoxes (backend/api/detection.py) is class-agnostic -> matched",
            "class_names": [ec.CLASS_NAMES[i] for i in sorted(ec.CLASS_NAMES)],
            "box_format": "xyxy in original image pixels (float, clipped to [0,width]/[0,height])",
            "decode": (
                "raw [1,7,8400] -> transpose -> [8400,7]; scores=sigmoid already applied; "
                "conf=max(class scores); class=argmax(class scores); "
                "letterbox inverse: x=(x_640-left)/scale, clipped"
            ),
        },
        "models": models_payload,
        "documented_deltas": {
            name: eval_report["precision_comparison"][name].get("detection", {})
            for name in ("fp16", "int8_qdq")
        },
    }
    path = spec.golden_dir / expected_filename
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    ec.log(f"[golden] wrote {path.relative_to(ec.PROJECT_ROOT)}")
    return payload


def _build_v1_golden(spec: ec.GenerationSpec, eval_report: dict[str, Any]) -> dict[str, Any]:
    spec.golden_dir.mkdir(parents=True, exist_ok=True)
    source_image = ec.DATA_VAL / GOLDEN_NAME
    if not source_image.is_file():
        raise FileNotFoundError(f"golden sample not found: {source_image}")
    target_image = spec.golden_dir / "sample.jpg"
    shutil.copy2(source_image, target_image)
    return _write_expected_payload(
        spec,
        target_image,
        "expected.json",
        "data/combined_dataset/images/val/" + GOLDEN_NAME,
        eval_report["protocol_comparison"]["chosen"],
        eval_report,
    )


def _select_v2_golden_candidate(
    spec: ec.GenerationSpec, class_id: int, class_name: str
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Apply the annotation rule, then skip candidates Exp0 cannot detect at all."""

    considered: list[dict[str, Any]] = []
    for candidate in ec.annotated_golden_candidates(spec, class_id):
        # Exp0 best.pt through Ultralytics on the original image is the existence
        # check required by Step 2.3. Detection geometry in expected*.json is then
        # produced on the frozen 640x640 letterbox tensor.
        reference = ultralytics_reference(candidate["path"], spec.reference_pt)
        row = {
            "filename": candidate["filename"],
            "source_path": ec.display_path(candidate["path"]),
            "target_class": class_name,
            "target_instances_total": candidate["target_instances_total"],
            "qualifying_instances_area_ge_2pct": candidate["qualifying_instances"],
            "all_annotated_instances": candidate["all_instances"],
            "exp0_detections_conf_ge_0_5": len(reference),
            "exp0_detected_classes": [item["class_name"] for item in reference],
        }
        if reference:
            row["selected"] = True
            considered.append(row)
            return candidate, considered
        row["selected"] = False
        row["skip_reason"] = "Exp0 best.pt produced no detection with confidence >= 0.5"
        considered.append(row)
        ec.log(f"[golden] skip {candidate['filename']} for {class_name}: no Exp0 detection >= 0.5")
    return None, considered


def _build_v2_golden(spec: ec.GenerationSpec, eval_report: dict[str, Any]) -> dict[str, Any]:
    spec.golden_dir.mkdir(parents=True, exist_ok=True)
    mode = eval_report["protocol_comparison"]["chosen"]
    if mode != "letterbox":
        raise RuntimeError(f"v2 golden requires letterbox, got {mode!r}")

    # ---- cross-generation vector: byte-for-byte read-only copy ----
    sample_source = ec.LEGACY_GOLDEN_SAMPLE
    if not sample_source.is_file():
        raise FileNotFoundError(f"v1 cross-generation sample not found: {sample_source}")
    source_sha = ec.sha256_file(sample_source)
    if source_sha != ec.GOLDEN_V1_SAMPLE_SHA256:
        raise RuntimeError(
            f"v1 sample SHA256 changed: expected {ec.GOLDEN_V1_SAMPLE_SHA256}, got {source_sha}"
        )
    sample_target = spec.golden_dir / "sample.jpg"
    shutil.copy2(sample_source, sample_target)
    if ec.sha256_file(sample_target) != ec.GOLDEN_V1_SAMPLE_SHA256:
        raise RuntimeError("v2 sample.jpg copy does not match the frozen v1 SHA256")

    meta: dict[str, Any] = {
        "selection_rule": (
            "combined_v3/images/test sorted by filename; annotation contains at least one "
            "target-class instance with area >= 2% of image area; if Exp0 has no detection "
            "at conf >= 0.5, continue in sorted order"
        ),
        "selection_min_area_fraction": ec.V2_GOLDEN_MIN_AREA_FRACTION,
        "images": [],
        "comparisons": {},
    }
    payloads: dict[str, dict[str, Any]] = {}
    payload = _write_expected_payload(
        spec,
        sample_target,
        "expected.json",
        ec.display_path(sample_source),
        mode,
        eval_report,
    )
    payloads["expected.json"] = payload
    meta["images"].append(
        {
            "role": "cross_generation_sample",
            "expected_file": "expected.json",
            "target_file": sample_target.name,
            "source_path": ec.display_path(sample_source),
            "sha256": ec.sha256_file(sample_target),
            "source_note": "read-only copy of artifacts/golden/sample.jpg (frozen v1)",
        }
    )

    for class_id, class_name, target_name, expected_name in GOLDEN_CLASS_FILES:
        target_path = spec.golden_dir / target_name
        selected, considered = _select_v2_golden_candidate(spec, class_id, class_name)
        entry: dict[str, Any] = {
            "role": class_name,
            "annotation_class_id": class_id,
            "source_directory": ec.display_path(ec.COMBINED_V3_TEST_IMAGES),
            "candidates_considered": considered,
        }
        if selected is None:
            entry["selected"] = None
            entry["failure_reason"] = "no annotation-qualified candidate with an Exp0 detection >= 0.5"
            meta["images"].append({"role": class_name, "expected_file": None, "target_file": None, **entry})
            ec.warn(f"[golden] WARNING: no {class_name} golden candidate could be selected")
            continue
        shutil.copy2(selected["path"], target_path)
        payload = _write_expected_payload(
            spec,
            target_path,
            expected_name,
            ec.display_path(selected["path"]),
            mode,
            eval_report,
        )
        payloads[expected_name] = payload
        entry["selected"] = {
            "source_filename": selected["filename"],
            "source_path": ec.display_path(selected["path"]),
            "target_filename": target_name,
            "expected_filename": expected_name,
            "target_instances_total": selected["target_instances_total"],
            "qualifying_instances_area_ge_2pct": selected["qualifying_instances"],
            "all_annotated_instances": selected["all_instances"],
            "sha256": ec.sha256_file(target_path),
        }
        meta["images"].append(
            {
                "role": class_name,
                "target_file": target_name,
                "expected_file": expected_name,
                **entry,
            }
        )
        ec.log(
            f"[golden] selected {selected['filename']} for {class_name}: "
            f"{selected['target_instances_total']} annotated {class_name} instance(s), "
            f"{selected['qualifying_instances']} with area >= 2%"
        )

    failures: list[str] = []
    for expected_name, item in payloads.items():
        ref = item["models"]["fp32_sim"]["detections"]
        comparisons: dict[str, Any] = {}
        for variant in ("fp16", "int8_qdq"):
            cand = item["models"][variant]["detections"]
            match = ec.match_detections(ref, cand, 0.5)
            comparisons[variant] = match
            ec.log(
                f"[golden parity] {item['image']['filename']} fp32_sim vs {variant}: "
                f"boxes {len(ref)}/{len(cand)} matched={match['matched']} "
                f"class_mismatch={match['class_mismatch']} max_coord_dev={match['max_coord_dev_px']:.4f}px "
                f"missed={match['only_in_reference']} extra={match['only_in_candidate']}"
            )
        fp16 = comparisons["fp16"]
        if not (
            fp16["reference_count"] == fp16["candidate_count"] == fp16["matched"]
            and fp16["class_mismatch"] == 0
            and fp16["max_coord_dev_px"] < 1.0
        ):
            failures.append(
                f"{item['image']['filename']}: fp32_sim/fp16 acceptance failed "
                f"(counts {fp16['reference_count']}/{fp16['candidate_count']}, "
                f"matched {fp16['matched']}, class_mismatch {fp16['class_mismatch']}, "
                f"max_coord_dev_px {fp16['max_coord_dev_px']})"
            )
        meta["comparisons"][expected_name] = {"fp32_sim_vs_" + key: value for key, value in comparisons.items()}
    if failures:
        raise RuntimeError("v2 golden ONNX parity failed: " + "; ".join(failures))
    if len(payloads) != 3:
        ec.warn(f"[golden] only {len(payloads)} expected files generated (requested 3)")
    return meta


def build_golden(spec: ec.GenerationSpec, eval_report: dict[str, Any]) -> dict[str, Any] | None:
    if spec.name == "v1":
        _build_v1_golden(spec, eval_report)
        return None
    return _build_v2_golden(spec, eval_report)


def _refresh_v2_manifests(spec: ec.GenerationSpec, eval_report: dict[str, Any] | None = None) -> None:
    edge_names = [ec.MODEL_NAMES[name] for name in ("fp32_sim", "fp16", "int8_qdq")]
    if (spec.edge_dir / "export_report.json").is_file():
        edge_names.append("export_report.json")
    if (spec.edge_dir / "eval_report.json").is_file():
        edge_names.append("eval_report.json")
    ec.write_sha256_manifest(spec.edge_dir, edge_names)

    golden_names = [
        name
        for name in (
            "sample.jpg",
            "r_mask.jpg",
            "w_mask.jpg",
            "expected.json",
            "expected_r_mask.json",
            "expected_w_mask.json",
        )
        if (spec.golden_dir / name).is_file()
    ]
    if golden_names:
        ec.write_sha256_manifest(spec.golden_dir, golden_names)
        ec.log(f"[manifest] wrote {(spec.golden_dir / 'MANIFEST.sha256').relative_to(ec.PROJECT_ROOT)}")
    ec.log(f"[manifest] wrote {(spec.edge_dir / 'MANIFEST.sha256').relative_to(ec.PROJECT_ROOT)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generation", choices=("v1", "v2"), default="v1")
    parser.add_argument("--golden-only", action="store_true")
    parser.add_argument("--skip-golden", action="store_true")
    args = parser.parse_args(argv)
    spec = ec.get_generation(args.generation)
    eval_out = spec.edge_dir / "eval_report.json"

    if args.golden_only:
        report = json.loads(eval_out.read_text(encoding="utf-8"))
        meta = build_golden(spec, report)
        if spec.name == "v2":
            report["golden_selection"] = meta
            eval_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
            _refresh_v2_manifests(spec, report)
        return 0

    report = run_eval(spec)
    if spec.name == "v1":
        spec.edge_dir.mkdir(parents=True, exist_ok=True)
        eval_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        ec.log(f"[report] wrote {eval_out.relative_to(ec.PROJECT_ROOT)}")
        if not args.skip_golden:
            ec.log("")
            ec.log("=" * 78)
            ec.log(" STEP 4  golden test vector (artifacts/golden/)")
            ec.log("=" * 78)
            build_golden(spec, report)
        return 0

    if not args.skip_golden:
        ec.log("")
        ec.log("=" * 78)
        ec.log(" STEP 5  golden v2 vectors (artifacts/golden_v2/)")
        ec.log("=" * 78)
        report["golden_selection"] = build_golden(spec, report)
    spec.edge_dir.mkdir(parents=True, exist_ok=True)
    eval_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    ec.log(f"[report] wrote {eval_out.relative_to(ec.PROJECT_ROOT)}")
    _refresh_v2_manifests(spec, report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
