#!/usr/bin/env python
"""Export + quantise the three edge models for generation v1 or v2.

Single input source per generation (see ``--generation``): v1 keeps the
original ``artifacts/source/best.pt``; v2 uses the clean-data Exp0 checkpoint.

Outputs (all with a static ``[1, 3, 640, 640]`` float32 input):

    artifacts/edge_v2/yolo11n_mask_fp32_sim.onnx    opset 17, simplify=True  (reference)
    artifacts/edge_v2/yolo11n_mask_fp16.onnx        FP16 weights, float32 I/O (WebGPU)
    artifacts/edge_v2/yolo11n_mask_int8_qdq.onnx    QDQ static quantisation

Usage
-----
    python scripts/export_edge_onnx.py                # all three + opset-12 probe
    python scripts/export_edge_onnx.py --generation v2
    python scripts/export_edge_onnx.py --skip-int8
    python scripts/export_edge_onnx.py --probe-opset12-only

Every model is validated with ``onnx.checker`` and an ONNX Runtime CPU session
before it is accepted; results are written to the generation's export report.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import onnx

sys.path.insert(0, str(Path(__file__).resolve().parent))

import edge_common as ec  # noqa: E402

IMGSZ = 640
OPSET = 17
SEED = 42
CALIB_COUNT = 64

# Calibration clipping percentile.  Measured on this graph (10 val images):
#   MinMax / Entropy -> max box-centre drift 9.50 px and an extra duplicate box
#   Percentile 99.999 -> 6.27 px
#   Percentile 99.99  -> 3.97 px, box counts identical to FP32   <== chosen
#   Percentile 99.9   -> 5.44 px
# MinMax lets a few activation outliers stretch the uint8 scale of the whole
# tensor; clipping the top 0.01% recovers most of that resolution.
CALIB_PERCENTILE = 99.99

# Tail decode layer: the whole /model.23/ subgraph produces box coordinates.
TAIL_MARKER = "/model.23/"

# Node-block policy for FP16: tried in order until the model passes the
# detection-parity acceptance test.  Measured on this graph, keeping the whole
# graph FP16 (stage "none") is both the most accurate AND the fastest variant;
# blocking the /model.23/ decode tail actually *breaks* box localisation
# (23 duplicate boxes instead of 4), so it is only a last-resort fallback.
FP16_BLOCK_STAGES = (
    "none",
    "resize+softmax",
    "tail",
)


def model_facts(path: Path, posix_paths: bool = False) -> dict[str, Any]:
    model = onnx.load(str(path))
    ops = {}
    for node in model.graph.node:
        ops[node.op_type] = ops.get(node.op_type, 0) + 1
    io = []
    for value in list(model.graph.input) + list(model.graph.output):
        tensor = value.type.tensor_type
        io.append(
            {
                "name": value.name,
                "elem_type": tensor.elem_type,
                "dtype": ec_dtype(tensor.elem_type),
                "shape": [d.dim_value if d.HasField("dim_value") else d.dim_param for d in tensor.shape.dim],
            }
        )
    return {
        "path": (
            ec.display_path(path)
            if posix_paths
            else (str(path.relative_to(ec.PROJECT_ROOT)) if path.is_relative_to(ec.PROJECT_ROOT) else str(path))
        ),
        "bytes": path.stat().st_size,
        "size_mb": round(path.stat().st_size / 1_000_000, 3),
        "sha256": ec.sha256_file(path),
        "opset": [(o.domain or "ai.onnx", o.version) for o in model.opset_import],
        "ir_version": model.ir_version,
        "node_count": len(model.graph.node),
        "initializer_count": len(model.graph.initializer),
        "op_count": len(ops),
        "ops": dict(sorted(ops.items(), key=lambda kv: (-kv[1], kv[0]))),
        "io": io,
    }


def ec_dtype(elem_type: int) -> str:
    return {1: "float32", 10: "float16", 2: "uint8", 3: "int8", 6: "int32", 7: "int64"}.get(
        elem_type, f"type_{elem_type}"
    )


def validate(model_path: Path, tolerance: float = 2.0) -> dict[str, Any]:
    """onnx.checker + ORT session smoke test + I/O dtype assertions."""
    import onnxruntime as ort

    model = onnx.load(str(model_path))
    onnx.checker.check_model(model, full_check=True)

    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    inputs = [
        {"name": i.name, "dtype": i.type, "shape": i.shape} for i in session.get_inputs()
    ]
    outputs = [
        {"name": o.name, "dtype": o.type, "shape": o.shape} for o in session.get_outputs()
    ]
    tensor = np.zeros((1, 3, IMGSZ, IMGSZ), dtype=np.float32)
    raw = ec.run_session(session, tensor)
    return {
        "checker": "PASS",
        "ort_session": "OK",
        "inputs": inputs,
        "outputs": outputs,
        "smoke_shape": list(raw.shape),
        "smoke_dtype": str(raw.dtype),
        "smoke_finite": bool(np.isfinite(raw).all()),
        "float32_io": all(i["dtype"] == "tensor(float)" for i in inputs)
        and all(o["dtype"] == "tensor(float)" for o in outputs),
    }


# ----------------------------------------------------------------------
# 1. FP32_sim
# ----------------------------------------------------------------------
def export_fp32_sim(spec: ec.GenerationSpec) -> dict[str, Any]:
    from ultralytics import YOLO

    source_pt = spec.source_pt
    fp32_out = spec.edge_dir / ec.MODEL_NAMES["fp32_sim"]
    spec.edge_dir.mkdir(parents=True, exist_ok=True)
    ec.log(f"[fp32_sim] source: {ec.display_path(source_pt)} (staged into a temp dir so the checkpoint stays pristine)")
    with tempfile.TemporaryDirectory(prefix="edge_export_") as tmp:
        staged = Path(tmp) / "best.pt"
        shutil.copy2(source_pt, staged)
        model = YOLO(str(staged))
        exported = model.export(
            format="onnx",
            imgsz=IMGSZ,
            opset=OPSET,
            simplify=True,
            dynamic=False,
            batch=1,
            device="cpu",
            half=False,
            nms=False,
        )
        exported_path = Path(exported[0] if isinstance(exported, (list, tuple)) else exported)
        if not exported_path.is_file():
            raise RuntimeError(f"ultralytics reported {exported_path} but the file does not exist")
        shutil.move(str(exported_path), fp32_out)

    facts = model_facts(fp32_out, posix_paths=spec.name == "v2")
    facts["validation"] = validate(fp32_out)
    facts["export_args"] = {
        "imgsz": IMGSZ,
        "opset": OPSET,
        "simplify": True,
        "dynamic": False,
        "batch": 1,
        "half": False,
        "nms": False,
        "source": ec.display_path(source_pt),
    }
    ec.log(f"[fp32_sim] {facts['size_mb']} MB | nodes={facts['node_count']} | ops={facts['op_count']} | "
           f"sha256={facts['sha256'][:16]}...")
    return facts


# ----------------------------------------------------------------------
# 2. FP16
# ----------------------------------------------------------------------
def fp16_block_names(model: onnx.ModelProto, stage: str) -> list[str]:
    if stage == "none":
        return []
    if stage == "resize+softmax":
        return [n.name for n in model.graph.node if n.name and n.op_type in {"Resize", "Softmax"}]
    if stage == "tail":
        return [n.name for n in model.graph.node if n.name and TAIL_MARKER in n.name]
    raise ValueError(f"unknown fp16 block stage: {stage}")


def fp16_probe(spec: ec.GenerationSpec, tmp_out: Path) -> dict[str, Any]:
    """Detection-level parity against FP32_sim on the repo-local val images.

    A raw ``max_abs_diff`` is a poor acceptance metric for FP16: it is dominated
    by the coordinate channels of anchors that never become detections (measured
    ~2.9 / 640 px there) while every real detection stays within 0.4 px.  What
    matters is that the *decoded* boxes agree, so that is what is asserted.
    """
    import onnxruntime as ort

    reference = ec.load_session(spec.edge_dir / ec.MODEL_NAMES["fp32_sim"])
    candidate = ort.InferenceSession(str(tmp_out), providers=["CPUExecutionProvider"])
    records: list[dict[str, Any]] = []
    raw_max: list[float] = []
    for path in ec.fp16_probe_images(spec):
        image = ec.cv2.imread(str(path), ec.cv2.IMREAD_COLOR)
        tensor, meta = ec.preprocess_letterbox(image, IMGSZ, ec.PAD_VALUE)
        raw_ref = ec.run_session(reference, tensor)
        raw_cand = ec.run_session(candidate, tensor)
        raw_max.append(float(np.abs(raw_cand.astype(np.float64) - raw_ref.astype(np.float64)).max()))
        dets_ref = ec.postprocess(raw_ref, meta)
        dets_cand = ec.postprocess(raw_cand, meta)
        record = {"image": path.name, "raw_max_abs_diff": raw_max[-1],
                  "reference_boxes": len(dets_ref), "candidate_boxes": len(dets_cand)}
        record.update(ec.match_detections(dets_ref, dets_cand, 0.5))
        records.append(record)

    accepted = all(
        r["candidate_boxes"] == r["reference_boxes"]
        and r["match_rate"] == 1.0
        and r["max_center_dev_px"] <= 3.0
        and r["max_conf_dev"] <= 0.05
        for r in records
    )
    return {
        "probe_images": len(records),
        "raw_max_abs_diff": max(raw_max) if raw_max else None,
        "max_center_dev_px": max(r["max_center_dev_px"] for r in records) if records else None,
        "max_conf_dev": max(r["max_conf_dev"] for r in records) if records else None,
        "box_count_equal": all(r["candidate_boxes"] == r["reference_boxes"] for r in records),
        "accepted": accepted,
        "per_image": records,
    }


def export_fp16(spec: ec.GenerationSpec, stage: str = "none") -> dict[str, Any]:
    from onnxconverter_common import float16

    fp32_out = spec.edge_dir / ec.MODEL_NAMES["fp32_sim"]
    fp16_out = spec.edge_dir / ec.MODEL_NAMES["fp16"]
    model = onnx.load(str(fp32_out))
    # onnxconverter-common 1.16 fails on this graph (``/model.12/Concat``:
    # "inputs has inconsistent type tensor(float16)") because of stale
    # ``value_info`` type annotations copied from the FP32 graph.  Dropping them
    # makes shape inference recompute consistent types; the saved model still
    # passes the official checker with ``full_check=True``.
    model.graph.ClearField("value_info")
    blocked = fp16_block_names(model, stage)
    converted = float16.convert_float_to_float16(
        model, keep_io_types=True, node_block_list=blocked, disable_shape_infer=False
    )
    tmp_out = fp16_out.with_suffix(".tmp.onnx")
    onnx.save(converted, str(tmp_out))
    validation = validate(tmp_out)
    if not validation["float32_io"]:
        tmp_out.unlink(missing_ok=True)
        raise RuntimeError(
            "FP16 model lost its float32 I/O contract: "
            f"inputs={validation['inputs']} outputs={validation['outputs']}"
        )
    parity = fp16_probe(spec, tmp_out)
    if not parity["accepted"]:
        tmp_out.unlink(missing_ok=True)
        return {"block_stage": stage, "blocked_nodes": blocked, "parity": parity, "accepted": False}

    tmp_out.replace(fp16_out)
    facts = model_facts(fp16_out, posix_paths=spec.name == "v2")
    facts["validation"] = validation
    facts["block_stage"] = stage
    facts["blocked_nodes"] = blocked
    facts["blocked_count"] = len(blocked)
    facts["parity"] = parity
    facts["accepted"] = True
    ec.log(f"[fp16] {facts['size_mb']} MB | nodes={facts['node_count']} | blocked={len(blocked)} | "
           f"raw_max_abs={parity['raw_max_abs_diff']:.4f} | center_dev={parity['max_center_dev_px']:.2f}px | "
           f"sha256={facts['sha256'][:16]}...")
    return facts


# ----------------------------------------------------------------------
# 3. INT8 QDQ
# ----------------------------------------------------------------------
def build_calibration_reader(pool: list[dict[str, Any]], input_name: str):
    from onnxruntime.quantization import CalibrationDataReader

    tensors: list[np.ndarray] = []
    for item in pool:
        image = ec.cv2.imread(str(item["path"]), ec.cv2.IMREAD_COLOR)
        if image is None:
            continue
        tensor, _ = ec.preprocess_letterbox(image, IMGSZ, ec.PAD_VALUE)
        tensors.append(tensor)

    class _Reader(CalibrationDataReader):
        def __init__(self) -> None:
            self._iter = iter(tensors)

        def get_next(self):
            tensor = next(self._iter, None)
            return None if tensor is None else {input_name: tensor}

    return _Reader(), len(tensors)


def export_int8(spec: ec.GenerationSpec, calib_count: int = CALIB_COUNT, seed: int = SEED) -> dict[str, Any]:
    from onnxruntime.quantization import (
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )

    fp32_out = spec.edge_dir / ec.MODEL_NAMES["fp32_sim"]
    int8_out = spec.edge_dir / ec.MODEL_NAMES["int8_qdq"]
    model = onnx.load(str(fp32_out))
    input_name = model.graph.input[0].name

    pool = ec.calibration_pool(spec, calib_count, seed)
    reader, used = build_calibration_reader(pool, input_name)
    if spec.name == "v1":
        pool_note = (
            f"{sum(1 for p in pool if 'combined_dataset' in p['source'])} repo-local + "
            f"{sum(1 for p in pool if 'all-maskdataset' in p['source'])} top-up"
        )
        calibration_source = "data/combined_dataset/images/val (4) + all-maskdataset/datasets/images/val top-up"
    else:
        pool_note = "combined_v3/images/test first 20 sorted"
        calibration_source = "E:/graduation_project/all-maskdataset/combined_v3/images/test (first 20 sorted)"
    ec.log(f"[int8] calibration images: {used} real images ({pool_note}), seed={seed}, letterbox 640 pad=114")

    excluded = sorted({node.name for node in model.graph.node if TAIL_MARKER in node.name and node.name})
    ec.log(f"[int8] nodes_to_exclude: {len(excluded)} FP32 nodes under {TAIL_MARKER}")

    tmp_out = int8_out.with_suffix(".tmp.onnx")
    quantize_static(
        model_input=str(fp32_out),
        model_output=str(tmp_out),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        reduce_range=False,
        calibrate_method=CalibrationMethod.Percentile,
        nodes_to_exclude=excluded,
        extra_options={"CalibPercentile": CALIB_PERCENTILE},
    )
    validation = validate(tmp_out, tolerance=2.0)
    tmp_out.replace(int8_out)

    facts = model_facts(int8_out, posix_paths=spec.name == "v2")
    facts["validation"] = validation
    facts["quantisation"] = {
        "method": "onnxruntime.quantization.quantize_static",
        "quant_format": "QDQ",
        "activation_type": "QUInt8",
        "weight_type": "QInt8",
        "per_channel": True,
        "reduce_range": False,
        "calibrate_method": "Percentile",
        "calib_percentile": CALIB_PERCENTILE,
        "calibration_images": used,
        "calibration_seed": seed,
        "calibration_source": calibration_source,
        "nodes_to_exclude": excluded,
        "nodes_to_exclude_count": len(excluded),
        "calibration_method_sweep": (
            "MinMax/Entropy -> 9.50 px centre drift + 1 duplicate box; P99.999 -> 6.27 px; "
            "P99.9 -> 5.44 px; Conv-only -> 6.66-7.03 px; P99.99 -> 3.97 px with FP32-identical box counts"
            if spec.name == "v1"
            else "Phase 2 sweep on v1 (historical): P99.99 selected; not re-swept in Phase 8"
        ),
    }
    ec.log(f"[int8] {facts['size_mb']} MB | nodes={facts['node_count']} | excluded={len(excluded)} | "
           f"sha256={facts['sha256'][:16]}...")
    return facts


# ----------------------------------------------------------------------
# 4. opset=12 probe (read-only, no artifact kept)
# ----------------------------------------------------------------------
def probe_opset12(spec: ec.GenerationSpec) -> dict[str, Any]:
    from ultralytics import YOLO

    source_pt = spec.source_pt
    fp32_out = spec.edge_dir / ec.MODEL_NAMES["fp32_sim"]
    result: dict[str, Any] = {"opset": 12, "source": ec.display_path(source_pt)}
    with tempfile.TemporaryDirectory(prefix="opset12_probe_") as tmp:
        staged = Path(tmp) / "best.pt"
        shutil.copy2(source_pt, staged)
        try:
            model = YOLO(str(staged))
            exported = model.export(
                format="onnx", imgsz=IMGSZ, opset=12, simplify=True, dynamic=False,
                batch=1, device="cpu", half=False, nms=False,
            )
            path = Path(exported[0] if isinstance(exported, (list, tuple)) else exported)
            onnx.checker.check_model(onnx.load(str(path)))
            facts = model_facts(path, posix_paths=spec.name == "v2")
            session = ec.load_session(path)
            raw = ec.run_session(session, np.zeros((1, 3, IMGSZ, IMGSZ), dtype=np.float32))
            result.update({
                "status": "OK",
                "valid_onnx": True,
                "ort_session": "OK",
                "output_shape": list(raw.shape),
                "opset_after": facts["opset"],
                "node_count": facts["node_count"],
                "op_count": facts["op_count"],
            })
            # Optional numeric cross-check against the opset-17 reference.
            if fp32_out.is_file():
                image_path = ec.fp16_probe_images(spec)[0]
                image = ec.cv2.imread(str(image_path), ec.cv2.IMREAD_COLOR)
                tensor, _ = ec.preprocess_letterbox(image, IMGSZ, ec.PAD_VALUE)
                raw12 = ec.run_session(session, tensor)
                raw17 = ec.run_session(ec.load_session(fp32_out), tensor)
                result["max_abs_diff_vs_fp32_sim"] = float(
                    np.abs(raw12.astype(np.float64) - raw17.astype(np.float64)).max()
                )
                result["numeric_input"] = (
                    "seed=42 val image, letterbox 640 pad=114"
                    if spec.name == "v1"
                    else f"{ec.display_path(image_path)}, letterbox 640 pad=114"
                )
        except Exception as exc:  # noqa: BLE001 - the probe records failures verbatim
            result.update({
                "status": "FAILED",
                "valid_onnx": False,
                "error_type": type(exc).__name__,
                "error": str(exc)[:2000],
            })
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generation", choices=("v1", "v2"), default="v1")
    parser.add_argument("--skip-fp32", action="store_true")
    parser.add_argument("--skip-fp16", action="store_true")
    parser.add_argument("--skip-int8", action="store_true")
    parser.add_argument("--skip-opset12", action="store_true")
    parser.add_argument("--probe-opset12-only", action="store_true")
    parser.add_argument("--calib-count", type=int, default=CALIB_COUNT)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)
    spec = ec.get_generation(args.generation)
    report_out = spec.edge_dir / "export_report.json"
    fp32_out = spec.edge_dir / ec.MODEL_NAMES["fp32_sim"]

    if not spec.source_pt.is_file():
        ec.warn(f"[ERROR] missing single source checkpoint: {spec.source_pt}")
        return 1

    report: dict[str, Any] = {
        "source": {
            "path": ec.display_path(spec.source_pt),
            "bytes": spec.source_pt.stat().st_size,
            "sha256": ec.sha256_file(spec.source_pt),
        },
        "environment": {},
        "models": {},
    }
    if spec.name == "v2":
        report["generation"] = "v2"
    try:
        import onnxslim

        report["environment"]["onnxslim"] = getattr(onnxslim, "__version__", "unknown")
    except Exception:  # noqa: BLE001
        report["environment"]["onnxslim"] = "missing"
    try:
        import onnxconverter_common

        report["environment"]["onnxconverter_common"] = getattr(onnxconverter_common, "__version__", "unknown")
    except Exception:  # noqa: BLE001
        report["environment"]["onnxconverter_common"] = "missing"
    import onnxruntime

    report["environment"]["onnxruntime"] = onnxruntime.__version__
    report["environment"]["onnx"] = onnx.__version__

    if args.probe_opset12_only:
        probe = probe_opset12(spec)
        ec.log(f"[opset12] status={probe['status']} "
               f"max_abs_diff_vs_fp32_sim={probe.get('max_abs_diff_vs_fp32_sim')}")
        report_out.parent.mkdir(parents=True, exist_ok=True)
        existing: dict[str, Any] = {}
        if report_out.is_file():
            try:
                existing = json.loads(report_out.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                existing = {}
        existing["opset12_probe"] = probe
        report_out.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
        if spec.name == "v2":
            names = [ec.MODEL_NAMES[name] for name in ("fp32_sim", "fp16", "int8_qdq") if (spec.edge_dir / ec.MODEL_NAMES[name]).is_file()]
            names.append(report_out.name)
            if (spec.edge_dir / "eval_report.json").is_file():
                names.append("eval_report.json")
            ec.write_sha256_manifest(spec.edge_dir, names)
        return 0

    if not args.skip_fp32 or not fp32_out.is_file():
        report["models"]["fp32_sim"] = export_fp32_sim(spec)

    if not args.skip_fp16:
        attempts: list[dict[str, Any]] = []
        chosen = None
        for stage in FP16_BLOCK_STAGES:
            facts = export_fp16(spec, stage)
            attempts.append(
                {
                    "stage": stage,
                    "accepted": bool(facts.get("accepted")),
                    "blocked_count": len(facts.get("blocked_nodes", [])),
                    "parity": facts.get("parity"),
                }
            )
            if facts.get("accepted"):
                chosen = facts
                break
            ec.warn(f"[fp16] stage '{stage}' rejected by detection parity")
        if chosen is None:
            ec.warn("[ERROR] no FP16 variant met the detection-parity acceptance test")
            return 1
        chosen["attempts"] = attempts
        report["models"]["fp16"] = chosen

    if not args.skip_int8:
        report["models"]["int8_qdq"] = export_int8(spec, args.calib_count, args.seed)

    if not args.skip_opset12:
        report["opset12_probe"] = probe_opset12(spec)
        ec.log(f"[opset12] status={report['opset12_probe']['status']}")

    # A partial run (--skip-*) must not erase results produced by an earlier run.
    if report_out.is_file():
        try:
            existing = json.loads(report_out.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = {}
        report["models"] = {**existing.get("models", {}), **report["models"]}
        if "opset12_probe" not in report and "opset12_probe" in existing:
            report["opset12_probe"] = existing["opset12_probe"]

    spec.edge_dir.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    ec.log(f"[report] wrote {report_out.relative_to(ec.PROJECT_ROOT)}")
    if spec.name == "v2":
        names = [ec.MODEL_NAMES[name] for name in ("fp32_sim", "fp16", "int8_qdq") if (spec.edge_dir / ec.MODEL_NAMES[name]).is_file()]
        names.append(report_out.name)
        if (spec.edge_dir / "eval_report.json").is_file():
            names.append("eval_report.json")
        manifest = ec.write_sha256_manifest(spec.edge_dir, names)
        ec.log(f"[manifest] wrote {manifest.relative_to(ec.PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
