#!/usr/bin/env python
"""ONNX model inspector / validator for the mask-detection project.

Replaces the old hard-coded ``E:\\...`` script.  It performs structural checks
with the official ONNX checker, reports graph statistics (size, SHA256, opset,
node count, operator mix, shape chain, I/O signature) and can optionally verify
numerical alignment against the original PyTorch checkpoint.

Shape-chain analysis
--------------------
``Shape`` / ``Gather`` / ``Slice`` are classified per node instead of being
counted by operator type:

* ``Shape`` is a *seed*: it reads a runtime tensor shape.
* Any value derived from a seed (``Gather(Shape)``, ``Mul(Gather, c)``, ...) is
  tainted, and is tracked transitively.
* A ``Slice`` is **dynamic** only when its ``starts``/``ends``/``axes``/``steps``
  inputs are tainted or non-constant.  A ``Slice`` whose parameters are all
  initialisers/``Constant`` outputs is reported separately as a
  **constant-parameter Slice** (it is static work, not a dynamic-shape branch).

Usage
-----
    python check_onnx.py --model weights/best.onnx
    python check_onnx.py --model weights/best.onnx --pt weights/best.pt
    python check_onnx.py --model artifacts/edge/yolo11n_mask_fp16.onnx \
        --pt artifacts/source/best.pt --tolerance 0.05
    python check_onnx.py --model artifacts/edge/yolo11n_mask_fp32_sim.onnx \
        --pt artifacts/source/best.pt --image artifacts/golden/sample.jpg
    python check_onnx.py --model weights/best.onnx --json out/report.json

Exit codes
----------
    0  model parsed, passed ``onnx.checker.check_model`` and -- when ``--pt`` was
       supplied -- the PyTorch alignment verdict is ``ALIGNED``
    1  model missing / unreadable / invalid, or (with ``--pt``) the alignment
       verdict is ``MISMATCH``, hit a shape mismatch, or could not be computed
    2  bad command line usage
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import onnx

# Operator whose output depends on a *runtime* tensor shape (dynamic seed).
DYNAMIC_SEED_OPS = ("Shape", "NonZero", "Size")

# Operators reported / classified as part of a shape chain.
CHAIN_OPS = ("Shape", "Gather", "Slice")

# Two exports of the same checkpoint should agree well below this level on CPU.
# Outputs are pixel coordinates in the 640x640 input frame, so 1e-2 is a tight
# bound for float32 re-association differences (measured: ~2.7e-3).  Callers
# comparing quantised models pass a looser value via ``--tolerance``.
DEFAULT_TOLERANCE = 1e-2

# Letterbox geometry used when a real image is fed through ``--image``.
LETTERBOX_SIZE = 640
LETTERBOX_PAD = 114

# onnx.TensorProto.DataType -> numpy-ish dtype name
DTYPE_NAMES = {
    1: "float32", 2: "uint8", 3: "int8", 4: "uint16", 5: "int16", 6: "int32",
    7: "int64", 8: "string", 9: "bool", 10: "float16", 11: "float64",
    12: "uint32", 13: "uint64", 14: "complex64", 15: "complex128", 16: "bfloat16",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fmt_dims(dims: list[Any]) -> str:
    """Render a shape, marking symbolic (dynamic) dimensions."""
    rendered = []
    for dim in dims:
        if dim is None or dim == "":
            rendered.append("?")
        elif isinstance(dim, str):
            rendered.append(f"{dim}(dyn)")
        else:
            rendered.append(str(dim))
    return "[" + ", ".join(rendered) + "]"


def describe_io(graph: onnx.GraphProto):
    """Return (inputs, outputs) as plain dicts."""
    result = []
    for values in (graph.input, graph.output):
        entry = []
        for value in values:
            tensor = value.type.tensor_type
            dtype = DTYPE_NAMES.get(tensor.elem_type, f"type_{tensor.elem_type}")
            dims = [d.dim_value if d.HasField("dim_value") else (d.dim_param or None) for d in tensor.shape.dim]
            entry.append({"name": value.name, "dtype": dtype, "shape": dims, "shape_text": fmt_dims(dims)})
        result.append(entry)
    return result[0], result[1]


def has_dynamic_dims(io_entries) -> bool:
    return any(any(isinstance(d, str) or d is None for d in item["shape"]) for item in io_entries)


# ----------------------------------------------------------------------
# Shape-chain (dynamic shape) analysis
# ----------------------------------------------------------------------
def analyze_shape_chain(graph: onnx.GraphProto) -> dict[str, Any]:
    """Classify every Shape/Gather/Slice node as truly dynamic or static.

    A value is *tainted* when it derives from a runtime shape query
    (``Shape``/``NonZero``/``Size``).  Taint is propagated transitively through
    the topologically sorted node list.  ``Slice`` classification only looks at
    its control inputs (``starts``/``ends``/``axes``/``steps``) -- slicing a
    normal activation with constant indices is static work, not a dynamic-shape
    branch.
    """
    const_names = {item.name for item in graph.initializer}
    const_names |= {out for node in graph.node if node.op_type == "Constant" for out in node.output}

    producer: dict[str, onnx.NodeProto] = {}
    for node in graph.node:
        for out in node.output:
            producer[out] = node

    def trace(name: str, depth: int = 0) -> str:
        """Short producer chain, e.g. ``/model.23/Gather <- Shape``."""
        parts: list[str] = []
        current = name
        seen: set[str] = set()
        while depth < 6 and current and current not in seen:
            seen.add(current)
            node = producer.get(current)
            if node is None:
                break
            parts.append(node.op_type)
            depth += 1
            if node.op_type in DYNAMIC_SEED_OPS:
                break
            current = node.input[0] if node.input else ""
        return " <- ".join([name] + parts) if parts else name

    tainted: set[str] = set()
    records: list[dict[str, Any]] = []
    taint_sinks: list[str] = []

    for node in graph.node:  # ONNX guarantees topological order
        live_inputs = [name for name in node.input if name]
        tainted_inputs = [name for name in live_inputs if name in tainted]

        if node.op_type in DYNAMIC_SEED_OPS:
            node_dynamic = True
            reason = f"seed: runtime shape of {live_inputs[0] if live_inputs else '<none>'}"
        else:
            node_dynamic = bool(tainted_inputs)
            reason = ""
            if node_dynamic:
                reason = "derived from " + ", ".join(trace(name) for name in tainted_inputs[:2])

        if node.op_type in CHAIN_OPS:
            if node.op_type == "Shape":
                dynamic, why = True, reason
            elif node.op_type == "Gather":
                # dynamic when it indexes a tainted (shape-derived) tensor,
                # or when its own index input is itself runtime-derived.
                dynamic = bool(tainted_inputs)
                why = reason if dynamic else "constant data + constant indices"
            else:  # Slice -- only control inputs decide
                control = [name for name in node.input[1:] if name]
                dynamic_inputs = [name for name in control if name in tainted]
                dynamic = bool(dynamic_inputs)
                if dynamic:
                    why = "control inputs from " + ", ".join(trace(name) for name in dynamic_inputs[:2])
                elif not control:
                    dynamic, why = False, "no control inputs (full-range slice)"
                else:
                    unresolved = [name for name in control if name not in const_names]
                    if unresolved:
                        dynamic = True
                        why = "non-constant control input(s): " + ", ".join(unresolved)
                    else:
                        why = "all control inputs are constants"
            records.append({
                "name": node.name,
                "op": node.op_type,
                "dynamic": dynamic,
                "reason": why,
                "inputs": live_inputs,
            })

        if node_dynamic:
            tainted.update(node.output)
        elif node.op_type not in CHAIN_OPS and tainted_inputs:
            taint_sinks.append(node.name)

    dynamic_by_op = {op: [rec["name"] for rec in records if rec["op"] == op and rec["dynamic"]] for op in CHAIN_OPS}
    static_slice = [rec["name"] for rec in records if rec["op"] == "Slice" and not rec["dynamic"]]
    static_gather = [rec["name"] for rec in records if rec["op"] == "Gather" and not rec["dynamic"]]
    dynamic_count = sum(len(v) for v in dynamic_by_op.values())

    return {
        "records": records,
        "dynamic_nodes": dynamic_by_op,
        "dynamic_node_count": dynamic_count,
        "has_dynamic_chain": dynamic_count > 0,
        "constant_param_slices": static_slice,
        "constant_index_gathers": static_gather,
        "taint_sinks": taint_sinks,
    }


def inspect_model(model_path: Path) -> dict[str, Any]:
    """Load ``model_path`` and collect all structural facts."""
    info: dict[str, Any] = {"path": str(model_path)}
    if not model_path.is_file():
        raise FileNotFoundError(f"model not found: {model_path}")

    info["bytes"] = model_path.stat().st_size
    info["size_mb"] = info["bytes"] / 1_000_000
    info["size_mib"] = info["bytes"] / (1024 * 1024)
    info["sha256"] = sha256_file(model_path)

    model = onnx.load(str(model_path))  # raises on corrupt protobuf
    info["load"] = "ok"

    # Official checker: shape inference + full graph validation.
    onnx.checker.check_model(model, full_check=True)
    info["checker"] = "PASS"

    info["ir_version"] = model.ir_version
    info["opset"] = [
        {"domain": (entry.domain or "ai.onnx"), "version": entry.version}
        for entry in model.opset_import
    ]
    info["producer"] = f"{model.producer_name} {model.producer_version}".strip()
    info["metadata"] = {item.key: item.value for item in model.metadata_props}

    inputs, outputs = describe_io(model.graph)
    info["inputs"] = inputs
    info["outputs"] = outputs
    info["dynamic_io"] = has_dynamic_dims(inputs + outputs)

    nodes = list(model.graph.node)
    info["node_count"] = len(nodes)
    info["initializer_count"] = len(model.graph.initializer)
    ops = Counter(node.op_type for node in nodes)
    info["op_count"] = len(ops)
    info["ops"] = dict(sorted(ops.items(), key=lambda kv: (-kv[1], kv[0])))

    chain = analyze_shape_chain(model.graph)
    info["shape_chain"] = chain
    # Backwards-compatible flat keys (Phase 1 report consumers).
    info["dynamic_nodes"] = chain["dynamic_nodes"]
    info["dynamic_node_count"] = chain["dynamic_node_count"]
    info["has_dynamic_chain"] = chain["has_dynamic_chain"]
    info["constant_param_slices"] = chain["constant_param_slices"]
    info["constant_index_gathers"] = chain["constant_index_gathers"]
    return info


def print_report(info: dict[str, Any]) -> None:
    line = "=" * 68
    print(line)
    print(" ONNX MODEL CHECK")
    print(line)
    print(f"[path]            {info['path']}")
    print(f"[file size]       {info['size_mb']:.2f} MB ({info['size_mib']:.3f} MiB, {info['bytes']:,} bytes)")
    print(f"[sha256]          {info['sha256']}")
    print(f"[onnx.load]       {info['load']}")
    print(f"[checker]         {info['checker']}")
    print(f"[ir_version]      {info['ir_version']}")
    print(f"[opset]           " + ", ".join(f"{o['domain']}={o['version']}" for o in info["opset"]))
    print(f"[producer]        {info['producer'] or 'n/a'}")
    if info["metadata"]:
        for key, value in info["metadata"].items():
            print(f"[metadata]        {key} = {value}")
    for kind in ("inputs", "outputs"):
        for item in info[kind]:
            print(f"[{kind[:-1]:<14}]   {item['name']}: {item['dtype']} {item['shape_text']}")
    print(f"[total nodes]     {info['node_count']}")
    print(f"[initializers]    {info['initializer_count']}")
    print(f"[unique ops]      {info['op_count']}")
    op_line = ", ".join(f"{name} {count}" for name, count in info["ops"].items())
    print(f"[operators]       {op_line}")

    chain = info["shape_chain"]
    for op in CHAIN_OPS:
        names = chain["dynamic_nodes"][op]
        label = f"[{op + ' nodes':<15}]"
        print(f"{label}   {len(names)}" + (f"  {names}" if names else ""))

    const_slice = info["constant_param_slices"]
    const_gather = info["constant_index_gathers"]
    print(f"[const-param Slice] {len(const_slice)}" + (f"  {const_slice}" if const_slice else ""))
    print(f"[const-idx Gather]  {len(const_gather)}" + (f"  {const_gather}" if const_gather else ""))
    print(f"[dynamic chain]   {'YES' if info['has_dynamic_chain'] else 'NO'} "
          f"({info['dynamic_node_count']} truly dynamic node(s) of type {'/'.join(CHAIN_OPS)})")
    for rec in chain["records"]:
        if rec["dynamic"]:
            print(f"[  dynamic]       {rec['op']:<7} {rec['name']}  ({rec['reason']})")
    for rec in chain["records"]:
        if not rec["dynamic"]:
            print(f"[  static ]       {rec['op']:<7} {rec['name']}  ({rec['reason']})")
    if info["dynamic_io"]:
        print("[dynamic I/O]     YES - at least one symbolic dimension in inputs/outputs")
    else:
        print("[dynamic I/O]     NO - all I/O dimensions are static")
    print(line)


# ----------------------------------------------------------------------
# PyTorch alignment
# ----------------------------------------------------------------------
def load_image_tensor(
    image_path: Path,
    size: int = LETTERBOX_SIZE,
    pad_value: int = LETTERBOX_PAD,
) -> tuple[Any, dict[str, Any]]:
    """Load a real image as a ``[0, 1]`` NCHW float32 tensor (letterbox 640).

    Mirrors the deployment preprocessing contract: RGB, ``/255.0``, NCHW,
    aspect-preserving resize + ``pad=114`` grey border.
    """
    import cv2
    import numpy as np

    raw = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if raw is None:
        raise FileNotFoundError(f"image not readable: {image_path}")

    height, width = raw.shape[:2]
    ratio = min(size / width, size / height)
    new_w, new_h = int(round(width * ratio)), int(round(height * ratio))
    resized = cv2.resize(raw, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_x, pad_y = (size - new_w) / 2.0, (size - new_h) / 2.0
    canvas = np.full((size, size, 3), pad_value, dtype=np.uint8)
    left, top = int(round(pad_x - 0.1)), int(round(pad_y - 0.1))
    canvas[top:top + new_h, left:left + new_w] = resized

    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = np.ascontiguousarray(np.transpose(rgb, (2, 0, 1))[None])
    meta = {
        "path": str(image_path),
        "width": width,
        "height": height,
        "size": size,
        "pad_value": pad_value,
        "scale": ratio,
        "pad_x": pad_x,
        "pad_y": pad_y,
    }
    return tensor, meta


def align_with_pt(
    model_path: Path,
    pt_path: Path,
    tensor: Any | None = None,
    input_desc: str = "seed=42 randn [1,3,640,640] float32",
    tolerance: float = DEFAULT_TOLERANCE,
) -> dict[str, Any]:
    """Compare the ONNX raw output against the PyTorch checkpoint on one input."""
    import numpy as np
    import onnxruntime as ort
    import torch
    from ultralytics import YOLO

    result: dict[str, Any] = {
        "pt_path": str(pt_path),
        "input": input_desc,
        "tolerance": tolerance,
    }
    if not pt_path.is_file():
        raise FileNotFoundError(f"pt checkpoint not found: {pt_path}")

    if tensor is None:
        # Deterministic input so the comparison is reproducible run-to-run.
        # torch.randn (not numpy) keeps the values comparable with earlier reports.
        torch.manual_seed(42)
        tensor = torch.randn(1, 3, 640, 640, dtype=torch.float32).numpy()
    tensor = np.ascontiguousarray(tensor, dtype=np.float32)

    net = YOLO(str(pt_path)).model
    net.eval()
    net.fuse()  # ONNX export folds BN into Conv, so fuse the reference too
    with torch.no_grad():
        out = net(torch.from_numpy(tensor))
    pt_out = out[0] if isinstance(out, (tuple, list)) else out
    pt_out = pt_out.detach().cpu().numpy()

    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    onnx_out = session.run(None, {input_name: tensor})[0]

    result["pt_output_shape"] = list(pt_out.shape)
    result["onnx_output_shape"] = list(onnx_out.shape)
    if pt_out.shape != onnx_out.shape:
        result["comparable"] = False
        result["max_abs_diff"] = None
        result["mse"] = None
        result["verdict"] = "SHAPE MISMATCH"
        return result

    diff = np.abs(pt_out.astype(np.float64) - onnx_out.astype(np.float64))
    result["comparable"] = True
    result["max_abs_diff"] = float(diff.max())
    result["mean_abs_diff"] = float(diff.mean())
    result["mse"] = float(np.mean((pt_out.astype(np.float64) - onnx_out.astype(np.float64)) ** 2))
    result["verdict"] = "ALIGNED" if result["max_abs_diff"] <= tolerance else "MISMATCH"
    return result


def print_alignment(result: dict[str, Any]) -> None:
    print(f" PyTorch ALIGNMENT (input: {result.get('input')})")
    print(f"[pt path]         {result['pt_path']}")
    print(f"[pt output]       {result.get('pt_output_shape')}")
    print(f"[onnx output]     {result.get('onnx_output_shape')}")
    if result.get("comparable"):
        print(f"[max_abs_diff]    {result['max_abs_diff']:.6e}")
        print(f"[mean_abs_diff]   {result['mean_abs_diff']:.6e}")
        print(f"[mse]             {result['mse']:.6e}")
    print(f"[alignment]       {result['verdict']} (tolerance {result['tolerance']:g})")
    print("=" * 68)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate an ONNX model and optionally compare it with its PyTorch checkpoint.",
    )
    parser.add_argument("--model", required=True, help="path to the .onnx model (required)")
    parser.add_argument("--pt", default=None, help="optional .pt checkpoint for numerical alignment")
    parser.add_argument(
        "--tolerance",
        type=float,
        default=DEFAULT_TOLERANCE,
        help=f"max_abs_diff threshold for the ALIGNED verdict (default {DEFAULT_TOLERANCE:g})",
    )
    parser.add_argument(
        "--image",
        default=None,
        help="optional image file used instead of randn for alignment "
             "(loaded as RGB, /255.0, NCHW, letterbox 640 pad=114 -> [0,1] tensor)",
    )
    parser.add_argument("--json", dest="json_out", default=None, help="write the collected facts to a JSON file")
    args = parser.parse_args(argv)

    model_path = Path(args.model).expanduser()
    try:
        info = inspect_model(model_path)
    except FileNotFoundError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 - report any decode/checker failure
        print(f"[ERROR] invalid ONNX model: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print_report(info)

    exit_code = 0
    if args.pt:
        tensor = None
        input_desc = "seed=42 randn [1,3,640,640] float32"
        if args.image:
            try:
                tensor, meta = load_image_tensor(Path(args.image).expanduser())
            except Exception as exc:  # noqa: BLE001
                print(f"[ERROR] cannot load --image: {type(exc).__name__}: {exc}", file=sys.stderr)
                return 1
            input_desc = (f"image {meta['path']} ({meta['width']}x{meta['height']}) -> "
                          f"letterbox {meta['size']} pad={meta['pad_value']} RGB /255 NCHW")
            info["alignment_image"] = meta

        try:
            alignment = align_with_pt(
                model_path,
                Path(args.pt).expanduser(),
                tensor=tensor,
                input_desc=input_desc,
                tolerance=args.tolerance,
            )
        except Exception as exc:  # noqa: BLE001 - optional dependency / checkpoint issue
            print(f"[WARN] PyTorch alignment skipped: {type(exc).__name__}: {exc}", file=sys.stderr)
            alignment = {"error": f"{type(exc).__name__}: {exc}", "verdict": "ERROR", "tolerance": args.tolerance}
        else:
            print_alignment(alignment)
        info["alignment"] = alignment

        if alignment.get("verdict") != "ALIGNED":
            print(
                f"[FAIL] alignment verdict is {alignment.get('verdict')!r}, expected 'ALIGNED' "
                f"(tolerance {args.tolerance:g})",
                file=sys.stderr,
            )
            exit_code = 1

    if args.json_out:
        out_path = Path(args.json_out).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[json] wrote {out_path}")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
