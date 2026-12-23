#!/usr/bin/env python
"""Export Exp0/Exp2 to ONNX and measure the GAM edge-side cost (CPU EP proxy).

The target deployment is ONNX Runtime Web (WASM), so a desktop CPU EP timing is
only a proxy for relative cost; it is still useful to expose the GAM overhead
in model size and latency without training.

Outputs:
    runs/trackA_ablation/onnx/Exp0_Baseline.onnx
    runs/trackA_ablation/onnx/Exp2_GAM.onnx
    runs/trackA_ablation/onnx/gam_onnx_cost.json

Usage:
    python scripts/audit_gam_onnx_cost.py
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

OUT = PROJECT_ROOT / "runs" / "trackA_ablation" / "onnx"


def export_one(exp: int, imgsz: int, opset: int) -> Path:
    import shutil
    from scripts.run_trackA_ablations import build_model, EXP_NAMES

    model = build_model(exp, "p5")
    model.model.eval()
    produced = model.export(format="onnx", imgsz=imgsz, opset=opset,
                            simplify=True, dynamic=False, device="cpu")
    src = Path(produced)
    OUT.mkdir(parents=True, exist_ok=True)
    dst = OUT / f"{EXP_NAMES[exp]}.onnx"
    if src.resolve() != dst.resolve():
        shutil.move(str(src), str(dst))
    print(f"  [export] {EXP_NAMES[exp]} -> {dst}  ({dst.stat().st_size / 1024 / 1024:.2f} MiB)")
    return dst


def bench_ort(path: Path, imgsz: int, runs: int = 20, warmup: int = 5):
    import numpy as np
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    name = inp.name
    shape = [1, 3, imgsz, imgsz]
    x = np.random.randn(*shape).astype(np.float32)
    for _ in range(warmup):
        sess.run(None, {name: x})
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {name: x})
        times.append((time.perf_counter() - t0) * 1000.0)
    return {
        "median_ms": statistics.median(times),
        "mean_ms": statistics.mean(times),
        "p90_ms": sorted(times)[int(0.9 * len(times)) - 1],
        "runs": runs,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--runs", type=int, default=20)
    args = ap.parse_args(argv)

    print("=" * 78)
    print("GAM ONNX EDGE-COST PROBE  (CPU EP proxy; target is ORT Web/WASM)")
    print("=" * 78)
    rows = []
    for exp in (0, 2):
        path = export_one(exp, args.imgsz, args.opset)
        row = {
            "exp": exp,
            "name": "Exp0_Baseline" if exp == 0 else "Exp2_GAM",
            "onnx": str(path),
            "size_mib": path.stat().st_size / 1024 / 1024,
        }
        row.update(bench_ort(path, args.imgsz, runs=args.runs))
        rows.append(row)
        print(f"  [ort-cpu] {row['name']}: median={row['median_ms']:.1f} ms  "
              f"mean={row['mean_ms']:.1f} ms  p90={row['p90_ms']:.1f} ms  size={row['size_mib']:.2f} MiB")

    if len(rows) == 2:
        base, gam = rows
        print("\n  -- GAM overhead --")
        print(f"    size : {base['size_mib']:.2f} -> {gam['size_mib']:.2f} MiB "
              f"({(gam['size_mib'] / base['size_mib'] - 1) * 100:+.1f}%)")
        print(f"    ORT CPU latency : {base['median_ms']:.1f} -> {gam['median_ms']:.1f} ms "
              f"({(gam['median_ms'] / base['median_ms'] - 1) * 100:+.1f}%)")
        print("    Note: desktop CPU EP is a relative proxy only; browser WASM/mobile")
        print("          timings must be re-measured in edge-web before the defence.")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "gam_onnx_cost.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2),
                                           encoding="utf-8")
    print(f"\n[json] {OUT / 'gam_onnx_cost.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
