#!/usr/bin/env python
"""Legacy entry point for the YOLOv11n mask-detection ONNX export.

DEPRECATED -- kept only so existing muscle memory / scripts keep working.
All real export logic now lives in ``scripts/export_edge_onnx.py``, which is the
single supported way to (re)produce the Phase-2 edge artifacts:

    artifacts/edge/yolo11n_mask_fp32_sim.onnx   opset 17, simplify=True
    artifacts/edge/yolo11n_mask_fp16.onnx       FP16 weights, float32 I/O
    artifacts/edge/yolo11n_mask_int8_qdq.onnx   QDQ static quantisation

What was wrong with the previous version (fixed here):
  * ``model_path`` pointed at ``runs/yolov11_mask_detection/custom_v2_accum/
    weights/best.pt``, which no longer exists -> the script silently did
    nothing (it printed a warning and returned 0).
  * it declared ``opset=12`` while every valid artifact in this repo is
    opset 17, so any output it produced was invisible to the rest of the
    pipeline's checks.

The single source of truth for the weights is ``artifacts/source/best.pt``
(SHA256 recorded in ``artifacts/source/MANIFEST.sha256``).

Usage
-----
    python scripts/export_yolov11n_onnx.py            # == export_edge_onnx.py
    python scripts/export_yolov11n_onnx.py --skip-int8
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

SOURCE_PT = PROJECT_ROOT / "artifacts" / "source" / "best.pt"


def register_custom_modules() -> None:
    """Register project-specific modules so older checkpoints still load.

    Not required by ``artifacts/source/best.pt`` (plain YOLO11n backbone), but
    harmless and keeps this shim usable for the GAM variants under ``runs/``.
    """
    try:
        import ultralytics.nn.modules.block
        import ultralytics.nn.tasks

        from models.modules.attention import GAMAttention

        setattr(ultralytics.nn.modules.block, "GAMAttention", GAMAttention)
        setattr(ultralytics.nn.tasks, "GAMAttention", GAMAttention)
    except Exception as exc:  # noqa: BLE001 - optional convenience only
        print(f"[info] GAMAttention not registered ({type(exc).__name__}: {exc}) - "
              f"fine for artifacts/source/best.pt")


def main(argv: list[str] | None = None) -> int:
    print("[deprecated] scripts/export_yolov11n_onnx.py now delegates to "
          "scripts/export_edge_onnx.py (opset 17, simplify=True, dynamic=False).")
    if not SOURCE_PT.is_file():
        print(f"[ERROR] missing single source checkpoint: {SOURCE_PT}", file=sys.stderr)
        return 1
    register_custom_modules()

    from export_edge_onnx import main as export_main

    return export_main(argv)


if __name__ == "__main__":
    sys.exit(main())
