#!/usr/bin/env python
"""Read-only truth audit for artifacts/source/best.pt.

This script NEVER writes to the checkpoint or the model package. It only loads
the checkpoint with torch.load(..., weights_only=False) and prints facts:

  * SHA256 / size / mtime
  * model.names (id -> name)
  * model.yaml, top-level layer inventory and full module-type histogram
  * Detect head: number of levels, strides, nc, reg_max
  * parameters (unfused + fused) and GFLOPs @ 640
  * checkpoint epoch / best_fitness / optimizer / ema / embedded train history
  * explicit answers: GAM? custom attention? P2 stride-4 head?

Usage:
    python scripts/audit_model_truth.py
    python scripts/audit_model_truth.py --json-out runs/audit_trackA/model_truth.json
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CKPT = PROJECT_ROOT / "artifacts" / "source" / "best.pt"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fmt_ts(ts: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts))


def human(n: int) -> str:
    return f"{n:,}"


def module_histogram(model, leaves_only: bool = True) -> dict[str, int]:
    """Count module classes (optionally only leaf modules, skipping containers)."""
    hist: collections.Counter[str] = collections.Counter()
    for m in model.modules():
        if leaves_only and len(list(m.children())) > 0:
            continue
        hist[type(m).__name__] += 1
    return dict(sorted(hist.items(), key=lambda kv: (-kv[1], kv[0])))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--json-out", default=None, help="optional path to write a JSON summary")
    args = ap.parse_args(argv)

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_file():
        print(f"[ERROR] checkpoint not found: {ckpt_path}", file=sys.stderr)
        return 1

    import torch
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import get_flops

    print("=" * 78)
    print("AUDIT MODEL TRUTH  (read-only)")
    print("=" * 78)
    stat = ckpt_path.stat()
    print(f"checkpoint      : {ckpt_path}")
    print(f"size            : {stat.st_size:,} bytes ({stat.st_size / 1024 / 1024:.2f} MiB)")
    print(f"mtime           : {fmt_ts(stat.st_mtime)}")
    print(f"sha256          : {sha256(ckpt_path)}")

    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    print(f"checkpoint keys : {sorted(ck.keys())}")
    print(f"ckpt date       : {ck.get('date')}")
    print(f"ckpt version    : {ck.get('version')}")
    print(f"ckpt epoch      : {ck.get('epoch')}")
    print(f"ckpt best_fit   : {ck.get('best_fitness')}")
    print(f"optimizer saved : {ck.get('optimizer') is not None}")
    print(f"scaler saved    : {ck.get('scaler') is not None}")
    print(f"ema saved       : {ck.get('ema') is not None}")
    print(f"updates saved   : {ck.get('updates')}")

    # ------------------------------------------------------------------ model
    model = YOLO(str(ckpt_path))
    net = model.model
    print("\n" + "-" * 78)
    print("[1] model.names (complete id -> name mapping)")
    print("-" * 78)
    for cid, name in model.names.items():
        print(f"  {cid} -> {name!r}")
    print(f"  nc = {net.nc}")

    print("\n" + "-" * 78)
    print("[2] model.yaml (the architecture actually stored in the checkpoint)")
    print("-" * 78)
    y = net.yaml
    print(f"  yaml_file : {y.get('yaml_file')}")
    print(f"  scale     : {y.get('scale')}   nc: {y.get('nc')}   ch: {y.get('ch')}")
    print(f"  backbone  : {len(y.get('backbone', []))} layers")
    for i, row in enumerate(y.get("backbone", [])):
        print(f"    b{i:02d}  {row}")
    print(f"  head      : {len(y.get('head', []))} layers")
    for i, row in enumerate(y.get("head", [])):
        print(f"    h{i:02d}  {row}")

    print("\n" + "-" * 78)
    print("[3] top-level layer inventory (model.model)")
    print("-" * 78)
    top = []
    for i, layer in enumerate(net.model):
        p = sum(x.numel() for x in layer.parameters())
        row = {
            "index": i,
            "type": type(layer).__name__,
            "params": int(p),
            "from": list(layer.f) if isinstance(layer.f, (list, tuple)) else layer.f,
        }
        top.append(row)
        print(f"  {i:02d}  {type(layer).__name__:<14} params={human(p):>12}  from={row['from']}")

    print("\n" + "-" * 78)
    print("[4a] all module classes (including containers)")
    print("-" * 78)
    hist_all = module_histogram(net, leaves_only=False)
    for name, count in hist_all.items():
        print(f"  {name:<20} x {count}")
    print(f"  distinct types = {len(hist_all)}")

    print("\n" + "-" * 78)
    print("[4b] concrete leaf module types")
    print("-" * 78)
    hist = module_histogram(net)
    for name, count in hist.items():
        print(f"  {name:<20} x {count}")
    print(f"  distinct types = {len(hist)}")

    # ---------------------------------------------------------------- detect
    head = net.model[-1]
    print("\n" + "-" * 78)
    print("[5] detection head / strides")
    print("-" * 78)
    print(f"  head type      : {type(head).__name__}")
    print(f"  nl (levels)    : {getattr(head, 'nl', None)}")
    print(f"  nc             : {getattr(head, 'nc', None)}")
    print(f"  reg_max        : {getattr(head, 'reg_max', None)}")
    stride = getattr(head, "stride", None)
    if hasattr(stride, "tolist"):
        stride = stride.tolist()
    print(f"  strides        : {stride}")
    print(f"  P2 stride==4 ? : {bool(stride is not None and 4.0 in list(map(float, stride)))}")
    print(f"  Detect inputs  : {[int(x) for x in head.f]}")

    custom_attn = []
    builtin_attn = []
    for n, m in net.named_modules():
        tname = type(m).__name__
        modname = type(m).__module__
        if tname == "GAMAttention" or modname.startswith("models."):
            custom_attn.append(f"{n} ({modname}.{tname})")
        elif any(k in tname.lower() for k in ("attention", "cbam", "seattention", "eca")):
            builtin_attn.append(f"{n} ({modname}.{tname})")
    print("\n  project-custom attention modules :", custom_attn if custom_attn else "NONE")
    print("  built-in ultralytics attention   :", builtin_attn if builtin_attn else "NONE")
    print("  GAM present in architecture      :", any(t == "GAMAttention" for t in
                                                     (type(m).__name__ for m in net.modules())))

    # ------------------------------------------------------------ params/flops
    print("\n" + "-" * 78)
    print("[6] parameters and GFLOPs")
    print("-" * 78)
    n_params = sum(p.numel() for p in net.parameters())
    n_grad = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"  parameters (unfused, total)     : {human(n_params)}")
    print(f"  requires_grad after YOLO() load : {human(n_grad)}  (inference mode freezes params)")
    # inference-fused copy (BN folded) for an apples-to-apples comparison
    try:
        fused = YOLO(str(ckpt_path))
        fused.model.fuse()
        n_fused = sum(p.numel() for p in fused.model.parameters())
        print(f"  parameters (fused, inference)   : {human(n_fused)}")
    except Exception as exc:  # noqa: BLE001
        n_fused = None
        print(f"  fused parameter count failed    : {type(exc).__name__}: {exc}")
    flops = get_flops(net, imgsz=640)
    print(f"  GFLOPs @ 640                    : {flops:.3f}")

    # ---------------------------------------------------------- train history
    print("\n" + "-" * 78)
    print("[7] training provenance embedded in the checkpoint")
    print("-" * 78)
    ta = ck.get("train_args") or {}
    keys = ["task", "mode", "model", "data", "epochs", "patience", "batch", "imgsz",
            "device", "workers", "project", "name", "optimizer", "seed", "deterministic",
            "cos_lr", "close_mosaic", "lr0", "lrf", "momentum", "weight_decay",
            "box", "cls", "dfl", "nbs", "mosaic", "mixup", "copy_paste", "amp"]
    for k in keys:
        print(f"  train_args.{k:<15}: {ta.get(k)}")

    tr = ck.get("train_results") or {}
    print(f"  embedded train_results keys     : {list(tr.keys())[:16]}")
    ep = tr.get("epoch")
    if ep:
        print(f"  embedded epochs                 : {len(ep)}  (first={ep[0]}, last={ep[-1]})")
        for k in ("metrics/mAP50(B)", "metrics/mAP50-95(B)", "metrics/precision(B)", "metrics/recall(B)"):
            v = tr.get(k)
            if v:
                v = list(map(float, v))
                imax = max(range(len(v)), key=lambda i: v[i])
                print(f"  {k:<28}: last={v[-1]:.5f}  max={v[imax]:.5f} @ epoch {ep[imax]}")
    print(f"  embedded train_metrics          : {ck.get('train_metrics')}")

    print("\n" + "=" * 78)
    print("[8] VERDICT")
    print("=" * 78)
    verdict = {
        "is_stock_yolo11n": y.get("yaml_file") == "yolo11n.yaml",
        "has_gam": any(type(m).__name__ == "GAMAttention" for m in net.modules()),
        "has_custom_attention": bool(custom_attn),
        "has_p2_stride4_head": bool(stride is not None and 4.0 in list(map(float, stride))),
        "n_levels": int(getattr(head, "nl", -1)),
        "strides": [float(s) for s in stride] if stride is not None else None,
        "params_unfused": int(n_params),
        "params_fused": int(n_fused) if n_fused is not None else None,
        "gflops_640": round(float(flops), 3),
        "names": {int(k): v for k, v in model.names.items()},
        "checkpoint": {
            "path": str(ckpt_path),
            "sha256": sha256(ckpt_path),
            "size": stat.st_size,
            "epoch": ck.get("epoch"),
            "best_fitness": ck.get("best_fitness"),
            "embedded_epochs": len(ep) if ep else 0,
        },
    }
    print(json.dumps(verdict, ensure_ascii=False, indent=2))

    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(verdict, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[json] wrote {out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
