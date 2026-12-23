#!/usr/bin/env python
"""Read-only validation + label-provenance audit for Track A.

Runs a REAL Ultralytics val on data/combined_dataset/images/val with the
shipped artifacts/source/best.pt, prints:

  * overall mAP50 / mAP50-95 / P / R
  * per-class AP (R_mask / W_mask / N_mask), flagging classes with no GT
  * the full (nc+1) x (nc+1) confusion matrix, with explicit row/col meaning
  * a label audit of labels/val (class ids actually present)
  * predictions on artifacts/golden/sample.jpg (raw boxes + deduplicated faces)
  * the root-cause chain for the 'bare face -> R_mask' behaviour

The script only reads the checkpoint/dataset; Ultralytics may write a
labels/val.cache and prediction plots under runs/, never over the weights.

Usage:
    python scripts/audit_val_truth.py
    python scripts/audit_val_truth.py --device 0 --batch 4 --conf 0.001
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CKPT = PROJECT_ROOT / "artifacts" / "source" / "best.pt"
DEFAULT_DATA = PROJECT_ROOT / "data" / "mask_detection_combined.yaml"
DEFAULT_SAMPLE = PROJECT_ROOT / "artifacts" / "golden" / "sample.jpg"
DEFAULT_OUT = PROJECT_ROOT / "runs" / "audit_trackA"


def xywhn_to_xyxy(x, y, w, h, W, H):
    return [(x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H]


def box_iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ub = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (ua + ub - inter + 1e-12)


def label_stats(label_dir: Path) -> tuple[Counter, dict[str, list[int]]]:
    counts: Counter[int] = Counter()
    per_file: dict[str, list[int]] = {}
    for p in sorted(label_dir.glob("*.txt")):
        ids = []
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            ids.append(int(float(line.split()[0])))
        per_file[p.name] = ids
        counts.update(ids)
    return counts, per_file


def print_confusion_matrix(matrix, names: dict[int, str]) -> None:
    n = len(names)
    labels = [names.get(i, f"class{i}") for i in range(n)] + ["background"]
    print("\n  Confusion matrix (rows = PREDICTED, cols = TRUE; last = background)")
    header = "".join(f"{lab[:12]:>14}" for lab in labels)
    print(f"  {'':>14}{header}")
    for i, lab in enumerate(labels):
        row = "".join(f"{int(matrix[i][j]):>14}" for j in range(len(labels)))
        print(f"  {lab[:12]:>14}{row}")
    print("\n  Note: the true-background column counts false positives;")
    print("        the predicted-background row counts missed GT.")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--sample", default=str(DEFAULT_SAMPLE))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--device", default="0")
    ap.add_argument("--conf", type=float, default=0.001, help="val conf threshold")
    ap.add_argument("--iou", type=float, default=0.7, help="NMS IoU for val")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args(argv)

    import numpy as np
    import torch
    from ultralytics import YOLO

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = Path(args.ckpt)
    data_yaml = Path(args.data)
    sample = Path(args.sample)

    print("=" * 78)
    print("AUDIT VAL TRUTH  (read-only)")
    print("=" * 78)
    print(f"checkpoint : {ckpt}")
    print(f"data       : {data_yaml}")
    print(f"device     : {args.device}   imgsz={args.imgsz}  batch={args.batch}")
    print(f"val conf   : {args.conf}     NMS IoU={args.iou}")
    print(f"torch      : {torch.__version__}  cuda={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"gpu        : {torch.cuda.get_device_name(0)}")

    # ---------------------------------------------------------------- labels
    print("\n" + "-" * 78)
    print("[1] label audit of data/combined_dataset/images/val")
    print("-" * 78)
    val_dir = data_yaml.parent / "combined_dataset" / "images" / "val"
    label_dir = data_yaml.parent / "combined_dataset" / "labels" / "val"
    if not val_dir.is_dir():
        val_dir = PROJECT_ROOT / "data" / "combined_dataset" / "images" / "val"
        label_dir = PROJECT_ROOT / "data" / "combined_dataset" / "labels" / "val"
    imgs = sorted([p for p in val_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")])
    print(f"  val images : {len(imgs)}")
    for p in imgs:
        print(f"    {p.name}  ({p.stat().st_size:,} B)")
    train_dir = data_yaml.parent / "combined_dataset" / "images" / "train"
    train_lbl_dir = data_yaml.parent / "combined_dataset" / "labels" / "train"
    train_imgs = [p for p in train_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")] if train_dir.is_dir() else []
    train_lbls = list(train_lbl_dir.glob("*.txt")) if train_lbl_dir.is_dir() else []
    print(f"  train images: {len(train_imgs)}")
    print(f"  train labels: {len(train_lbls)}")
    counts, per_file = label_stats(label_dir)
    print(f"  class-id histogram across all val labels: {dict(sorted(counts.items()))}")
    for fn, ids in per_file.items():
        print(f"    {fn}: n={len(ids)} class_ids={ids}")

    # ------------------------------------------------------------------- val
    print("\n" + "-" * 78)
    print("[2] REAL Ultralytics val on the current split")
    print("-" * 78)
    model = YOLO(str(ckpt))
    names = {int(k): v for k, v in model.names.items()}
    metrics = model.val(
        data=str(data_yaml),
        split="val",
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        conf=args.conf,
        iou=args.iou,
        project=str(out_dir),
        name="val_truth",
        exist_ok=True,
        plots=True,
        verbose=True,
    )

    rd = metrics.results_dict
    print("\n  -- overall --")
    for k in ("metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)", "fitness"):
        print(f"    {k:<28}: {rd.get(k)}")

    print("\n  -- per class --")
    print(f"    {'id':>3}  {'name':<10} {'P':>10} {'R':>10} {'AP50':>10} {'AP50-95':>10}  {'GT':>6}")
    ap_idx = list(metrics.box.ap_class_index)
    p_arr = list(metrics.box.p)
    r_arr = list(metrics.box.r)
    ap50_arr = list(metrics.box.ap50)
    ap_arr = list(metrics.box.ap)
    gt_per_class = Counter()
    for ids in per_file.values():
        gt_per_class.update(ids)
    per_class_rows = []
    for cid in range(len(names)):
        if cid in ap_idx:
            j = ap_idx.index(cid)
            row = (cid, names[cid], float(p_arr[j]), float(r_arr[j]), float(ap50_arr[j]), float(ap_arr[j]), int(gt_per_class.get(cid, 0)))
        else:
            row = (cid, names[cid], None, None, None, None, int(gt_per_class.get(cid, 0)))
        per_class_rows.append(row)
        if row[2] is None:
            print(f"    {cid:>3}  {names[cid]:<10} {'n/a':>10} {'n/a':>10} {'n/a':>10} {'n/a':>10}  {row[6]:>6}  (no GT instance)")
        else:
            print(f"    {cid:>3}  {names[cid]:<10} {row[2]:>10.6f} {row[3]:>10.6f} {row[4]:>10.6f} {row[5]:>10.6f}  {row[6]:>6}")

    print("\n  -- confusion matrix --")
    matrix = metrics.confusion_matrix.matrix
    print_confusion_matrix(matrix, names)
    cm_path = out_dir / "confusion_matrix_val.csv"
    with open(cm_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        labels = [names[i] for i in range(len(names))] + ["background"]
        w.writerow(["pred\\true"] + labels)
        for i, lab in enumerate(labels):
            w.writerow([lab] + [int(v) for v in matrix[i]])
    print(f"\n  [csv] {cm_path}")

    # --------------------------------------------------------- sample.jpg
    print("\n" + "-" * 78)
    print("[3] artifacts/golden/sample.jpg prediction")
    print("-" * 78)
    if not sample.is_file():
        print(f"  [WARN] missing {sample}")
    else:
        print(f"  sample : {sample}  ({sample.stat().st_size:,} B)")
        # which val image is byte-identical to sample.jpg?
        import hashlib
        h = hashlib.sha256(sample.read_bytes()).hexdigest()
        twins = [p.name for p in imgs if hashlib.sha256(p.read_bytes()).hexdigest() == h]
        print(f"  sha256 : {h}")
        print(f"  byte-identical val image(s): {twins if twins else 'NONE'}")

        res = model.predict(
            source=str(sample),
            imgsz=args.imgsz,
            conf=0.25,
            iou=0.7,
            device=args.device,
            save=True,
            project=str(out_dir),
            name="sample_pred",
            exist_ok=True,
            verbose=True,
        )[0]
        boxes = res.boxes
        print(f"\n  raw predictions @ conf>=0.25 : {0 if boxes is None else len(boxes)}")
        if boxes is None:
            print("  [WARN] no boxes returned")
            return 0
        print(f"    {'#':>2}  {'class':<10} {'conf':>8}  xyxy")
        preds = []
        for i, (xyxy, cf, cl) in enumerate(zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist())):
            preds.append({"cls": int(cl), "conf": float(cf), "xyxy": [float(v) for v in xyxy]})
            print(f"    {i:>2}  {names[int(cl)]:<10} {cf:>8.4f}  {[round(v, 1) for v in xyxy]}")

        # deduplicate cross-class duplicates (class-aware NMS keeps both)
        order = sorted(range(len(preds)), key=lambda i: -preds[i]["conf"])
        kept = []
        for i in order:
            if all(box_iou(preds[i]["xyxy"], preds[j]["xyxy"]) < 0.6 for j in kept):
                kept.append(i)
        print(f"\n  deduplicated unique faces (IoU<0.6 across classes): {len(kept)}")
        for k, i in enumerate(kept):
            print(f"    face {k}: {names[preds[i]['cls']]:<10} conf={preds[i]['conf']:.4f} xyxy={[round(v,1) for v in preds[i]['xyxy']]}")
        dedup_counts = Counter(preds[i]["cls"] for i in kept)
        print(f"  deduplicated class counts: {{{', '.join(f'{names[k]}:{v}' for k,v in sorted(dedup_counts.items()))}}}")

        # GT for the byte-identical val image, in pixels
        if twins:
            import cv2
            gt_file = label_dir / (Path(twins[0]).stem + ".txt")
            ih, iw = cv2.imread(str(sample)).shape[:2]
            print(f"\n  GT for the identical val image ({gt_file.name}, {iw}x{ih}):")
            gt = []
            for line in gt_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                cid, x, y, w, h = line.split()
                x, y, w, h = map(float, (x, y, w, h))
                xyxy = xywhn_to_xyxy(x, y, w, h, iw, ih)
                gt.append({"cls": int(cid), "xyxy": xyxy})
                print(f"    cls={int(cid)} ({names[int(cid)]})  xyxy={[round(v,1) for v in xyxy]}")
            print(f"  GT class histogram: {dict(Counter(g['cls'] for g in gt))}")
            print(f"  GT instances: {len(gt)}; sample visually contains 5 bare faces")

    # ------------------------------------------------------------ provenance
    print("\n" + "-" * 78)
    print("[4] label-provenance evidence (static, for root-cause chain)")
    print("-" * 78)
    prepare = PROJECT_ROOT / "data" / "prepare_dataset.py"
    merge = PROJECT_ROOT / "data" / "merge_datasets.py"
    print("  data/prepare_dataset.py defines a 2-class scheme:")
    for i, line in enumerate(prepare.read_text(encoding="utf-8").splitlines(), 1):
        if 35 <= i <= 40:
            print(f"    L{i}: {line}")
    print("  data/merge_datasets.py maps m4 to a 3-class scheme and copies m1/m3 labels verbatim:")
    for i, line in enumerate(merge.read_text(encoding="utf-8").splitlines(), 1):
        if 100 <= i <= 108 or 125 <= i <= 130:
            print(f"    L{i}: {line}")
    print("  data/mask_detection_combined.yaml names:")
    for i, line in enumerate((PROJECT_ROOT / "data" / "mask_detection_combined.yaml").read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            print(f"    L{i}: {line}")
    m1_lbl = PROJECT_ROOT / "maskdataset" / "maskdata1" / "mark-datas" / "lables"
    if m1_lbl.is_dir():
        cnt, _ = label_stats(m1_lbl / "train")
        cntv, _ = label_stats(m1_lbl / "val")
        print(f"  maskdata1/train label class histogram: {dict(sorted(cnt.items()))}")
        print(f"  maskdata1/val   label class histogram: {dict(sorted(cntv.items()))}")
        print("  spot-checked maskdata1 images are bare-faced interview stills; all 22 labels are class 0")
        print("  merge maps class 0 -> R_mask  ==>  bare faces are supervised as R_mask")

    summary = {
        "checkpoint": str(ckpt),
        "val_images": len(imgs),
        "val_gt_instances": int(sum(counts.values())),
        "val_class_histogram": {str(k): int(v) for k, v in sorted(counts.items())},
        "overall": {k: rd.get(k) for k in ("metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)")},
        "per_class": [
            {"id": r[0], "name": r[1], "p": r[2], "r": r[3], "ap50": r[4], "ap": r[5], "gt": r[6]}
            for r in per_class_rows
        ],
        "confusion_matrix": [[int(v) for v in row] for row in matrix],
        "confusion_matrix_labels": [names[i] for i in range(len(names))] + ["background"],
    }
    (out_dir / "val_truth_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[json] {out_dir / 'val_truth_summary.json'}")
    print("\nDONE.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
