#!/usr/bin/env python
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import TextIO

import yaml
from ultralytics import YOLO
from ultralytics.utils import LOGGER

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = PROJECT_ROOT / "runs" / "trackA_ablation"
# --split val must not overwrite the frozen test-era logs/plots inside
# runs/trackA_ablation; keep all new val artifacts outside that audit history.
VAL_EVAL_ROOT = PROJECT_ROOT / "docs" / "audit" / "assets" / "final_model" / "val_eval"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
# The WIoU checkpoints were saved by run_trackA_ablations.py executed as
# __main__, so their pickle references __main__.WIoUDetectionModel and
# __main__.WiouStats. Importing them at module level puts them into this
# script's __main__ namespace so torch.load can resolve the classes. This only
# imports definitions; it does not start training.
from scripts.run_trackA_ablations import EXP_NAMES, WiouStats, WIoUDetectionModel  # noqa: F401


class Tee(TextIO):
    def __init__(self, *streams: TextIO):
        self.streams = streams

    def write(self, data: str) -> int:
        for stream in self.streams:
            stream.write(data)
            stream.flush()
        return len(data)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


class StreamLogHandler(logging.Handler):
    """Mirror ultralytics LOGGER records into the same file stream as Tee."""

    def __init__(self, stream: TextIO):
        super().__init__()
        self.stream = stream
        self.setFormatter(logging.Formatter("%(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.stream.write(self.format(record) + "\n")
            self.stream.flush()
        except Exception:
            self.handleError(record)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def count_images_and_labels(data_yaml: Path, split: str = "test") -> tuple[int, int]:
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    data_root = Path(str(cfg["path"]))
    if not data_root.is_absolute():
        data_root = (data_yaml.parent / data_root).resolve()
    test_rel = str(cfg[split])
    test_dir = data_root / test_rel
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images = [p for p in test_dir.rglob("*") if p.suffix.lower() in image_extensions]
    label_dir = data_root / "labels" / test_dir.name
    labels = sum(1 for p in label_dir.glob("*") if p.suffix.lower() == ".txt")
    if not test_dir.is_dir():
        raise FileNotFoundError(f"test split directory not found: {test_dir}")
    if not images:
        raise FileNotFoundError(f"no test images found under: {test_dir}")
    return len(images), labels


def scalar(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate Track A best.pt weights on the test or val split")
    parser.add_argument("--exp", default="0", help="0/1/2/3 or all")
    parser.add_argument("--split", choices=("test", "val"), default="test")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--data", default="data/mask_detection_clean.yaml")
    args = parser.parse_args(argv)

    exps = list(EXP_NAMES) if args.exp == "all" else [int(args.exp)]
    if args.exp != "all" and exps[0] not in EXP_NAMES:
        print(f"[error] invalid --exp value: {args.exp}", file=sys.stderr)
        return 1

    data_yaml = (PROJECT_ROOT / args.data).resolve() if not Path(args.data).is_absolute() else Path(args.data).resolve()
    if not data_yaml.is_file():
        print(f"[error] data YAML not found: {data_yaml}", file=sys.stderr)
        return 1

    failed = False
    is_val = args.split == "val"
    output_key = "val_best" if is_val else "val_test"
    for exp in exps:
        group = EXP_NAMES[exp]
        group_dir = OUT_ROOT / group
        best_pt = group_dir / "weights" / "best.pt"
        print(f"[eval] exp={exp} group={group}")
        if not best_pt.is_file():
            print(f"[error] {group}: best.pt not found: {best_pt}")
            failed = True
            continue
        try:
            image_count, label_count = count_images_and_labels(data_yaml, args.split)
        except Exception as exc:
            print(f"[error] {group}: test split check failed: {exc}")
            failed = True
            continue

        group_dir.mkdir(parents=True, exist_ok=True)
        if is_val:
            artifact_dir = VAL_EVAL_ROOT / group
            artifact_dir.mkdir(parents=True, exist_ok=True)
            run_name = "val_best"
            relative_base = artifact_dir
        else:
            artifact_dir = group_dir
            run_name = "val_test"
            relative_base = group_dir
        log_path = artifact_dir / f"{run_name}.log"
        old_stdout, old_stderr = sys.stdout, sys.stderr
        with log_path.open("w", encoding="utf-8") as log_file:
            log_handler = StreamLogHandler(log_file)
            LOGGER.addHandler(log_handler)
            sys.stdout = Tee(old_stdout, log_file)
            sys.stderr = Tee(old_stderr, log_file)
            try:
                model = YOLO(str(best_pt))
                print(f"metrics.names = {model.names}")
                metrics = model.val(
                    data=str(data_yaml),
                    split=args.split,
                    imgsz=args.imgsz,
                    batch=args.batch,
                    device=args.device,
                    plots=True,
                    project=str(artifact_dir),
                    name=run_name,
                    exist_ok=True,
                )

                names = metrics.names
                print(f"[eval] metrics.names = {names}")
                box = metrics.box
                per_class = {}
                for index, name in names.items():
                    per_class[str(name)] = {
                        "precision": scalar(box.p[index]),
                        "recall": scalar(box.r[index]),
                        "mAP50": scalar(box.ap50[index]),
                        "mAP50-95": scalar(box.maps[index]),
                    }

                save_dir = Path(metrics.save_dir)
                plot_names = [
                    "confusion_matrix.png", "BoxPR_curve.png", "BoxF1_curve.png",
                    "BoxP_curve.png", "BoxR_curve.png", "confusion_matrix_normalized.png",
                ]
                plots = []
                for plot_name in plot_names:
                    plot_path = save_dir / plot_name
                    if plot_path.is_file():
                        try:
                            plots.append(plot_path.resolve().relative_to(relative_base.resolve()).as_posix())
                        except ValueError:
                            plots.append(plot_path.name)

                result = {
                    "exp": exp,
                    "group": group,
                    "best_pt_sha256": sha256(best_pt),
                    "best_pt_mtime": datetime.fromtimestamp(best_pt.stat().st_mtime).astimezone().isoformat(),
                    "split": args.split,
                    "imgsz": args.imgsz,
                    "batch": args.batch,
                    "device": str(args.device),
                    "data_yaml": str(data_yaml),
                    "images": image_count,
                    "labels": label_count,
                    "all": {
                        "precision": scalar(box.mp),
                        "recall": scalar(box.mr),
                        "mAP50": scalar(box.map50),
                        "mAP50-95": scalar(box.map),
                    },
                    "per_class": per_class,
                    "plots": plots,
                }
                result_path = group_dir / f"{output_key}.json"
                result_path.write_text(
                    json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                print(f"[ok] {group}: wrote {result_path}")
                print(f"[ok] {group}: wrote {log_path}")
            except Exception as exc:
                print(f"[error] {group}: m.val() failed: {type(exc).__name__}: {exc}")
                failed = True
            finally:
                sys.stdout, sys.stderr = old_stdout, old_stderr
                LOGGER.removeHandler(log_handler)
                log_handler.close()

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
