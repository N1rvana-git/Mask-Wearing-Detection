#!/usr/bin/env python
"""Parse `[wiou-epoch]` lines from Track A training logs (read-only).

For each WIoU group (Exp1_WIoU and Exp3_GAM_WIoU) this script reads the training
log, pairs the per-epoch `[wiou-epoch]` header line with the following
`iou/r/loss_iou` statistics line, writes one JSON object per epoch to
`runs/trackA_ablation/<group>/wiou_epoch_stats.jsonl`, and prints summary
statistics (epoch count, wiou_calls min/mean/max, r_mean min/mean/max,
iou_mean min/mean/max).

This script never modifies training logs, results.csv, weights or args.yaml.
"""
from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = PROJECT_ROOT / "runs" / "trackA_ablation"
LOGS_DIR = OUT_ROOT / "logs"

# Exp1 was trained by the first `--exp all` run (train_all.out.log); Exp2 died
# in that run and Exp2/Exp3 were trained from their own per-group logs.
LOG_FILES = {
    "Exp1_WIoU": LOGS_DIR / "train_all.out.log",
    "Exp3_GAM_WIoU": LOGS_DIR / "Exp3_GAM_WIoU.log",
}

EPOCH_RE = re.compile(
    r"^\[wiou-epoch\]\s+epoch=(\d+)\s+wiou_calls=(\d+)\s+calls_this_epoch=(\d+)"
    r"\s+criterion=(\S+)\s+model=(\S+)\s+trainer=(\S+)\s*$"
)
STATS_RE = re.compile(
    r"^\[wiou-epoch\]\s+iou\(min/mean/max\)=([\d.]+)/([\d.]+)/([\d.]+)"
    r"\s+r\(min/mean/max\)=([\d.]+)/([\d.]+)/([\d.]+)"
    r"\s+loss_iou\(min/mean/max\)=([\d.]+)/([\d.]+)/([\d.]+)\s*$"
)


def parse_log(log_path: Path) -> tuple[list[dict], list[str]]:
    epochs: list[dict] = []
    warnings: list[str] = []
    pending: dict | None = None
    with log_path.open("r", encoding="utf-8", errors="replace") as f:
        for lineno, raw in enumerate(f, 1):
            line = raw.strip()
            if not line.startswith("[wiou-epoch]"):
                continue
            m = EPOCH_RE.match(line)
            if m:
                if pending is not None:
                    warnings.append(
                        f"line {lineno}: epoch {pending['epoch']} header has no stats line"
                    )
                pending = {
                    "epoch": int(m.group(1)),
                    "wiou_calls": int(m.group(2)),
                    "calls_this_epoch": int(m.group(3)),
                    "criterion": m.group(4),
                    "model": m.group(5),
                    "trainer": m.group(6),
                }
                continue
            s = STATS_RE.match(line)
            if s:
                if pending is None:
                    warnings.append(f"line {lineno}: stats line without epoch header")
                    continue
                values = [float(v) for v in s.groups()]
                pending.update({
                    "iou_min": values[0], "iou_mean": values[1], "iou_max": values[2],
                    "r_min": values[3], "r_mean": values[4], "r_max": values[5],
                    "loss_iou_min": values[6], "loss_iou_mean": values[7], "loss_iou_max": values[8],
                })
                epochs.append(pending)
                pending = None
    if pending is not None:
        warnings.append(f"epoch {pending['epoch']} header has no stats line at EOF")
    return epochs, warnings


def min_mean_max(records: list[dict], key: str) -> tuple[float, float, float]:
    values = [float(r[key]) for r in records]
    return min(values), statistics.fmean(values), max(values)


def main() -> int:
    missing = [g for g, p in LOG_FILES.items() if not p.is_file()]
    if missing:
        print(f"[error] training log missing for: {', '.join(missing)}")
        return 1
    for group, log_path in LOG_FILES.items():
        epochs, warnings = parse_log(log_path)
        out_path = OUT_ROOT / group / "wiou_epoch_stats.jsonl"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            for record in epochs:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

        print(f"===== {group} =====")
        print(f"log: {log_path}")
        print(f"jsonl: {out_path}")
        print(f"epochs: {len(epochs)}")
        if not epochs:
            print("no [wiou-epoch] records found")
            for w in warnings:
                print(f"[warn] {w}")
            continue
        for key in ("wiou_calls", "r_mean", "iou_mean"):
            lo, mean, hi = min_mean_max(epochs, key)
            if key == "wiou_calls":
                print(f"{key}: min={int(lo)} mean={mean:.2f} max={int(hi)}")
            else:
                print(f"{key}: min={lo:.4f} mean={mean:.4f} max={hi:.4f}")
        zero_calls = [r["epoch"] for r in epochs if r["wiou_calls"] <= 0]
        print(f"epochs with wiou_calls<=0: {zero_calls if zero_calls else 'none'}")
        print(f"epoch numbers: {epochs[0]['epoch']}..{epochs[-1]['epoch']}")
        for w in warnings:
            print(f"[warn] {w}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
