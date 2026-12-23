#!/usr/bin/env python
"""Summarize Track A ablation results.csv files into a Markdown table.

Reads (if present):
    runs/trackA_ablation/Exp0_Baseline/results.csv
    runs/trackA_ablation/Exp1_WIoU/results.csv
    runs/trackA_ablation/Exp2_GAM/results.csv
    runs/trackA_ablation/Exp3_GAM_WIoU/results.csv

For every group: completed epochs, the max metrics/mAP50(B) and
metrics/mAP50-95(B) with the epoch where each maximum occurred, and the last
epoch's metrics/precision(B) and metrics/recall(B). Writes
docs/audit/ablation_summary.md and prints the same table.

If no results.csv has any rows, prints "[no results yet]" and exits 0.
This script does not start training.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from datetime import datetime
from pathlib import Path
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = PROJECT_ROOT / "runs" / "trackA_ablation"
SUMMARY_MD = PROJECT_ROOT / "docs" / "audit" / "ablation_summary.md"
GROUPS = ["Exp0_Baseline", "Exp1_WIoU", "Exp2_GAM", "Exp3_GAM_WIoU"]
KEY_EPOCH = "epoch"
KEY_MAP50 = "metrics/mAP50(B)"
KEY_MAP50_95 = "metrics/mAP50-95(B)"
KEY_PRECISION = "metrics/precision(B)"
KEY_RECALL = "metrics/recall(B)"


def read_results_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    try:
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            rows = []
            for raw in reader:
                rows.append({str(k).strip(): (v.strip() if isinstance(v, str) else v)
                             for k, v in raw.items() if k is not None})
            return rows
    except Exception as exc:
        print(f"[warn] could not read {path}: {type(exc).__name__}: {exc}")
        return []


def to_float(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.5f}"


def fmt_extra(value) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{float(value):.5f}"
    return str(value)


def read_yaml_args(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception as exc:
        print(f"[warn] could not read {path}: {type(exc).__name__}: {exc}")
        return {}


def read_test_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[warn] could not read {path}: {type(exc).__name__}: {exc}")
        return {}


def parse_run_params(logs_dir: Path, group: str) -> int | None:
    """Read the parameter count from the training log's `[run] <group> params=...` line."""
    pattern = re.compile(rf"^\[run\]\s+{re.escape(group)}\s+params=([\d,]+)")
    candidates = [
        logs_dir / "train_all.out.log",
        logs_dir / f"{group}.log",
        *sorted(logs_dir.glob(f"{group}*.log")),
        *sorted(logs_dir.glob("train_all*.out.log")),
    ]
    seen: set[Path] = set()
    for path in candidates:
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        try:
            with path.open("r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    match = pattern.search(line)
                    if match:
                        return int(match.group(1).replace(",", ""))
        except Exception as exc:
            print(f"[warn] could not read {path}: {type(exc).__name__}: {exc}")
    return None


def signed4(value: float) -> str:
    return f"{value:+.4f}"


def epoch_label(row: dict[str, str], index: int) -> str:
    raw = row.get(KEY_EPOCH)
    if raw is None or str(raw).strip() == "":
        return str(index + 1)
    val = to_float(raw)
    if val is not None and val.is_integer():
        return str(int(val))
    return str(raw)


def best_metric(rows: list[dict[str, str]], key: str) -> tuple[float | None, str | None]:
    best_val: float | None = None
    best_epoch: str | None = None
    for i, row in enumerate(rows):
        val = to_float(row.get(key))
        if val is None:
            continue
        if best_val is None or val > best_val:
            best_val = val
            best_epoch = epoch_label(row, i)
    return best_val, best_epoch


def build_table(stats: dict[str, dict], group_rows: dict[str, int]) -> str:
    lines = [
        "# Track A ablation summary",
        "",
        f"_Generated at {datetime.now().astimezone().isoformat(timespec='seconds')} "
        "from `runs/trackA_ablation/*/results.csv`._",
        "",
        "| Group | completed epochs | max mAP50 | max mAP50 epoch | max mAP50-95 "
        "| max mAP50-95 epoch | last precision | last recall | train time (h) | batch | imgsz "
        "| test all mAP50 | test all mAP50-95 | test R_mask mAP50 | test W_mask mAP50 "
        "| test W_mask mAP50-95 | test N_mask mAP50 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in GROUPS:
        st = stats.get(name)
        if st is None:
            lines.append(
                f"| {name} | {group_rows.get(name, 0)} | n/a | n/a | n/a | n/a | n/a | n/a "
                "| n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |"
            )
            continue
        lines.append(
            "| {n} | {ep} | {m50} | {m50e} | {m5095} | {m5095e} | {prec} | {rec} "
            "| {train_h} | {batch} | {imgsz} | {test50} | {test5095} | {test_r50} "
            "| {test_w50} | {test_w5095} | {test_n50} |".format(
                n=name,
                ep=st["epochs"],
                m50=fmt(st["mAP50"]),
                m50e=st["mAP50_epoch"] if st["mAP50_epoch"] is not None else "n/a",
                m5095=fmt(st["mAP50_95"]),
                m5095e=st["mAP50_95_epoch"] if st["mAP50_95_epoch"] is not None else "n/a",
                prec=fmt(st["precision"]),
                rec=fmt(st["recall"]),
                train_h=fmt_extra(st["train_time_h"]),
                batch=fmt_extra(st["batch"]),
                imgsz=fmt_extra(st["imgsz"]),
                test50=fmt_extra(st["test_all_mAP50"]),
                test5095=fmt_extra(st["test_all_mAP50_95"]),
                test_r50=fmt_extra(st["test_R_mask_mAP50"]),
                test_w50=fmt_extra(st["test_W_mask_mAP50"]),
                test_w5095=fmt_extra(st["test_W_mask_mAP50_95"]),
                test_n50=fmt_extra(st["test_N_mask_mAP50"]),
            )
        )
    lines += [
        "",
        "Training metrics and time are read from each group's `results.csv`; "
        "batch/imgsz from `args.yaml`; test metrics from `val_test.json`; "
        "params from the `[run] <group> params=...` training-log line.",
    ]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    stats: dict[str, dict] = {}
    group_rows: dict[str, int] = {}
    present_csv: list[Path] = []

    for name in GROUPS:
        csv_path = OUT_ROOT / name / "results.csv"
        rows = read_results_csv(csv_path)
        group_rows[name] = len(rows)
        if rows:
            present_csv.append(csv_path)
        if not rows:
            print(f"[missing] {name}: no result rows ({csv_path})")
            continue
        best50, best50_epoch = best_metric(rows, KEY_MAP50)
        best5095, best5095_epoch = best_metric(rows, KEY_MAP50_95)
        last = rows[-1]
        train_seconds = to_float(last.get("time"))
        train_time_h = train_seconds / 3600.0 if train_seconds is not None else None
        args_cfg = read_yaml_args(OUT_ROOT / name / "args.yaml")
        test_cfg = read_test_json(OUT_ROOT / name / "val_test.json")
        test_all = test_cfg.get("all", {}) if test_cfg else {}
        test_per_class = test_cfg.get("per_class", {}) if test_cfg else {}
        stats[name] = {
            "epochs": len(rows),
            "mAP50": best50,
            "mAP50_epoch": best50_epoch,
            "mAP50_95": best5095,
            "mAP50_95_epoch": best5095_epoch,
            "precision": to_float(last.get(KEY_PRECISION)),
            "recall": to_float(last.get(KEY_RECALL)),
            "train_time_h": train_time_h,
            "batch": args_cfg.get("batch"),
            "imgsz": args_cfg.get("imgsz"),
            "test_all_mAP50": test_all.get("mAP50"),
            "test_all_mAP50_95": test_all.get("mAP50-95"),
            "test_R_mask_mAP50": test_per_class.get("R_mask", {}).get("mAP50"),
            "test_W_mask_mAP50": test_per_class.get("W_mask", {}).get("mAP50"),
            "test_W_mask_mAP50_95": test_per_class.get("W_mask", {}).get("mAP50-95"),
            "test_N_mask_mAP50": test_per_class.get("N_mask", {}).get("mAP50"),
        }

    if not stats:
        print("[no results yet]")
        return 0

    table = build_table(stats, group_rows)
    test_complete = True
    for name in GROUPS:
        test_cfg = read_test_json(OUT_ROOT / name / "val_test.json")
        if not test_cfg:
            test_complete = False
            break
        test_all = test_cfg.get("all", {})
        test_per_class = test_cfg.get("per_class", {})
        if test_all.get("mAP50-95") is None or test_per_class.get("W_mask", {}).get("mAP50") is None:
            test_complete = False
            break

    if test_complete:
        test_values = {}
        for name in GROUPS:
            test_cfg = read_test_json(OUT_ROOT / name / "val_test.json")
            test_values[name] = (
                to_float(test_cfg["all"].get("mAP50-95")),
                to_float(test_cfg["per_class"]["W_mask"].get("mAP50")),
            )
        baseline5095, baseline_w50 = test_values["Exp0_Baseline"]
        effects = [
            ("WIoU effect", "Exp1_WIoU"),
            ("GAM effect", "Exp2_GAM"),
            ("GAM+WIoU eff", "Exp3_GAM_WIoU"),
        ]
        for label, name in effects:
            map5095, w50 = test_values[name]
            table += (
                f"{label:<14} = {name} - Exp0_Baseline "
                f": test mAP50-95 Δ={signed4(map5095 - baseline5095)}, "
                f"W_mask mAP50 Δ={signed4(w50 - baseline_w50)}\n"
            )

        logs_dir = OUT_ROOT / "logs"
        exp0_params = parse_run_params(logs_dir, "Exp0_Baseline")
        exp2_params = parse_run_params(logs_dir, "Exp2_GAM")
        exp0_text = str(exp0_params) if exp0_params is not None else "n/a"
        exp2_text = str(exp2_params) if exp2_params is not None else "n/a"
        if exp0_params is not None and exp2_params is not None:
            pct = (exp2_params - exp0_params) / exp0_params * 100.0
            pct_text = f"{pct:+.1f}%"
        else:
            pct_text = "n/a"
        table += f"params: Exp0={exp0_text}, Exp2={exp2_text} (GAM {pct_text})\n"
    else:
        table += "[incomplete]\n"

    SUMMARY_MD.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_MD.write_text(table, encoding="utf-8")
    print(table)
    print(f"[written] {SUMMARY_MD}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
