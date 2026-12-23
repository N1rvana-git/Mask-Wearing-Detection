#!/usr/bin/env python
from __future__ import annotations

import csv
import subprocess
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = PROJECT_ROOT / "runs" / "trackA_ablation"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from scripts.run_trackA_ablations import EXP_NAMES


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    try:
        with path.open("r", encoding="utf-8", newline="") as f:
            return [{str(k).strip(): (v.strip() if isinstance(v, str) else v)
                     for k, v in row.items() if k is not None}
                    for row in csv.DictReader(f)]
    except Exception:
        return []


def to_float(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def runner_status() -> str:
    pid_file = OUT_ROOT / "logs" / "runner.pid"
    if not pid_file.is_file():
        return ""
    try:
        pid = int(pid_file.read_text(encoding="ascii").strip())
    except (ValueError, OSError):
        return ""
    try:
        import psutil
        alive = psutil.pid_exists(pid)
    except ImportError:
        try:
            out = subprocess.run(
                ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
                capture_output=True, text=True, check=False,
            ).stdout
            alive = f'"{pid}"' in out or str(pid) in out
        except Exception:
            alive = False
    return f"runner {'alive' if alive else 'not running'}"


def main() -> int:
    now = datetime.now().astimezone()
    for exp in range(4):
        group = EXP_NAMES[exp]
        group_dir = OUT_ROOT / group
        csv_path = group_dir / "results.csv"
        rows = read_rows(csv_path)
        count = len(rows)

        if count:
            last = rows[-1]
            map50 = last.get("metrics/mAP50(B)", "n/a")
            map5095 = last.get("metrics/mAP50-95(B)", "n/a")
            seconds = to_float(last.get("time"))
            train_h = seconds / 3600.0 if seconds is not None else None
        else:
            map50 = "n/a"
            map5095 = "n/a"
            train_h = None

        log_path = OUT_ROOT / "logs" / f"{group}.log"
        if not log_path.is_file():
            log_path = OUT_ROOT / "logs" / "train_all.err.log"
        if not log_path.is_file():
            log_path = csv_path

        if not group_dir.is_dir():
            status = "NOT STARTED"
            age_minutes = None
        else:
            age_minutes = None
            if log_path.is_file():
                age_minutes = max(0.0, (now.timestamp() - log_path.stat().st_mtime) / 60.0)
            if count >= 100:
                status = "DONE"
            elif age_minutes is not None and age_minutes <= 10:
                status = "RUNNING"
            elif age_minutes is not None:
                status = "STALE?"
            else:
                status = "STALE?"

        time_text = "n/a" if train_h is None else f"{train_h:.2f}"
        age_text = "n/a" if age_minutes is None else f"{age_minutes:.1f}"
        print(
            f"{group}: {count}/100 rows; "
            f"mAP50={map50}; mAP50-95={map5095}; "
            f"cumulative={time_text} h; "
            f"log_age={age_text} min; status={status}"
        )

    runner = runner_status()
    if runner:
        print(runner)
    return 0


if __name__ == "__main__":
    sys.exit(main())
