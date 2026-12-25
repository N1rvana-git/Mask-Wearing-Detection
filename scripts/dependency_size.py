#!/usr/bin/env python3
"""Phase 5 - measure the real on-disk cost of the inference vs full environment.

Reads `*.dist-info/RECORD` through `importlib.metadata`, so the numbers are the
actual installed bytes (not wheel download sizes) for each virtualenv.

Usage:
  python scripts/dependency_size.py --venv .venv-inference --venv .venv \
      --out edge-web/results/phase5/dependency-size.json
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import importlib.metadata as metadata

HEAVY_PATTERNS = (
    "torch",
    "torchvision",
    "torchaudio",
    "ultralytics",
    "onnxslim",
    "onnx",
    "nvidia",
    "tensorboard",
    "matplotlib",
    "pandas",
    "scipy",
    "streamlit",
    "seaborn",
    "plotly",
    "scikit",
    "albumentations",
    "grad-cam",
)


def site_packages(venv: Path) -> Path:
    candidates = [venv / "Lib" / "site-packages", venv / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    raise SystemExit(f"cannot find site-packages under {venv}")


def dir_size(root: Path) -> int:
    total = 0
    for path in root.rglob("*"):
        if path.is_file():
            try:
                total += path.stat().st_size
            except OSError:
                pass
    return total


def measure(venv: Path) -> dict:
    site = site_packages(venv)
    distributions = list(metadata.distributions(path=[str(site)]))
    seen: set[str] = set()
    packages = []
    for dist in distributions:
        name = dist.metadata.get("Name") or dist.name or "unknown"
        version = dist.version or "unknown"
        size = 0
        for file in dist.files or []:
            key = str(file)
            if key.startswith("..") or key in seen:
                continue
            target = site / file
            try:
                if target.is_file():
                    size += target.stat().st_size
                    seen.add(key)
            except OSError:
                pass
        packages.append({"name": name, "version": version, "bytes": size})

    packages.sort(key=lambda item: item["bytes"], reverse=True)
    total_packages = sum(item["bytes"] for item in packages)
    total_dir = dir_size(site)
    heavy = [
        item
        for item in packages
        if any(pattern in item["name"].lower() for pattern in HEAVY_PATTERNS)
        and not item["name"].lower().startswith("onnxruntime")
    ]
    return {
        "venv": str(venv),
        "sitePackages": str(site),
        "distributions": len(packages),
        "recordBytes": total_packages,
        "sitePackagesBytes": total_dir,
        "top15": packages[:15],
        "heavy": heavy,
        "heavyBytes": sum(item["bytes"] for item in heavy),
        "packages": packages,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--venv", action="append", required=True, help="Virtualenv root (repeatable).")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    results = [measure(Path(item).resolve()) for item in args.venv]
    by_label = {item["venv"]: item for item in results}
    inference = next((item for item in results if "inference" in Path(item["venv"]).name), results[0])
    full = max(results, key=lambda item: item["sitePackagesBytes"])
    heavy_map = {item["name"].lower(): item for item in full["heavy"]}

    payload = {
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "environments": results,
        "comparison": {
            "inference": inference["venv"],
            "full": full["venv"],
            "inferenceMiB": round(inference["sitePackagesBytes"] / 1048576, 2),
            "fullMiB": round(full["sitePackagesBytes"] / 1048576, 2),
            "removedMiB": round((full["sitePackagesBytes"] - inference["sitePackagesBytes"]) / 1048576, 2),
            "ratio": round(full["sitePackagesBytes"] / inference["sitePackagesBytes"], 2)
            if inference["sitePackagesBytes"]
            else None,
            "distributionsInference": inference["distributions"],
            "distributionsFull": full["distributions"],
        },
        "heavyPackagesOnlyInFull": [
            {"name": item["name"], "version": item["version"], "bytes": item["bytes"]}
            for item in full["heavy"]
            if item["name"].lower() not in {pkg["name"].lower() for pkg in inference["packages"]}
        ],
    }

    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = ["=== Phase 5 dependency size (installed bytes, RECORD-based) ==="]
    for item in results:
        lines.append(
            f"{item['venv']}: {item['distributions']} distributions, "
            f"{item['sitePackagesBytes'] / 1048576:.2f} MiB on disk"
        )
    comp = payload["comparison"]
    lines.append("")
    lines.append(
        f"inference vs full: {comp['inferenceMiB']} MiB vs {comp['fullMiB']} MiB "
        f"-> removed {comp['removedMiB']} MiB, full/inference = {comp['ratio']}x"
    )
    lines.append("")
    lines.append("heavy packages present only in the full env:")
    for item in payload["heavyPackagesOnlyInFull"]:
        lines.append(f"  {item['bytes'] / 1048576:9.2f} MiB  {item['name']}=={item['version']}")
    lines.append("")
    lines.append(f"inference top 10:")
    for item in inference["top15"][:10]:
        lines.append(f"  {item['bytes'] / 1048576:9.2f} MiB  {item['name']}=={item['version']}")
    text = "\n".join(lines)
    print(text)
    Path(str(out).replace(".json", ".txt")).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
