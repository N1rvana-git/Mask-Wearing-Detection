#!/usr/bin/env python
"""Verify the frozen golden test vector (v1 default, or all three v2 vectors).

Checks, in order:

1. ``sample.jpg`` SHA256 matches ``expected.json``.
2. Re-running the frozen preprocessing contract reproduces the recorded tensor
   statistics (mean / std / first 10 values).
3. Each of the three edge models still produces the recorded detection list.

Usage
-----
    python scripts/verify_golden.py
    python scripts/verify_golden.py --generation v2
    python scripts/verify_golden.py --model fp16

Exit code 0 means the golden vector is reproducible on this machine.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import edge_common as ec  # noqa: E402

# Tolerances: re-running the same deterministic pipeline should reproduce the
# recorded numbers; these bounds only absorb last-bit float32 differences.
TENSOR_MEAN_TOL = 1e-5
TENSOR_STD_TOL = 1e-5
TENSOR_VALUE_TOL = 1e-7
BBOX_TOL = 1e-2
CONF_TOL = 1e-4


def _load_manifest(directory: Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    for line in (directory / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) >= 2:
            entries[parts[1]] = parts[0]
    return entries


def verify_v2(spec: ec.GenerationSpec, args: argparse.Namespace) -> int:
    """Validate MANIFEST + every expected file; any single failure returns nonzero."""

    failures: list[str] = []
    expected_names = ("expected.json", "expected_r_mask.json", "expected_w_mask.json")
    print("=" * 72)
    print(" GOLDEN V2 VECTOR VERIFICATION")
    print("=" * 72)

    manifest_path = spec.golden_dir / "MANIFEST.sha256"
    if not manifest_path.is_file():
        print(f"[manifest]        FAIL  missing {manifest_path}")
        failures.append("MANIFEST.sha256 missing")
        manifest: dict[str, str] = {}
    else:
        manifest = _load_manifest(spec.golden_dir)
        manifest_ok = True
        for name, expected_sha in manifest.items():
            target = spec.golden_dir / name
            if not target.is_file():
                print(f"[manifest:{name}] FAIL  missing")
                failures.append(f"manifest missing {name}")
                manifest_ok = False
                continue
            actual_sha = ec.sha256_file(target)
            if actual_sha != expected_sha:
                print(f"[manifest:{name}] FAIL  {actual_sha} != {expected_sha}")
                failures.append(f"manifest sha256 {name}")
                manifest_ok = False
        print(f"[manifest]        {'PASS' if manifest_ok else 'FAIL'}  {len(manifest)} file(s)")

    verified = 0
    targets = [args.model] if args.model else list(ec.MODEL_NAMES)
    for expected_name in expected_names:
        print("-" * 72)
        print(f"[vector] {expected_name}")
        expected_path = spec.golden_dir / expected_name
        if not expected_path.is_file():
            print(f"  [FAIL] missing {expected_path}")
            failures.append(f"missing {expected_name}")
            continue
        expected = json.loads(expected_path.read_text(encoding="utf-8"))
        if manifest and expected_name not in manifest:
            print(f"  [FAIL] {expected_name} is not covered by MANIFEST.sha256")
            failures.append(f"manifest omission {expected_name}")
        if expected.get("schema_version") != 1:
            print(f"  [FAIL] schema_version={expected.get('schema_version')!r}, expected 1")
            failures.append(f"{expected_name} schema_version")

        vector_ok = True
        sample = spec.golden_dir / expected["image"]["filename"]
        if not sample.is_file():
            print(f"  [image sha256]    FAIL  missing {sample.name}")
            failures.append(f"{expected_name} image missing")
            continue
        image_sha = ec.sha256_file(sample)
        ok = image_sha == expected["image"]["sha256"]
        print(f"  [image sha256]    {'PASS' if ok else 'FAIL'}  {image_sha}")
        if not ok:
            failures.append(f"{expected_name} image sha256")
            vector_ok = False

        image = ec.cv2.imread(str(sample), ec.cv2.IMREAD_COLOR)
        ok = image is not None and (image.shape[1], image.shape[0]) == (
            expected["image"]["width"],
            expected["image"]["height"],
        )
        print(f"  [image size]      {'PASS' if ok else 'FAIL'}  {expected['image']['width']}x{expected['image']['height']}")
        if not ok:
            failures.append(f"{expected_name} image size")
            vector_ok = False
            continue

        pre = expected["preprocess"]
        tensor, meta = ec.preprocess(image, pre["mode"], pre["input_size"][0])
        checks = {
            "mode": meta.mode == pre["mode"],
            "scale": abs(meta.scale - pre["scale"]) <= 1e-6,
            "left": meta.left == pre["left"],
            "top": meta.top == pre["top"],
            "shape": list(tensor.shape) == pre["tensor_shape"],
            "mean": abs(float(tensor.mean()) - pre["tensor_mean"]) <= TENSOR_MEAN_TOL,
            "std": abs(float(tensor.std()) - pre["tensor_std"]) <= TENSOR_STD_TOL,
            "first10": np.allclose(tensor.reshape(-1)[:10], pre["tensor_first10"], atol=TENSOR_VALUE_TOL, rtol=0),
        }
        for name, passed in checks.items():
            print(f"  [preprocess:{name:<8}] {'PASS' if passed else 'FAIL'}")
            if not passed:
                failures.append(f"{expected_name} preprocess {name}")
                vector_ok = False

        for name in targets:
            entry = expected["models"][name]
            model_path = ec.PROJECT_ROOT / entry["file"]
            if not model_path.is_file() or model_path.resolve().parent != spec.edge_dir.resolve():
                print(f"  [{name}] FAIL  model path is not a v2 artifact: {entry['file']}")
                failures.append(f"{expected_name} {name} model path")
                vector_ok = False
                continue
            actual_sha = ec.sha256_file(model_path)
            if actual_sha != entry["sha256"]:
                print(f"  [{name}] FAIL  model sha256 mismatch: expected {entry['sha256'][:16]}... got {actual_sha[:16]}...")
                failures.append(f"{expected_name} {name} model sha256")
                vector_ok = False
                continue
            raw = ec.run_session(ec.load_session(model_path), tensor)
            detections = ec.postprocess(raw, meta)
            recorded = entry["detections"]
            problems: list[str] = []
            if len(detections) != len(recorded):
                problems.append(f"count {len(detections)} != {len(recorded)}")
            else:
                for index, (got, want) in enumerate(zip(detections, recorded)):
                    if got["class_id"] != want["class_id"]:
                        problems.append(f"#{index} class {got['class_id']} != {want['class_id']}")
                    if abs(got["confidence"] - want["confidence"]) > CONF_TOL:
                        problems.append(f"#{index} conf {got['confidence']:.6f} != {want['confidence']:.6f}")
                    for axis, (g, w) in enumerate(zip(got["bbox"], want["bbox"])):
                        if abs(g - w) > BBOX_TOL:
                            problems.append(f"#{index} bbox[{axis}] {g:.4f} != {w:.4f}")
            status = "PASS" if not problems else "FAIL"
            print(f"  [{name:<9}] {status}  {len(detections)} detection(s) sha256={actual_sha[:16]}...")
            if problems:
                for problem in problems:
                    print(f"                - {problem}")
                failures.append(f"{expected_name} {name} detections")
                vector_ok = False
        if vector_ok:
            verified += 1

    print("=" * 72)
    if failures:
        print(f"RESULT: FAIL ({len(failures)} check(s)): {failures}")
        return 1
    print(f"RESULT: PASS - {verified}/3 golden v2 vectors reproduced exactly")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generation", choices=("v1", "v2"), default="v1")
    parser.add_argument("--model", default=None, choices=sorted(ec.MODEL_NAMES), help="verify a single model only")
    args = parser.parse_args(argv)
    spec = ec.get_generation(args.generation)
    if spec.name == "v2":
        return verify_v2(spec, args)

    expected_path = spec.golden_dir / "expected.json"
    if not expected_path.is_file():
        print(f"[FAIL] missing {expected_path}", file=sys.stderr)
        return 1
    expected = json.loads(expected_path.read_text(encoding="utf-8"))

    failures: list[str] = []
    print("=" * 72)
    print(" GOLDEN VECTOR VERIFICATION")
    print("=" * 72)

    # 1. image fingerprint
    sample = spec.golden_dir / expected["image"]["filename"]
    image_sha = ec.sha256_file(sample)
    ok = image_sha == expected["image"]["sha256"]
    print(f"[image sha256]    {'PASS' if ok else 'FAIL'}  {image_sha}")
    if not ok:
        failures.append("sample.jpg sha256")

    image = ec.cv2.imread(str(sample), ec.cv2.IMREAD_COLOR)
    ok = image is not None and (image.shape[1], image.shape[0]) == (
        expected["image"]["width"],
        expected["image"]["height"],
    )
    print(f"[image size]      {'PASS' if ok else 'FAIL'}  {expected['image']['width']}x{expected['image']['height']}")
    if not ok:
        failures.append("image size")

    # 2. preprocessing contract
    pre = expected["preprocess"]
    tensor, meta = ec.preprocess(image, pre["mode"], pre["input_size"][0])
    checks = {
        "mode": meta.mode == pre["mode"],
        "scale": abs(meta.scale - pre["scale"]) <= 1e-6,
        "left": meta.left == pre["left"],
        "top": meta.top == pre["top"],
        "shape": list(tensor.shape) == pre["tensor_shape"],
        "mean": abs(float(tensor.mean()) - pre["tensor_mean"]) <= TENSOR_MEAN_TOL,
        "std": abs(float(tensor.std()) - pre["tensor_std"]) <= TENSOR_STD_TOL,
        "first10": np.allclose(tensor.reshape(-1)[:10], pre["tensor_first10"], atol=TENSOR_VALUE_TOL, rtol=0),
    }
    for name, passed in checks.items():
        print(f"[preprocess:{name:<8}] {'PASS' if passed else 'FAIL'}")
        if not passed:
            failures.append(f"preprocess {name}")

    # 3. detections per model
    targets = [args.model] if args.model else list(ec.MODEL_NAMES)
    for name in targets:
        entry = expected["models"][name]
        model_path = ec.PROJECT_ROOT / entry["file"]
        actual_sha = ec.sha256_file(model_path)
        if actual_sha != entry["sha256"]:
            print(f"[{name}] model sha256 MISMATCH: expected {entry['sha256'][:16]}... got {actual_sha[:16]}...")
            failures.append(f"{name} model sha256")
            continue
        raw = ec.run_session(ec.load_session(model_path), tensor)
        detections = ec.postprocess(raw, meta)
        recorded = entry["detections"]

        problems: list[str] = []
        if len(detections) != len(recorded):
            problems.append(f"count {len(detections)} != {len(recorded)}")
        else:
            for index, (got, want) in enumerate(zip(detections, recorded)):
                if got["class_id"] != want["class_id"]:
                    problems.append(f"#{index} class {got['class_id']} != {want['class_id']}")
                if abs(got["confidence"] - want["confidence"]) > CONF_TOL:
                    problems.append(f"#{index} conf {got['confidence']:.6f} != {want['confidence']:.6f}")
                for axis, (g, w) in enumerate(zip(got["bbox"], want["bbox"])):
                    if abs(g - w) > BBOX_TOL:
                        problems.append(f"#{index} bbox[{axis}] {g:.3f} != {w:.3f}")

        status = "PASS" if not problems else "FAIL"
        print(f"[{name:<9}]      {status}  {len(detections)} detection(s) "
              f"sha256={actual_sha[:16]}...")
        if problems:
            for problem in problems:
                print(f"                  - {problem}")
            failures.append(f"{name} detections")

    print("=" * 72)
    if failures:
        print(f"RESULT: FAIL ({len(failures)} check(s)): {failures}")
        return 1
    print("RESULT: PASS - golden vector reproduced exactly")
    return 0


if __name__ == "__main__":
    sys.exit(main())
