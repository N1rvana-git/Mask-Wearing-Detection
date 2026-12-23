#!/usr/bin/env python
"""Rebuild a clean 3-class YOLO mask-detection dataset from the raw sources.

Sources (all under ``--root``):

  A  ``datasets/``       3-class YOLO txt, split already provided:
                          0=R_mask, 1=W_mask, 2=N_mask.
  B  ``archive/``        Pascal VOC XML + PNG:
                          with_mask -> 0, mask_weared_incorrect -> 1,
                          without_mask -> 2. Split deterministically 80/10/10.
  C  ``29829-main/29829-main/mark-datas.zip`` (optional, --include-mark-datas)
                          2-class YOLO (0=no_mask, 1=mask), label dir spelled
                          ``lables/``; remapped 0->2, 1->0. Images byte-identical
                          to an already-copied A/B image are dropped.

Every image is copied byte-for-byte (no re-encoding); every label is validated
before anything is written. Files that fail validation are skipped and listed
in ``manifest.json``. Output goes to ``--out`` (cleared first with a printed
file count) and the generated dataset YAML is written to ``--yaml``.

Usage:
    python scripts/build_clean_dataset.py \
      --root E:/graduation_project/all-maskdataset \
      --out  E:/graduation_project/all-maskdataset/combined_v3 \
      --yaml data/mask_detection_clean.yaml \
      --seed 42 \
      [--include-mark-datas]
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import shutil
import sys
import zipfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import yaml
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = Path("E:/graduation_project/all-maskdataset")
CLASS_NAMES = ["R_mask", "W_mask", "N_mask"]
SPLITS = ("train", "val", "test")
A_IMAGE_EXTS = {".jpg"}
ALL_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
VOC_CLASS_MAP = {
    "with_mask": 0,
    "mask_weared_incorrect": 1,
    "without_mask": 2,
}
ZIP_IMAGE_RE = ("mark-datas/images/",)
ZIP_LABEL_DIRS = ("mark-datas/lables/", "mark-datas/labels/")


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def labels_rel_for(images_rel: str) -> Path:
    """Derive the labels directory from an images directory (images->labels)."""
    return Path(str(images_rel).replace("images", "labels"))


def validate_yolo_line(line: str) -> tuple[tuple[int, float, float, float, float] | None, str | None]:
    """Validate one YOLO label line. Returns ((cls,cx,cy,w,h), error)."""
    parts = line.split()
    if len(parts) != 5:
        return None, f"expected 5 columns, got {len(parts)}"
    try:
        cls = int(parts[0])
    except ValueError:
        return None, f"class id is not an integer: {parts[0]!r}"
    try:
        cx, cy, w, h = (float(x) for x in parts[1:])
    except ValueError:
        return None, "coordinate is not a float"
    if cls not in (0, 1, 2):
        return None, f"class id {cls} not in {{0,1,2}}"
    # NaN / inf fail all of these comparisons, so they are rejected too.
    if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
        return None, f"coordinate out of range: cx={cx}, cy={cy}, w={w}, h={h}"
    return (cls, cx, cy, w, h), None


def parse_label_text(text: str) -> tuple[list[tuple[int, float, float, float, float]] | None, str | None]:
    """Parse a YOLO label file; blank lines are ignored."""
    rows: list[tuple[int, float, float, float, float]] = []
    for lineno, raw in enumerate(text.splitlines(), start=1):
        if not raw.strip():
            continue
        row, err = validate_yolo_line(raw)
        if err is not None:
            return None, f"line {lineno}: {err}"
        assert row is not None
        rows.append(row)
    if not rows:
        return None, "no label lines"
    return rows, None


def parse_c_label_text(text: str) -> tuple[list[tuple[int, float, float, float, float]] | None,
                                            int, str | None]:
    """Parse a source-C (2-class) label, dropping unknown class ids."""
    rows: list[tuple[int, float, float, float, float]] = []
    dropped_unknown = 0
    for lineno, raw in enumerate(text.splitlines(), start=1):
        if not raw.strip():
            continue
        parts = raw.split()
        if len(parts) != 5:
            return None, dropped_unknown, f"line {lineno}: expected 5 columns, got {len(parts)}"
        try:
            cls = int(parts[0])
        except ValueError:
            return None, dropped_unknown, f"line {lineno}: class id is not an integer: {parts[0]!r}"
        try:
            cx, cy, w, h = (float(x) for x in parts[1:])
        except ValueError:
            return None, dropped_unknown, f"line {lineno}: coordinate is not a float"
        if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            return None, dropped_unknown, (
                f"line {lineno}: coordinate out of range: cx={cx}, cy={cy}, w={w}, h={h}")
        if cls not in (0, 1):
            dropped_unknown += 1
            continue
        rows.append((cls, cx, cy, w, h))
    if not rows:
        return None, dropped_unknown, "no valid 0/1 class boxes"
    return rows, dropped_unknown, None


def verify_image_file(path: Path) -> str | None:
    """Return None if the image is readable, else an error string."""
    try:
        with Image.open(path) as im:
            im.verify()
        return None
    except Exception as exc:  # PIL raises many exception types
        return f"unreadable image: {type(exc).__name__}: {exc}"


def verify_image_bytes(data: bytes) -> str | None:
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.verify()
        return None
    except Exception as exc:
        return f"unreadable image: {type(exc).__name__}: {exc}"


def format_label_line(cls: int, cx: float, cy: float, w: float, h: float) -> str:
    return f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def guard_output_dir(out: Path, root: Path) -> None:
    """Refuse to clear the raw root/sources or the historical combined_dataset."""
    out_r = out.resolve()
    root_r = root.resolve()
    repo_r = PROJECT_ROOT.resolve()
    historical = (repo_r / "data" / "combined_dataset").resolve()

    if out_r == root_r or out_r == repo_r or out_r == historical:
        raise RuntimeError(f"refusing to clear protected directory: {out_r}")
    if out_r in root_r.parents:
        raise RuntimeError(f"refusing to clear an ancestor of the raw root: {out_r}")
    if out_r in repo_r.parents:
        raise RuntimeError(f"refusing to clear an ancestor of the repository: {out_r}")
    for src in (root_r / "datasets", root_r / "archive", root_r / "29829-main"):
        src_r = src.resolve()
        if out_r == src_r or out_r in src_r.parents or src_r in out_r.parents:
            raise RuntimeError(f"refusing to clear a raw source directory: {src_r}")
    if out_r == historical or historical in out_r.parents:
        raise RuntimeError(f"refusing to write inside the historical dataset: {historical}")


# --------------------------------------------------------------------------- #
# Builder
# --------------------------------------------------------------------------- #
class Builder:
    def __init__(self, root: Path, out: Path, seed: int, include_c: bool):
        self.root = root
        self.out = out
        self.seed = seed
        self.include_c = include_c
        self.sources_enabled = ["A", "B"] + (["C"] if include_c else [])

        self.counts: dict[str, dict[str, Any]] = {
            split: {
                src: {"images": 0, "instances": {"0": 0, "1": 0, "2": 0}}
                for src in self.sources_enabled
            }
            for split in SPLITS
        }
        self.skipped: list[dict[str, Any]] = []
        self.ignored_orphan_labels: dict[str, int] = {split: 0 for split in SPLITS}
        self.hash_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.migration_records: list[dict[str, Any]] = []
        self.dedupe_detail: dict[str, int] = {"A": 0, "B": 0, "C_internal": 0, "other": 0}
        self.dedupe_dropped = 0
        self.consistency: dict[str, Any] | None = None
        self.source_stats: dict[str, Any] = {
            "B": {"xml_files": 0, "unknown_class_objects": 0, "invalid_objects": 0,
                  "size_mismatch": 0, "missing_image": 0, "exact_duplicate_images": 0},
            "C": {"zip_images": 0, "dropped_unknown_class_objects": 0,
                  "label_missing": 0},
        }

    # ----- generic -----
    def skip(self, source: str, split: str, file: str, reason: str) -> None:
        entry = {"source": source, "split": split, "file": file, "reason": reason}
        self.skipped.append(entry)

    def _add_image(self, split: str, source: str, rows_list: list[list[tuple]]) -> None:
        """rows_list: one list of (cls,cx,cy,w,h) rows per accepted image."""
        bucket = self.counts[split][source]
        for rows in rows_list:
            bucket["images"] += 1
            for row in rows:
                bucket["instances"][str(row[0])] += 1

    def _record_hash(self, split: str, source: str, image_name: str, digest: str,
                     classes: set[int]) -> None:
        self.hash_records[digest].append({
            "source": source,
            "split": split,
            "image": image_name,
            "classes": sorted(classes),
        })

    def _copy_image(self, src: Path, split: str, source: str, new_name: str,
                    rows: list[tuple]) -> None:
        dst = self.out / "images" / split / new_name
        shutil.copy2(src, dst)
        digest = sha256_file(dst)
        classes = {row[0] for row in rows}
        self._record_hash(split, source, new_name, digest, classes)

    def _write_label(self, split: str, source: str, stem: str, text: str) -> None:
        dst = self.out / "labels" / split / f"{stem}.txt"
        dst.write_text(text, encoding="utf-8")

    # ----- source A -----
    def process_source_a(self) -> None:
        print("\n[A] datasets/ (3-class YOLO, keep split)")
        img_root = self.root / "datasets" / "images"
        lbl_root = self.root / "datasets" / "labels"
        if not img_root.is_dir():
            raise RuntimeError(f"source A image root not found: {img_root}")

        for split in SPLITS:
            img_dir = img_root / split
            lbl_dir = lbl_root / split
            images = sorted(
                p for p in img_dir.iterdir()
                if p.is_file() and p.suffix.lower() in A_IMAGE_EXTS
            ) if img_dir.is_dir() else []
            image_stems = {p.stem for p in images}

            labels = sorted(p for p in lbl_dir.glob("*.txt")) if lbl_dir.is_dir() else []
            orphans = [p for p in labels if p.stem not in image_stems]
            self.ignored_orphan_labels[split] = len(orphans)

            accepted: list[list[tuple]] = []
            for img in images:
                lbl = lbl_dir / f"{img.stem}.txt"
                if not lbl.is_file():
                    self.skip("A", split, img.name, "missing label file")
                    continue
                err = verify_image_file(img)
                if err is not None:
                    self.skip("A", split, img.name, err)
                    continue
                try:
                    text = lbl.read_text(encoding="utf-8")
                except Exception as exc:
                    self.skip("A", split, img.name, f"label unreadable: {exc}")
                    continue
                rows, err = parse_label_text(text)
                if err is not None:
                    self.skip("A", split, f"{img.name} ({lbl.name})", f"invalid label: {err}")
                    continue
                assert rows is not None

                new_img = f"main_{img.name}"
                new_stem = f"main_{img.stem}"
                self._copy_image(img, split, "A", new_img, rows)
                shutil.copy2(lbl, self.out / "labels" / split / f"{new_stem}.txt")
                accepted.append(rows)

            self._add_image(split, "A", accepted)
            print(f"  {split}: images={len(images)} accepted={len(accepted)} "
                  f"ignored_orphan_labels={len(orphans)} skipped={len(images) - len(accepted)}")

    # ----- source B -----
    def _read_voc_samples(self) -> list[dict[str, Any]]:
        xml_dir = self.root / "archive" / "annotations"
        img_dir = self.root / "archive" / "images"
        if not xml_dir.is_dir():
            raise RuntimeError(f"source B annotation dir not found: {xml_dir}")
        xml_files = sorted(xml_dir.glob("*.xml"))
        self.source_stats["B"]["xml_files"] = len(xml_files)
        samples: list[dict[str, Any]] = []
        stats = self.source_stats["B"]
        seen_hashes: dict[str, str] = {}

        for xml_path in xml_files:
            try:
                root = ET.parse(xml_path).getroot()
            except Exception as exc:
                self.skip("B", "unassigned", xml_path.name, f"XML parse error: {exc}")
                continue

            fn_el = root.find("filename")
            filename = fn_el.text.strip() if fn_el is not None and fn_el.text else ""
            if not filename:
                self.skip("B", "unassigned", xml_path.name, "XML has no <filename>")
                continue
            img_path = img_dir / filename
            if not img_path.is_file():
                stats["missing_image"] += 1
                self.skip("B", "unassigned", xml_path.name,
                          f"image not found by <filename>: {filename}")
                continue

            err = verify_image_file(img_path)
            if err is not None:
                self.skip("B", "unassigned", filename, err)
                continue
            try:
                with Image.open(img_path) as im:
                    real_w, real_h = im.size
            except Exception as exc:
                self.skip("B", "unassigned", filename,
                          f"cannot read image size: {type(exc).__name__}: {exc}")
                continue

            size_el = root.find("size")
            try:
                xml_w = int(size_el.find("width").text)  # type: ignore[union-attr]
                xml_h = int(size_el.find("height").text)  # type: ignore[union-attr]
            except Exception:
                self.skip("B", "unassigned", filename, "XML <size> missing or invalid")
                continue
            if abs(xml_w - real_w) > 2 or abs(xml_h - real_h) > 2:
                stats["size_mismatch"] += 1
                self.skip("B", "unassigned", filename,
                          f"XML size {xml_w}x{xml_h} != image size {real_w}x{real_h} (diff > 2px)")
                continue

            lines: list[str] = []
            rows: list[tuple] = []
            for obj in root.findall("object"):
                name_el = obj.find("name")
                cls_name = name_el.text.strip() if name_el is not None and name_el.text else ""
                if cls_name not in VOC_CLASS_MAP:
                    stats["unknown_class_objects"] += 1
                    continue
                cls = VOC_CLASS_MAP[cls_name]
                box = obj.find("bndbox")
                if box is None:
                    stats["invalid_objects"] += 1
                    continue
                try:
                    xmin = float(box.find("xmin").text)  # type: ignore[union-attr]
                    ymin = float(box.find("ymin").text)  # type: ignore[union-attr]
                    xmax = float(box.find("xmax").text)  # type: ignore[union-attr]
                    ymax = float(box.find("ymax").text)  # type: ignore[union-attr]
                except Exception:
                    stats["invalid_objects"] += 1
                    continue
                cx = (xmin + xmax) / 2.0 / xml_w
                cy = (ymin + ymax) / 2.0 / xml_h
                w = (xmax - xmin) / xml_w
                h = (ymax - ymin) / xml_h
                line = format_label_line(cls, cx, cy, w, h)
                row, err = validate_yolo_line(line)
                if err is not None:
                    stats["invalid_objects"] += 1
                    continue
                assert row is not None
                lines.append(line)
                rows.append(row)

            if not lines:
                self.skip("B", "unassigned", filename, "no valid boxes after class/size validation")
                continue
            # Byte-identical images under different filenames exist in this
            # source. Keep the first filename (sorted) so the same image can
            # never land in two splits (ultralytics would leak it).
            digest = sha256_file(img_path)
            if digest in seen_hashes:
                stats["exact_duplicate_images"] += 1
                self.skip("B", "unassigned", filename,
                          f"exact duplicate image (SHA256 matches {seen_hashes[digest]})")
                continue
            seen_hashes[digest] = filename
            samples.append({
                "name": filename,
                "path": img_path,
                "lines": lines,
                "rows": rows,
                "classes": {row[0] for row in rows},
                "has_w": any(row[0] == 1 for row in rows),
            })
        return samples

    def process_source_b(self) -> None:
        print("\n[B] archive/ (VOC XML -> YOLO, 80/10/10 split)")
        samples = self._read_voc_samples()

        w_samples = [s for s in samples if s["has_w"]]
        other_samples = [s for s in samples if not s["has_w"]]
        # Two independent RNGs, both seeded with --seed (explicit, reproducible).
        random.Random(self.seed).shuffle(w_samples)
        random.Random(self.seed).shuffle(other_samples)

        def assign(items: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
            n = len(items)
            n_train = int(round(n * 0.8))
            n_val = int(round(n * 0.1))
            return {
                "train": items[:n_train],
                "val": items[n_train:n_train + n_val],
                "test": items[n_train + n_val:],
            }

        assigned: dict[str, list[dict[str, Any]]] = {split: [] for split in SPLITS}
        w_assigned = assign(w_samples)
        other_assigned = assign(other_samples)
        for split in SPLITS:
            assigned[split] = w_assigned[split] + other_assigned[split]

        def w_count(split: str) -> int:
            return sum(1 for s in assigned[split] if s["has_w"])

        print(f"  W_mask images: total={len(w_samples)} initial "
              f"train/val/test={len(w_assigned['train'])}/{len(w_assigned['val'])}/{len(w_assigned['test'])}")
        print(f"  other images : total={len(other_samples)} initial "
              f"train/val/test={len(other_assigned['train'])}/{len(other_assigned['val'])}/{len(other_assigned['test'])}")

        # Guarantee >=5 images containing W_mask in val and test.
        for target in ("val", "test"):
            while w_count(target) < 5:
                cand = next((s for s in assigned["train"] if s["has_w"]), None)
                if cand is None:
                    raise RuntimeError(
                        f"cannot reach 5 W_mask images in {target}: train has no W_mask image left")
                assigned["train"].remove(cand)
                assigned[target].append(cand)
                rec = {"file": cand["name"], "from": "train", "to": target,
                       "w_images_in_target": w_count(target)}
                self.migration_records.append(rec)
                print(f"  [migrate] {cand['name']}: train -> {target} "
                      f"(W_mask images in {target} = {w_count(target)})")

        for split in SPLITS:
            accepted: list[list[tuple]] = []
            for s in sorted(assigned[split], key=lambda x: x["name"]):
                stem = Path(s["name"]).stem
                new_img = f"kag_{s['name']}"
                self._copy_image(s["path"], split, "B", new_img, s["rows"])
                self._write_label(split, "B", f"kag_{stem}", "\n".join(s["lines"]) + "\n")
                accepted.append(s["rows"])
            self._add_image(split, "B", accepted)
            print(f"  {split}: images={len(assigned[split])} accepted={len(accepted)}")

        print(f"  B stats: {self.source_stats['B']}")
        print(f"  W_mask val images={w_count('val')} test images={w_count('test')}")

    # ----- source C -----
    def process_source_c(self) -> None:
        print("\n[C] 29829-main/29829-main/mark-datas.zip (2-class YOLO -> remap 0->2, 1->0)")
        zip_path = self.root / "29829-main" / "29829-main" / "mark-datas.zip"
        if not zip_path.is_file():
            raise RuntimeError(f"source C zip not found: {zip_path}")

        with zipfile.ZipFile(zip_path) as zf:
            names = set(zf.namelist())
            label_by_stem: dict[tuple[str, str], str] = {}
            for n in names:
                if not n.endswith(".txt"):
                    continue
                for prefix in ZIP_LABEL_DIRS:
                    if n.startswith(prefix):
                        rest = n[len(prefix):].split("/")
                        if len(rest) == 2:
                            label_by_stem[(rest[0], Path(rest[1]).stem)] = n
                        break

            image_entries: list[tuple[str, str, str]] = []
            for n in sorted(names):
                if not any(n.startswith(p) for p in ZIP_IMAGE_RE):
                    continue
                if Path(n).suffix.lower() not in ALL_IMAGE_EXTS:
                    continue
                rest = n[len("mark-datas/images/"):].split("/")
                if len(rest) != 2 or rest[0] not in ("train", "val"):
                    continue
                image_entries.append((rest[0], rest[1], n))
            image_entries.sort(key=lambda t: (t[0], t[1]))

            self.source_stats["C"]["zip_images"] = len(image_entries)
            duplicates: list[dict[str, Any]] = []
            to_write: list[dict[str, Any]] = []
            seen_c_hashes: set[str] = set()
            dropped_unknown = 0

            for split, name, entry in image_entries:
                stem = Path(name).stem
                lbl_entry = label_by_stem.get((split, stem))
                if lbl_entry is None:
                    self.source_stats["C"]["label_missing"] += 1
                    self.skip("C", split, name, "missing label entry in zip")
                    continue
                try:
                    label_text = zf.read(lbl_entry).decode("utf-8")
                except Exception as exc:
                    self.skip("C", split, name, f"label unreadable: {exc}")
                    continue
                raw_rows, dropped, err = parse_c_label_text(label_text)
                dropped_unknown += dropped
                if err is not None or raw_rows is None:
                    self.skip("C", split, name, f"invalid label: {err}")
                    continue
                # Validate image bytes before deciding anything about the image.
                try:
                    img_bytes = zf.read(entry)
                except Exception as exc:
                    self.skip("C", split, name, f"image read error: {exc}")
                    continue
                err = verify_image_bytes(img_bytes)
                if err is not None:
                    self.skip("C", split, name, err)
                    continue
                digest = sha256_bytes(img_bytes)

                # Remap the 2-class labels into the 3-class scheme.
                remapped: list[tuple] = []
                for cls, cx, cy, w, h in raw_rows:
                    new_cls = 2 if cls == 0 else 0
                    line = format_label_line(new_cls, cx, cy, w, h)
                    row, verr = validate_yolo_line(line)
                    if verr is not None or row is None:
                        self.skip("C", split, name, f"remapped label invalid: {verr}")
                        remapped = []
                        break
                    remapped.append(row)
                if not remapped:
                    # Either the remap validation failed (already recorded) or
                    # there were no 0/1 boxes (impossible after parse_c_label_text).
                    if not any(e for e in self.skipped[-1:] if e["file"] == name):
                        self.skip("C", split, name, "no valid boxes after remap")
                    continue

                zip_classes = {row[0] for row in raw_rows}
                if digest in self.hash_records or digest in seen_c_hashes:
                    self.dedupe_dropped += 1
                    matches = self.hash_records.get(digest, [])
                    srcs = {m["source"] for m in matches}
                    if not matches and digest in seen_c_hashes:
                        self.dedupe_detail["C_internal"] += 1
                    elif "A" in srcs:
                        self.dedupe_detail["A"] += 1
                    elif "B" in srcs:
                        self.dedupe_detail["B"] += 1
                    else:
                        self.dedupe_detail["other"] += 1
                    a_match = next((m for m in matches if m["source"] == "A"), None)
                    duplicates.append({
                        "zip": f"{split}/{name}",
                        "zip_classes": zip_classes,
                        "a_classes": set(a_match["classes"]) if a_match else None,
                        "a_image": a_match["image"] if a_match else None,
                    })
                    continue

                seen_c_hashes.add(digest)
                to_write.append({
                    "split": split,
                    "name": name,
                    "entry": entry,
                    "label_entry": lbl_entry,
                    "digest": digest,
                    "rows": remapped,
                    "lines": [format_label_line(*r) for r in remapped],
                })

            # Consistency self-check MUST run before any source-C write.
            matrix = {0: {0: 0, 1: 0, 2: 0}, 1: {0: 0, 1: 0, 2: 0}}
            n_zip0 = n_zip1 = 0
            bad0 = bad1 = 0
            good0 = good1 = 0
            compared_a = 0
            for d in duplicates:
                a_cls = d["a_classes"]
                if a_cls is None:
                    continue
                compared_a += 1
                zcl = d["zip_classes"]
                if 0 in zcl:
                    n_zip0 += 1
                    for k in range(3):
                        if k in a_cls:
                            matrix[0][k] += 1
                    if 2 in a_cls:
                        good0 += 1
                    if 0 in a_cls:
                        bad0 += 1
                if 1 in zcl:
                    n_zip1 += 1
                    for k in range(3):
                        if k in a_cls:
                            matrix[1][k] += 1
                    if 0 in a_cls:
                        good1 += 1
                    if 2 in a_cls:
                        bad1 += 1

            ratio0 = bad0 / n_zip0 if n_zip0 else 0.0
            ratio1 = bad1 / n_zip1 if n_zip1 else 0.0
            print(f"  dedupe: dropped={self.dedupe_dropped} detail={self.dedupe_detail} "
                  f"(compared with A={compared_a})")
            print("  consistency matrix (rows = zip class present, cols = A label class set):")
            print("    zip\\A    contains0  contains1  contains2")
            for c in (0, 1):
                print(f"    {c}        {matrix[c][0]:>9}  {matrix[c][1]:>9}  {matrix[c][2]:>9}")
            print(f"  zip 0 -> A contains 2 : {good0}/{n_zip0} (bad: A contains 0 = {bad0}/{n_zip0} = {ratio0:.2%})")
            print(f"  zip 1 -> A contains 0 : {good1}/{n_zip1} (bad: A contains 2 = {bad1}/{n_zip1} = {ratio1:.2%})")
            if ratio0 > 0.10 or ratio1 > 0.10:
                raise RuntimeError(
                    "source C remap assumption rejected: contradiction ratio exceeds 10% "
                    f"(zip0->A contains0 = {ratio0:.2%}, zip1->A contains2 = {ratio1:.2%}); "
                    "no source C images were written")
            if n_zip0 == 0 or n_zip1 == 0:
                raise RuntimeError(
                    "source C consistency self-check could not be evaluated: "
                    f"duplicate-with-A images containing zip class 0 = {n_zip0}, class 1 = {n_zip1}")
            self.consistency = {
                "matrix_rows_zip_class_0_1_cols_A_contains_class_0_1_2": matrix,
                "compared_with_A": compared_a,
                "zip_class0_images": n_zip0,
                "zip_class1_images": n_zip1,
                "zip0_A_contains2": good0,
                "zip1_A_contains0": good1,
                "zip0_A_contains0_ratio": ratio0,
                "zip1_A_contains2_ratio": ratio1,
                "passed": True,
            }

            # Source C non-duplicates are written only after the self-check passed.
            for rec in to_write:
                split = rec["split"]
                new_img = f"mk_{rec['name']}"
                dst = self.out / "images" / split / new_img
                with zf.open(rec["entry"]) as fsrc, dst.open("wb") as fdst:
                    shutil.copyfileobj(fsrc, fdst)
                self._write_label(split, "C", f"mk_{Path(rec['name']).stem}",
                                  "\n".join(rec["lines"]) + "\n")
                self._record_hash(split, "C", new_img, rec["digest"],
                                  {row[0] for row in rec["rows"]})
                self._add_image(split, "C", [rec["rows"]])
            self.source_stats["C"]["dropped_unknown_class_objects"] = dropped_unknown
            print(f"  C written: {len(to_write)} (train/val only), "
                  f"dropped_unknown_class_objects={dropped_unknown}")

    # ----- final checks & outputs -----
    def cross_split_duplicates(self) -> dict[str, list[str]]:
        by_hash: dict[str, set[str]] = defaultdict(set)
        files: dict[str, list[str]] = defaultdict(list)
        for split in SPLITS:
            d = self.out / "images" / split
            if not d.is_dir():
                continue
            for p in sorted(d.iterdir()):
                if p.is_file() and p.suffix.lower() in ALL_IMAGE_EXTS:
                    h = sha256_file(p)
                    by_hash[h].add(split)
                    files[h].append(f"{split}/{p.name}")
        return {h: sorted(files[h]) for h, splits in by_hash.items() if len(splits) > 1}

    def write_yaml(self, yaml_path: Path) -> None:
        yaml_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "path": self.out.resolve().as_posix(),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "nc": 3,
            "names": list(CLASS_NAMES),
        }
        yaml_path.write_text(
            yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )

    def write_manifest(self, yaml_path: Path, cross: dict[str, list[str]]) -> dict[str, Any]:
        totals: dict[str, Any] = {}
        for split in SPLITS:
            inst = {"0": 0, "1": 0, "2": 0}
            n_img = 0
            for src in self.sources_enabled:
                n_img += self.counts[split][src]["images"]
                for c in ("0", "1", "2"):
                    inst[c] += self.counts[split][src]["instances"][c]
            totals[split] = {"images": n_img, "instances": inst}

        skipped_by_source_split: dict[str, dict[str, int]] = defaultdict(dict)
        for entry in self.skipped:
            key = entry["source"]
            split = entry["split"]
            skipped_by_source_split[key][split] = skipped_by_source_split[key].get(split, 0) + 1

        manifest: dict[str, Any] = {
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "root": self.root.resolve().as_posix(),
            "out": self.out.resolve().as_posix(),
            "yaml": yaml_path.resolve().as_posix(),
            "seed": self.seed,
            "sources": {
                "A": True,
                "B": True,
                "C": bool(self.include_c),
            },
            "class_names": list(CLASS_NAMES),
            "counts": self.counts,
            "totals": totals,
            "skipped": self.skipped,
            "skipped_by_source_split": dict(skipped_by_source_split),
            "ignored_orphan_labels": self.ignored_orphan_labels,
            "ignored_orphan_labels_total": sum(self.ignored_orphan_labels.values()),
            "dedupe_dropped": self.dedupe_dropped,
            "dedupe_detail": self.dedupe_detail,
            "cross_split_exact_dupes": len(cross),
            "cross_split_exact_dupes_detail": cross,
            "source_b_stats": self.source_stats["B"],
            "source_b_migrations": self.migration_records,
            "source_c_stats": self.source_stats["C"],
            "source_c_consistency": self.consistency,
        }
        (self.out / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        return manifest


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(DEFAULT_ROOT), help="raw dataset root")
    ap.add_argument("--out", default=None, help="output dataset root (default: <root>/combined_v3)")
    ap.add_argument("--yaml", default="data/mask_detection_clean.yaml",
                    help="dataset YAML to write (relative paths resolve from repo root)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--include-mark-datas", action="store_true",
                    help="also include source C (mark-datas.zip) with dedupe + self-check")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    root = Path(args.root)
    if not root.is_dir():
        print(f"[error] root not found: {root}")
        return 1
    out = Path(args.out) if args.out else root / "combined_v3"
    yaml_path = Path(args.yaml)
    if not yaml_path.is_absolute():
        yaml_path = PROJECT_ROOT / yaml_path

    guard_output_dir(out, root)

    # Clear the output directory, printing how many files will be removed.
    if out.exists():
        if out.is_dir():
            n_files = sum(1 for p in out.rglob("*") if p.is_file())
            n_dirs = sum(1 for p in out.rglob("*") if p.is_dir())
            print(f"[out] clearing existing {out} (files={n_files}, subdirs={n_dirs})")
            shutil.rmtree(out)
        else:
            print(f"[out] removing existing file {out}")
            out.unlink()
    for split in SPLITS:
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("CLEAN 3-CLASS DATASET BUILD")
    print("=" * 78)
    print(f"root : {root.resolve()}")
    print(f"out  : {out.resolve()}")
    print(f"yaml : {yaml_path.resolve()}")
    print(f"seed : {args.seed}   include_source_C={args.include_mark_datas}")

    builder = Builder(root=root, out=out, seed=args.seed,
                      include_c=args.include_mark_datas)
    builder.process_source_a()
    builder.process_source_b()
    if args.include_mark_datas:
        builder.process_source_c()

    cross = builder.cross_split_duplicates()
    builder.write_yaml(yaml_path)
    manifest = builder.write_manifest(yaml_path, cross)

    # Human-readable summary tables.
    print("\n" + "=" * 78)
    print("SUMMARY: images by split x source")
    print("=" * 78)
    header = f"{'split':<8}" + "".join(f"{src:>10}" for src in builder.sources_enabled) + f"{'total':>10}"
    print(header)
    for split in SPLITS:
        row = f"{split:<8}"
        total = 0
        for src in builder.sources_enabled:
            n = builder.counts[split][src]["images"]
            total += n
            row += f"{n:>10}"
        row += f"{total:>10}"
        print(row)

    print("\nSUMMARY: instances by split x class")
    print(f"{'split':<8}{'R_mask':>10}{'W_mask':>10}{'N_mask':>10}{'total':>10}")
    for split in SPLITS:
        inst = manifest["totals"][split]["instances"]
        total = sum(inst.values())
        print(f"{split:<8}{inst['0']:>10}{inst['1']:>10}{inst['2']:>10}{total:>10}")

    print("\nSUMMARY: checks")
    print(f"  ignored_orphan_labels={builder.ignored_orphan_labels} "
          f"(total={sum(builder.ignored_orphan_labels.values())})")
    print(f"  skipped={len(builder.skipped)}")
    for entry in builder.skipped:
        print(f"    - [{entry['source']}/{entry['split']}] {entry['file']}: {entry['reason']}")
    print(f"  dedupe_dropped={builder.dedupe_dropped} detail={builder.dedupe_detail}")
    print(f"  cross_split_exact_dupes={len(cross)}")
    if cross:
        for h, files in list(cross.items())[:20]:
            print(f"    - {h[:16]}...: {files}")
    print(f"  manifest: {out / 'manifest.json'}")
    print(f"  yaml    : {yaml_path}")

    if cross:
        print("[error] cross-split exact duplicates found; refusing to declare the dataset clean")
        return 1
    print("[done] clean dataset rebuilt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
