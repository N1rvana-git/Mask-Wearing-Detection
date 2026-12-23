#!/usr/bin/env python
"""Read-only acceptance audit for the clean 3-class mask dataset.

Hard checks (any failure -> exit code 1, all failures printed):

  1. YAML loads, nc == 3, names == [R_mask, W_mask, N_mask], path exists.
  2. Per split: 1:1 image/label pairing, >=1 valid label line per file,
     no orphan labels, no classes.txt anywhere under labels/.
  3. Every label line: 5 columns, class_id in {0,1,2}, coordinates in range.
  4. Per split all 3 classes have >0 instances; val/test have >=5 images
     containing W_mask (class 1).
  5. Cross-split exact duplicates (image SHA256) == 0.
  6. Every image passes PIL.Image.open() + verify().
  7. Writes human-check contact sheets: train/val x class0/class1/class2
     (12 random images each, seed=42) plus an overview sheet into --sheets-dir.

Usage:
    python scripts/audit_clean_dataset.py --data data/mask_detection_clean.yaml \
        [--sheets-dir docs/audit/assets/clean_dataset]
"""
from __future__ import annotations

import argparse
import hashlib
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml
from PIL import Image, ImageDraw, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "val", "test")
CLASS_NAMES = ["R_mask", "W_mask", "N_mask"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
COLORS = {0: (0, 190, 0), 1: (255, 170, 0), 2: (225, 30, 30)}
SHEET_COLS, SHEET_ROWS = 4, 3
CELL_W, CELL_H = 320, 250
HEADER_H = 24


def labels_rel_for(images_rel: str) -> Path:
    return Path(str(images_rel).replace("images", "labels"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_line(line: str) -> tuple[tuple[int, float, float, float, float] | None, str | None]:
    parts = line.split()
    if len(parts) != 5:
        return None, f"expected 5 columns, got {len(parts)}"
    try:
        cls = int(parts[0])
    except ValueError:
        return None, f"class id not int: {parts[0]!r}"
    try:
        cx, cy, w, h = (float(x) for x in parts[1:])
    except ValueError:
        return None, "coordinate not float"
    if cls not in (0, 1, 2):
        return None, f"class id {cls} not in {{0,1,2}}"
    if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
        return None, f"coordinate out of range: cx={cx} cy={cy} w={w} h={h}"
    return (cls, cx, cy, w, h), None


def read_label(path: Path) -> tuple[list[tuple[int, float, float, float, float]] | None, str | None]:
    try:
        text = path.read_text(encoding="utf-8")
    except Exception as exc:
        return None, f"unreadable: {type(exc).__name__}: {exc}"
    rows = []
    for lineno, raw in enumerate(text.splitlines(), start=1):
        if not raw.strip():
            continue
        row, err = parse_line(raw)
        if err is not None:
            return None, f"line {lineno}: {err}"
        assert row is not None
        rows.append(row)
    if not rows:
        return None, "no label lines"
    return rows, None


def draw_boxes(im: Image.Image, rows: list[tuple], classes: set[int] | None) -> Image.Image:
    draw = ImageDraw.Draw(im)
    w_img, h_img = im.size
    for cls, cx, cy, w, h in rows:
        if classes is not None and cls not in classes:
            continue
        x1 = max(0.0, (cx - w / 2.0) * w_img)
        y1 = max(0.0, (cy - h / 2.0) * h_img)
        x2 = min(float(w_img - 1), (cx + w / 2.0) * w_img)
        y2 = min(float(h_img - 1), (cy + h / 2.0) * h_img)
        draw.rectangle([x1, y1, x2, y2], outline=COLORS[cls], width=3)
        label = CLASS_NAMES[cls]
        try:
            tb = draw.textbbox((x1 + 2, y1 + 2), label)
            draw.rectangle([tb[0] - 1, tb[1] - 1, tb[2] + 1, tb[3] + 1], fill=COLORS[cls])
            draw.text((x1 + 2, y1 + 2), label, fill=(0, 0, 0))
        except Exception:
            pass
    return im


def make_sheet(items: list[tuple[Path, list[tuple]]], target_classes: set[int],
               out_path: Path, title: str) -> None:
    slots = SHEET_COLS * SHEET_ROWS
    n = max(1, min(slots, len(items)))
    rows = (n + SHEET_COLS - 1) // SHEET_COLS
    sheet = Image.new("RGB", (SHEET_COLS * CELL_W, rows * CELL_H), (18, 18, 18))
    draw = ImageDraw.Draw(sheet)
    for i in range(n):
        if i >= len(items):
            break
        img_path, label_rows = items[i]
        r, c = divmod(i, SHEET_COLS)
        cell = Image.new("RGB", (CELL_W, CELL_H), (30, 30, 30))
        x0, y0 = c * CELL_W, r * CELL_H
        sheet.paste(cell, (x0, y0))
        draw.text((x0 + 4, y0 + 4), f"{title} | {img_path.name}", fill=(240, 240, 240))
        try:
            with Image.open(img_path) as im:
                im = im.convert("RGB")
                im = draw_boxes(im, label_rows, target_classes)
                thumb = ImageOps.contain(im, (CELL_W - 8, CELL_H - HEADER_H - 8))
                sheet.paste(thumb, (x0 + (CELL_W - thumb.width) // 2,
                                    y0 + HEADER_H + (CELL_H - HEADER_H - thumb.height) // 2))
        except Exception as exc:
            draw.text((x0 + 8, y0 + HEADER_H + 8), f"ERROR: {exc}", fill=(255, 80, 80))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, "JPEG", quality=90)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/mask_detection_clean.yaml")
    ap.add_argument("--sheets-dir", default="docs/audit/assets/clean_dataset")
    args = ap.parse_args(argv)

    failures: list[str] = []
    warnings: list[str] = []

    def fail(msg: str) -> None:
        failures.append(msg)
        print(f"[FAIL] {msg}")

    def ok(msg: str) -> None:
        print(f"[pass] {msg}")

    data_yaml = Path(args.data)
    if not data_yaml.is_absolute():
        data_yaml = PROJECT_ROOT / data_yaml
    sheets_dir = Path(args.sheets_dir)
    if not sheets_dir.is_absolute():
        sheets_dir = PROJECT_ROOT / sheets_dir

    print("=" * 78)
    print("CLEAN DATASET AUDIT")
    print("=" * 78)
    print(f"yaml      : {data_yaml.resolve()}")
    print(f"sheets-dir: {sheets_dir.resolve()}")

    # ---- 1. YAML ----
    try:
        cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    except Exception as exc:
        fail(f"YAML could not be loaded: {type(exc).__name__}: {exc}")
        print(f"\nAUDIT RESULT: FAIL ({len(failures)} failure(s))")
        return 1
    if not isinstance(cfg, dict):
        fail("YAML root is not a mapping")
        print(f"\nAUDIT RESULT: FAIL ({len(failures)} failure(s))")
        return 1
    nc = cfg.get("nc")
    names = cfg.get("names")
    if nc != 3:
        fail(f"nc == 3 expected, got {nc!r}")
    if names != CLASS_NAMES:
        fail(f"names == {CLASS_NAMES} expected, got {names!r}")
    path_val = cfg.get("path")
    if path_val is None:
        fail("YAML has no 'path'")
        base = None
    else:
        base = Path(str(path_val))
        if not base.is_absolute():
            base = (data_yaml.parent / base).resolve()
        if not base.is_dir():
            fail(f"YAML path does not exist or is not a directory: {base}")
    for split in SPLITS:
        if split not in cfg:
            fail(f"YAML missing split key: {split}")
    if failures:
        print(f"\nAUDIT RESULT: FAIL ({len(failures)} failure(s))")
        return 1
    ok(f"yaml: nc=3, names={names}, path={base.as_posix()}")

    # ---- 2/3/4. Per-split pairing + label validity + counts ----
    split_info: dict[str, dict[str, Any]] = {}
    all_images: dict[str, list[Path]] = {}
    for split in SPLITS:
        img_dir = base / str(cfg[split])
        lbl_dir = base / labels_rel_for(cfg[split])
        info: dict[str, Any] = {
            "img_dir": img_dir, "lbl_dir": lbl_dir,
            "images": [], "rows_by_stem": {}, "instances": Counter(),
            "class_images": Counter(), "pairing_ok": True,
        }
        split_info[split] = info
        if not img_dir.is_dir():
            fail(f"[{split}] images dir missing: {img_dir}")
            continue
        if not lbl_dir.is_dir():
            fail(f"[{split}] labels dir missing: {lbl_dir}")
            continue
        images = sorted(p for p in img_dir.iterdir()
                        if p.is_file() and p.suffix.lower() in IMG_EXTS)
        labels = sorted(p for p in lbl_dir.glob("*.txt") if p.is_file())
        info["images"] = images
        all_images[split] = images

        img_stems = [p.stem for p in images]
        stem_counts = Counter(img_stems)
        dup_stems = {s: n for s, n in stem_counts.items() if n > 1}
        if dup_stems:
            fail(f"[{split}] duplicate image stems: {list(dup_stems)[:10]}")
        label_stems = [p.stem for p in labels]
        lbl_counts = Counter(label_stems)
        dup_lbl = {s: n for s, n in lbl_counts.items() if n > 1}
        if dup_lbl:
            fail(f"[{split}] duplicate label stems: {list(dup_lbl)[:10]}")

        img_set, lbl_set = set(img_stems), set(label_stems)
        missing_lbl = sorted(img_set - lbl_set)
        orphan_lbl = sorted(lbl_set - img_set)
        if missing_lbl:
            info["pairing_ok"] = False
            fail(f"[{split}] {len(missing_lbl)} image(s) missing label, e.g. {missing_lbl[:5]}")
        if orphan_lbl:
            info["pairing_ok"] = False
            fail(f"[{split}] {len(orphan_lbl)} orphan label(s), e.g. {orphan_lbl[:5]}")

        for lbl in labels:
            rows, err = read_label(lbl)
            if err is not None:
                info["pairing_ok"] = False
                fail(f"[{split}] label {lbl.name}: {err}")
                continue
            assert rows is not None
            info["rows_by_stem"][lbl.stem] = rows
            classes_here = {r[0] for r in rows}
            for r in rows:
                info["instances"][r[0]] += 1
            for c in classes_here:
                info["class_images"][c] += 1

        for c in (0, 1, 2):
            if info["instances"][c] <= 0:
                fail(f"[{split}] class {c} ({CLASS_NAMES[c]}) has 0 instances")
        ok(f"[{split}] images={len(images)} labels={len(labels)} "
           f"instances R/W/N={info['instances'][0]}/{info['instances'][1]}/{info['instances'][2]} "
           f"class_images R/W/N={info['class_images'][0]}/{info['class_images'][1]}/{info['class_images'][2]}")

        if split in ("val", "test") and info["class_images"][1] < 5:
            fail(f"[{split}] only {info['class_images'][1]} image(s) contain W_mask, need >= 5")

    # classes.txt must not exist anywhere under labels/.
    labels_root = base / "labels"
    classes_files = []
    if labels_root.is_dir():
        classes_files = [p for p in labels_root.rglob("classes.txt") if p.is_file()]
    else:
        fail(f"labels root missing: {labels_root}")
    if classes_files:
        fail(f"classes.txt present under labels/: {[str(p) for p in classes_files[:5]]}")
    for split, info in split_info.items():
        lbl_dir = info.get("lbl_dir")
        if isinstance(lbl_dir, Path) and lbl_dir.is_dir():
            p = lbl_dir / "classes.txt"
            if p.is_file() and p not in classes_files:
                classes_files.append(p)
    if not classes_files and labels_root.is_dir():
        ok("no classes.txt under labels/")

    # ---- 5. Cross-split exact duplicates ----
    hash_splits: dict[str, set[str]] = defaultdict(set)
    hash_files: dict[str, list[str]] = defaultdict(list)
    for split in SPLITS:
        for p in all_images.get(split, []):
            h = sha256_file(p)
            hash_splits[h].add(split)
            hash_files[h].append(f"{split}/{p.name}")
    cross = {h: sorted(hash_files[h]) for h, splits in hash_splits.items() if len(splits) > 1}
    within = {h: files for h, files in hash_files.items()
              if len(files) > 1 and len(hash_splits[h]) == 1}
    if cross:
        for h, files in list(cross.items())[:10]:
            fail(f"cross-split exact duplicate: {files}")
        fail(f"cross_split_exact_dupes={len(cross)} (expected 0)")
    else:
        ok(f"cross_split_exact_dupes=0 (unique image hashes={len(hash_splits)})")
    if within:
        print(f"[info] within-split exact duplicate groups: {len(within)}")
        for h, files in list(within.items())[:5]:
            print(f"       {files}")

    # ---- 6. All images readable (PIL verify) ----
    bad_images = []
    n_checked = 0
    for split in SPLITS:
        for p in all_images.get(split, []):
            n_checked += 1
            try:
                with Image.open(p) as im:
                    im.verify()
            except Exception as exc:
                bad_images.append((f"{split}/{p.name}", f"{type(exc).__name__}: {exc}"))
    if bad_images:
        for name, err in bad_images[:10]:
            fail(f"unreadable image {name}: {err}")
        fail(f"{len(bad_images)} image(s) failed PIL verify")
    else:
        ok(f"all {n_checked} images pass PIL.Image.open()+verify()")

    # ---- 7. Contact sheets ----
    print("\n[sheets] generating visual class-semantics sheets (seed=42)")
    print("  colors: R_mask=green, W_mask=amber, N_mask=red")
    sheet_paths: list[Path] = []
    for split in ("train", "val"):
        info = split_info.get(split)
        if not info or not info.get("images"):
            warnings.append(f"cannot build sheets for {split}: no images")
            continue
        rng = random.Random(42)
        for cls in (0, 1, 2):
            candidates = []
            for img in info["images"]:
                rows = info["rows_by_stem"].get(img.stem, [])
                if any(r[0] == cls for r in rows):
                    candidates.append((img, rows))
            if not candidates:
                warnings.append(f"no {split} images with class {cls} for class{cls}.jpg")
                continue
            k = min(SHEET_COLS * SHEET_ROWS, len(candidates))
            picked = rng.sample(candidates, k)
            out = sheets_dir / split / f"class{cls}.jpg"
            make_sheet(picked, {cls}, out,
                       f"{split} {CLASS_NAMES[cls]} ({k} images, seed=42)")
            sheet_paths.append(out)
            print(f"  {out.resolve()}")
            if k < SHEET_COLS * SHEET_ROWS:
                warnings.append(f"{split} class{cls}.jpg has only {k} images")
    # Overview (7th sheet): 12 random train images with all-class boxes.
    train_info = split_info.get("train")
    if train_info and train_info.get("images"):
        rng = random.Random(42)
        candidates = [(img, train_info["rows_by_stem"].get(img.stem, []))
                      for img in train_info["images"]]
        candidates = [c for c in candidates if c[1]]
        picked = rng.sample(candidates, min(SHEET_COLS * SHEET_ROWS, len(candidates)))
        out = sheets_dir / "overview.jpg"
        make_sheet(picked, {0, 1, 2}, out,
                   f"train overview all classes ({len(picked)} images, seed=42)")
        sheet_paths.append(out)
        print(f"  {out.resolve()}")

    for w in warnings:
        print(f"[warn] {w}")

    print("\n" + "=" * 78)
    if failures:
        print(f"AUDIT RESULT: FAIL ({len(failures)} failure(s))")
        for i, f in enumerate(failures, 1):
            print(f"  {i}. {f}")
        return 1
    print("AUDIT RESULT: PASS (all hard checks passed)")
    print(f"sheets: {len(sheet_paths)} files under {sheets_dir.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
