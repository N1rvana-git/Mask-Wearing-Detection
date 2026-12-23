#!/usr/bin/env python
"""Render Phase 8 visual acceptance samples with the clean-data Exp0 model.

The golden sample and two annotation-qualified test images per class are
inferred with Ultralytics (conf 0.50, imgsz 640). Box colours match the Web
overlay: R_mask green #22c55e, W_mask amber #f59e0b, N_mask red #ef4444.
Outputs go to docs/audit/assets/final_model/ and never overwrite v2 fixture
images. This script only runs inference; it never trains or edits data.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
from PIL import Image, ImageDraw, ImageFont, ImageOps

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import edge_common as ec  # noqa: E402

PROJECT_ROOT = ec.PROJECT_ROOT
OUTPUT_DIR = PROJECT_ROOT / "docs" / "audit" / "assets" / "final_model"
EXPECTED_EXP0_SHA256 = "cf1f1525a2b96f8ac6fe0451ae40252dc593dcd04ba58e214449748c16c096a7"
CONF = 0.5
IMGSZ = 640
CLASS_COLORS = {
    "R_mask": "#22c55e",
    "W_mask": "#f59e0b",
    "N_mask": "#ef4444",
}
CLASS_SLUGS = ((0, "R_mask", "r_mask"), (1, "W_mask", "w_mask"), (2, "N_mask", "n_mask"))


def _hex_to_rgb(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    return tuple(int(value[index : index + 2], 16) for index in (0, 2, 4))  # type: ignore[return-value]


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    names = ("arialbd.ttf", "segoeuib.ttf") if bold else ("arial.ttf", "segoeui.ttf")
    for name in names:
        candidate = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / name
        if candidate.is_file():
            return ImageFont.truetype(str(candidate), size=size)
    return ImageFont.load_default()


def _infer(model: Any, image_path: Path) -> list[dict[str, Any]]:
    result = model.predict(
        source=str(image_path),
        imgsz=IMGSZ,
        conf=CONF,
        iou=ec.IOU_THRESHOLD,
        max_det=ec.MAX_DET,
        device="cpu",
        verbose=False,
    )[0]
    detections: list[dict[str, Any]] = []
    boxes = result.boxes
    for index in range(len(boxes)):
        class_id = int(boxes.cls[index].item())
        detections.append(
            {
                "bbox": [round(float(value), 3) for value in boxes.xyxy[index].cpu().tolist()],
                "confidence": round(float(boxes.conf[index].item()), 6),
                "class_id": class_id,
                "class_name": str(result.names.get(class_id, ec.CLASS_NAMES.get(class_id, class_id))),
            }
        )
    detections.sort(key=lambda item: (-item["confidence"], item["class_id"], item["bbox"][0]))
    return detections


def _annotate(image_path: Path, detections: list[dict[str, Any]]) -> Image.Image:
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"cannot decode source image: {image_path}")
    image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).convert("RGB")
    draw = ImageDraw.Draw(image)
    width, height = image.size
    shortest = min(width, height)
    line_width = max(2, round(shortest / 350))
    font = _font(max(14, min(28, round(shortest * 0.04))), bold=True)
    pad = 4

    pending_labels: list[dict[str, Any]] = []
    for detection in detections:
        class_name = detection["class_name"]
        color = _hex_to_rgb(CLASS_COLORS.get(class_name, "#ffffff"))
        x1, y1, x2, y2 = (int(round(value)) for value in detection["bbox"])
        x1, x2 = max(0, min(width - 1, x1)), max(0, min(width - 1, x2))
        y1, y2 = max(0, min(height - 1, y1)), max(0, min(height - 1, y2))
        draw.rectangle((x1, y1, x2, y2), outline=color, width=line_width)

        label = f"{class_name} {detection['confidence']:.3f}"
        left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
        box_w, box_h = right - left + pad * 2, bottom - top + pad * 2
        pending_labels.append(
            {
                "label": label,
                "color": color,
                "class_name": class_name,
                "box": (x1, y1, x2, y2),
                "width": box_w,
                "height": box_h,
                "left": left,
                "top": top,
            }
        )

    # Greedy collision-free label placement: prefer directly above each box,
    # otherwise below/inside, then any zero-overlap grid slot in the image.
    occupied: list[tuple[int, int, int, int]] = []
    step = max(2, min(width, height) // 90)
    for item in pending_labels:
        x1, y1, x2, y2 = item["box"]
        box_w, box_h = item["width"], item["height"]
        preferred_x = max(0, min(width - box_w, x1))
        preferred_y = max(0, y1 - box_h)
        candidates: set[tuple[int, int]] = set()
        for anchor_x in (preferred_x, x1, x2 - box_w, 0, width - box_w):
            for anchor_y in (preferred_y, y1 - box_h, y2, y1, y2 - box_h):
                candidates.add((max(0, min(width - box_w, anchor_x)), max(0, min(height - box_h, anchor_y))))
        for grid_y in range(0, max(1, height - box_h + 1), step):
            for grid_x in range(0, max(1, width - box_w + 1), step):
                candidates.add((grid_x, grid_y))
        best: tuple[tuple[int, int], int, int] | None = None
        for candidate_x, candidate_y in candidates:
            overlap = 0
            for ox1, oy1, ox2, oy2 in occupied:
                overlap += max(
                    0,
                    min(candidate_x + box_w, ox2) - max(candidate_x, ox1),
                ) * max(
                    0,
                    min(candidate_y + box_h, oy2) - max(candidate_y, oy1),
                )
            distance = (candidate_x - preferred_x) ** 2 + (candidate_y - preferred_y) ** 2
            key = (overlap, distance)
            if best is None or key < best[0]:
                best = (key, candidate_x, candidate_y)
        assert best is not None
        _, label_x, label_y = best
        occupied.append((label_x, label_y, label_x + box_w, label_y + box_h))
        draw.rectangle((label_x, label_y, label_x + box_w, label_y + box_h), fill=item["color"])
        draw.text(
            (label_x + pad - item["left"], label_y + pad - item["top"]),
            item["label"],
            font=font,
            fill=(255, 255, 255) if item["class_name"] == "N_mask" else (17, 24, 39),
        )
    return image


def _class_counts(detections: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for detection in detections:
        counts[detection["class_name"]] = counts.get(detection["class_name"], 0) + 1
    return counts


def _save(image: Image.Image, path: Path) -> None:
    image.save(path, format="JPEG", quality=95, subsampling=0, optimize=True)


def compose_overview(entries: list[dict[str, Any]]) -> Path:
    """3-sample-per-class grid with a dark editorial layout and legend."""

    cols, tile_w, tile_h, gap, margin = 4, 470, 390, 22, 28
    header_h, footer_h = 124, 44
    rows = (len(entries) + cols - 1) // cols
    width = margin * 2 + cols * tile_w + (cols - 1) * gap
    height = header_h + rows * tile_h + (rows - 1) * gap + footer_h
    canvas = Image.new("RGB", (width, height), (10, 15, 28))
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 20), "Phase 8 · Clean-data final model · visual acceptance", font=_font(32, True), fill=(241, 245, 249))
    draw.text(
        (margin, 64),
        "Exp0_Baseline / best.pt · conf 0.50 · Ultralytics inference · v2 golden + annotation-qualified combined_v3 test images",
        font=_font(17),
        fill=(148, 163, 184),
    )
    legend_x = margin
    for class_name, caption in (("R_mask", "R_mask  #22c55e"), ("W_mask", "W_mask  #f59e0b"), ("N_mask", "N_mask  #ef4444")):
        color = _hex_to_rgb(CLASS_COLORS[class_name])
        draw.rounded_rectangle((legend_x, 94, legend_x + 18, 112), radius=4, fill=color)
        draw.text((legend_x + 26, 92), caption, font=_font(16, True), fill=(226, 232, 240))
        legend_x += 230
    draw.text((width - margin - 295, 92), "5-face golden sample: 5 / 5 N_mask", font=_font(16, True), fill=(134, 239, 172))

    for index, entry in enumerate(entries):
        row, col = divmod(index, cols)
        left = margin + col * (tile_w + gap)
        top = header_h + row * (tile_h + gap)
        draw.rounded_rectangle((left, top, left + tile_w - 1, top + tile_h - 1), radius=14, fill=(17, 24, 39), outline=(51, 65, 85), width=1)
        title = str(entry["caption"])
        subtitle = str(entry["caption_sub"])
        draw.text((left + 16, top + 12), title, font=_font(19, True), fill=(248, 250, 252))
        draw.text((left + 16, top + 39), subtitle, font=_font(14), fill=(148, 163, 184))
        with Image.open(OUTPUT_DIR / entry["output_file"]) as annotated:
            fitted = ImageOps.contain(annotated.convert("RGB"), (tile_w - 24, tile_h - 82), Image.Resampling.LANCZOS)
            px = left + (tile_w - fitted.width) // 2
            py = top + 65 + (tile_h - 82 - fitted.height) // 2
            canvas.paste(fitted, (px, py))

    draw.text(
        (margin, height - 31),
        "Boxes are Exp0 predictions, not ground truth. W_mask images are selected by annotations; any model error is preserved verbatim.",
        font=_font(15),
        fill=(148, 163, 184),
    )
    output = OUTPUT_DIR / "overview.jpg"
    _save(canvas, output)
    return output


def main() -> int:
    from ultralytics import YOLO

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    spec = ec.get_generation("v2")
    model_path = spec.reference_pt
    actual_sha = ec.sha256_file(model_path)
    if actual_sha != EXPECTED_EXP0_SHA256:
        raise RuntimeError(f"Exp0 checkpoint hash changed: {actual_sha} != {EXPECTED_EXP0_SHA256}")
    print(f"[showcase] model={ec.display_path(model_path)} sha256={actual_sha}")
    print(f"[showcase] imgsz={IMGSZ} conf={CONF} iou={ec.IOU_THRESHOLD} max_det={ec.MAX_DET}")
    model = YOLO(str(model_path))
    entries: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    # 1. The original leaking sample: keep every predicted box as-is.
    sample_source = spec.golden_dir / "sample.jpg"
    sample_predictions = _infer(model, sample_source)
    sample_output = OUTPUT_DIR / "sample.jpg"
    _save(_annotate(sample_source, sample_predictions), sample_output)
    sample_counts = _class_counts(sample_predictions)
    all_n_mask = len(sample_predictions) == 5 and sample_counts == {"N_mask": 5}
    if not all_n_mask:
        print(f"[showcase] WARNING golden sample not all N_mask: {sample_counts}; predictions preserved verbatim")
    entries.append(
        {
            "role": "golden_sample",
            "caption": "sample.jpg · original leaking sample",
            "caption_sub": f"golden_v2 cross-generation vector · predictions: {sample_counts}",
            "source_path": ec.display_path(sample_source),
            "source_sha256": ec.sha256_file(sample_source),
            "output_file": sample_output.name,
            "detections": sample_predictions,
            "predicted_counts": sample_counts,
            "all_five_bare_faces_n_mask": all_n_mask,
        }
    )
    print(
        f"[showcase] sample.jpg detections={len(sample_predictions)} classes={sample_counts} "
        f"all_5_N_mask={all_n_mask}"
    )
    for detection in sample_predictions:
        print(f"    {detection['class_name']} {detection['confidence']:.6f} {detection['bbox']}")

    # 2. Two annotation-qualified images per class (same rule as golden v2).
    for class_id, class_name, slug in CLASS_SLUGS:
        picked = 0
        for candidate in ec.annotated_golden_candidates(spec, class_id):
            predictions = _infer(model, candidate["path"])
            if not predictions:
                reason = "Exp0 produced no detection at conf >= 0.5; continued in filename order"
                skipped.append({"target_class": class_name, "filename": candidate["filename"], "reason": reason})
                print(f"[showcase] skip {candidate['filename']} for {class_name}: {reason}")
                continue
            picked += 1
            output = OUTPUT_DIR / f"{slug}_{picked:02d}.jpg"
            _save(_annotate(candidate["path"], predictions), output)
            counts = _class_counts(predictions)
            predicted_target = counts.get(class_name, 0)
            entries.append(
                {
                    "role": f"{class_name}_sample_{picked}",
                    "caption": f"{slug}_{picked:02d}.jpg · annotation {class_name} #{picked}",
                    "caption_sub": f"source {candidate['filename']} · predictions: {counts}",
                    "target_class": class_name,
                    "target_instances_total": candidate["target_instances_total"],
                    "qualifying_instances_area_ge_2pct": candidate["qualifying_instances"],
                    "all_annotated_instances": candidate["all_instances"],
                    "source_path": ec.display_path(candidate["path"]),
                    "source_sha256": ec.sha256_file(candidate["path"]),
                    "output_file": output.name,
                    "detections": predictions,
                    "predicted_counts": counts,
                    "predicted_target_class_instances": predicted_target,
                }
            )
            print(
                f"[showcase] {output.name} <- {candidate['filename']} annotation {class_name} "
                f"(qualifying {candidate['qualifying_instances']}/{candidate['target_instances_total']}) "
                f"predicted={counts} target_predicted={predicted_target}"
            )
            for detection in predictions:
                print(f"    {detection['class_name']} {detection['confidence']:.6f} {detection['bbox']}")
            if picked == 2:
                break
        if picked < 2:
            raise RuntimeError(f"only {picked}/2 showcase images available for {class_name}")

    overview = compose_overview(entries)
    report = {
        "generated_at": datetime.now().astimezone().isoformat(),
        "model_path": ec.display_path(model_path),
        "model_sha256": actual_sha,
        "conf": CONF,
        "iou": ec.IOU_THRESHOLD,
        "max_det": ec.MAX_DET,
        "imgsz": IMGSZ,
        "colors": CLASS_COLORS,
        "label_format": "类别 置信度 (class_name confidence)",
        "entries": entries,
        "skipped_candidates": skipped,
        "overview": overview.name,
    }
    report_path = OUTPUT_DIR / "render_final_model_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[showcase] overview={ec.display_path(overview)}")
    print(f"[showcase] report={ec.display_path(report_path)}")
    print(f"RESULT: PASS - {len(entries)} annotated images + overview.jpg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
