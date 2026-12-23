#!/usr/bin/env python
"""Track A 4-group ablation runner (plan + optional execution).

Groups (only GAM and WIoU vary; same data / seed / hyper-parameters):

    Exp0_Baseline : YOLO11n            + CIoU (Ultralytics v8DetectionLoss)
    Exp1_WIoU     : YOLO11n            + WIoU v3 (proper v8DetectionLoss subclass)
    Exp2_GAM      : YOLO11n + GAM(P5)  + CIoU
    Exp3_GAM_WIoU : YOLO11n + GAM(P5)  + WIoU v3

The script does NOT modify models/ or the shipped training scripts. The GAM
YAML is generated under runs/trackA_ablation/configs/, and the WIoU criterion
is implemented here as a subclass that keeps the native cls/DFL terms and
replaces only the box IoU term.

Default is a safe dry-run (model build + 1 forward/backward + cost report).
Long training requires --execute and a non-empty train split.

Examples:
    python scripts/run_trackA_ablations.py --exp all --dry-run
    python scripts/run_trackA_ablations.py --exp all --benchmark
    python scripts/run_trackA_ablations.py --exp 0 --execute --epochs 100
    python scripts/run_trackA_ablations.py --exp all --execute --epochs 100
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import logging
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
import traceback
import types
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Heavy imports are needed at module level: the WIoU classes below must be
# picklable (Ultralytics pickles deepcopy(ema.ema) into last.pt even when
# save=False), so they cannot be defined inside a factory function.
import torch
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import LOGGER, RANK
from ultralytics.utils.loss import BboxLoss, v8DetectionLoss, bbox2dist
from ultralytics.utils.metrics import bbox_iou

OUT_ROOT = PROJECT_ROOT / "runs" / "trackA_ablation"
EXP_NAMES = {
    0: "Exp0_Baseline",
    1: "Exp1_WIoU",
    2: "Exp2_GAM",
    3: "Exp3_GAM_WIoU",
}
DATA_YAML = PROJECT_ROOT / "data" / "mask_detection_clean.yaml"

# Historical stock run used for cost calibration:
# runs/yolov11_mask_detection/custom_v2_accum/results.csv, 200 epochs,
# final time=15506.6 s -> 77.53 s/epoch at batch=16, imgsz=640.
HIST_EPOCH_SEC_B16 = 15506.6 / 200.0


# --------------------------------------------------------------------------- #
# WIoU v3 criterion: keeps cls/DFL, replaces only the box IoU term.
#
# NOTE: these classes live at module level (not inside a factory) so the custom
# DetectionModel subclass is picklable. Ultralytics writes deepcopy(ema.ema) to
# last.pt even when save=False, and torch.save fails on function-local classes.
# --------------------------------------------------------------------------- #
class WiouStats:
    """Plain (non-nn.Module) WIoU invocation counter + per-call stats recorder."""

    __slots__ = ("calls", "records")

    def __init__(self):
        self.calls = 0
        self.records = []


class WIoUBboxLoss(BboxLoss):
    """BboxLoss with the WIoU v3 box term (paper: r * R_WIoU * (1-IoU))."""

    def __init__(self, reg_max: int = 16, alpha: float = 1.9, delta: float = 3.0,
                 momentum: float = 0.9, stats: WiouStats | None = None):
        super().__init__(reg_max)
        self.alpha = float(alpha)
        self.delta = float(delta)
        self.momentum = float(momentum)
        self.stats = stats if stats is not None else WiouStats()
        # running mean of the IoU loss (WIoU v3's iou_mean). It is a buffer
        # so it moves with .to(device); it is NOT a parameter.
        self.register_buffer("iou_mean", torch.tensor(1.0))

    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes,
                target_scores, target_scores_sum, fg_mask, imgsz, stride):
        # Real invocation counter: the trainer asserts on this at epoch end.
        self.stats.calls += 1

        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
        pb = pred_bboxes[fg_mask]
        tb = target_bboxes[fg_mask]

        if fg_mask.any():
            iou = bbox_iou(pb, tb, xywh=False, CIoU=False).squeeze(-1)  # [M]
            cx_p = (pb[:, 0] + pb[:, 2]) * 0.5
            cy_p = (pb[:, 1] + pb[:, 3]) * 0.5
            cx_t = (tb[:, 0] + tb[:, 2]) * 0.5
            cy_t = (tb[:, 1] + tb[:, 3]) * 0.5
            cw = torch.max(pb[:, 2], tb[:, 2]) - torch.min(pb[:, 0], tb[:, 0])
            ch = torch.max(pb[:, 3], tb[:, 3]) - torch.min(pb[:, 1], tb[:, 1])
            rho2 = (cx_p - cx_t) ** 2 + (cy_p - cy_t) ** 2
            r_wiou = torch.exp(rho2 / (cw ** 2 + ch ** 2 + 1e-7))

            loss_iou_vec = (1.0 - iou)  # [M]
            weight_1d = weight.squeeze(-1)  # [M]

            # WIoU v3: beta = L_IoU* / mean(L_IoU*); r = beta/(delta*alpha^(beta-delta))
            # The focusing coefficient r is built from detached values only,
            # so no gradient leaks into the dynamic coefficient.
            with torch.no_grad():
                # Bug fix: strictly weighted mean = sum(L*w) / sum(w). The old
                # (L*w).mean() divided the weighted sum by M instead of sum(w),
                # which under-estimated iou_mean (sum(w) == target_scores_sum is
                # much larger than M), biasing beta/r and collapsing the WIoU scale.
                batch_mean = (loss_iou_vec * weight_1d).sum() / (weight_1d.sum() + 1e-7)
                self.iou_mean.mul_(self.momentum).add_(
                    batch_mean * (1.0 - self.momentum))
            beta = (loss_iou_vec / (self.iou_mean.detach() + 1e-16)).detach()
            r = beta / (self.delta * torch.pow(self.alpha, beta - self.delta))
            loss_iou = (r * r_wiou * loss_iou_vec * weight_1d).sum() / target_scores_sum
            if os.environ.get("TRACKA_DEBUG_WIOU") == "1":
                print(f"[wiou-debug] M={iou.numel()} shapes iou={tuple(iou.shape)} R={tuple(r_wiou.shape)} "
                      f"beta={tuple(beta.shape)} r={tuple(r.shape)} li={tuple(loss_iou_vec.shape)} "
                      f"w={tuple(weight_1d.shape)} iou_mean={self.iou_mean.item():.6f} "
                      f"iou(min/mean/max)={iou.min().item():.3f}/{iou.mean().item():.3f}/{iou.max().item():.3f} "
                      f"R(max)={r_wiou.max().item():.3f} beta(max)={beta.max().item():.3f} "
                      f"r(min/mean/max)={r.min().item():.3f}/{r.mean().item():.3f}/{r.max().item():.3f} "
                      f"weight(mean/max)={weight_1d.mean().item():.3f}/{weight_1d.max().item():.3f} "
                      f"tss={float(target_scores_sum):.3f} loss_iou={float(loss_iou):.3f}")
            with torch.no_grad():
                self.stats.records.append({
                    "m": int(iou.numel()),
                    "iou_min": float(iou.min()),
                    "iou_mean": float(iou.mean()),
                    "iou_max": float(iou.max()),
                    "r_min": float(r.min()),
                    "r_mean": float(r.mean()),
                    "r_max": float(r.max()),
                    "rw_mean": float(r_wiou.mean()),
                    "rw_max": float(r_wiou.max()),
                    "loss_iou": float(loss_iou),
                    "iou_mean_running": float(self.iou_mean),
                    "target_scores_sum": float(target_scores_sum),
                    "weight_mean": float(weight_1d.mean()),
                })
        else:
            loss_iou = pred_bboxes.sum() * 0.0

        # DFL term: identical to ultralytics BboxLoss.forward
        if self.dfl_loss:
            target_ltrb = bbox2dist(anchor_points, target_bboxes,
                                    self.dfl_loss.reg_max - 1)
            loss_dfl = self.dfl_loss(
                pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max),
                target_ltrb[fg_mask],
            ) * weight
            loss_dfl = loss_dfl.sum() / target_scores_sum
        else:
            # reg_max <= 1: DFL is disabled, there is no distribution to learn.
            # Bug fix: the old code called self.dfl_loss (None) here and raised
            # AttributeError. Return a zero term that keeps the autograd graph.
            loss_dfl = pred_bboxes.sum() * 0.0

        return loss_iou, loss_dfl


class WIoUDetectionLoss(v8DetectionLoss):
    """v8DetectionLoss with only the box term replaced by WIoU v3."""

    def __init__(self, model, **kwargs):
        super().__init__(model, **kwargs)
        stats = getattr(model, "wiou_stats", None)
        if stats is None:  # stock DetectionModel (dry-run/benchmark patch path)
            stats = WiouStats()
            model.wiou_stats = stats
        self.wiou_stats = stats
        self.bbox_loss = WIoUBboxLoss(self.reg_max, stats=stats).to(self.device)


class WIoUDetectionModel(DetectionModel):
    """DetectionModel whose criterion is WIoUDetectionLoss and that counts calls."""

    def __init__(self, cfg="yolo11n.yaml", ch=3, nc=None, verbose=True):
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)
        self.wiou_stats = WiouStats()

    @property
    def wiou_calls(self) -> int:
        """Number of real WIoUBboxLoss.forward invocations during training."""
        return int(self.wiou_stats.calls)

    def init_criterion(self):
        return WIoUDetectionLoss(self)


class WIoUDetectionTrainer(DetectionTrainer):
    """DetectionTrainer that builds WIoUDetectionModel (real model.train path)."""

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = WIoUDetectionModel(cfg, ch=self.data["channels"], nc=self.data["nc"],
                                   verbose=verbose and RANK == -1)
        if weights:
            model.load(weights)
        return model


def _build_wiou_classes():
    """Backwards-compatible accessor for the dry-run/benchmark code paths."""
    return WIoUBboxLoss, WIoUDetectionLoss


# --------------------------------------------------------------------------- #
# Model construction
# --------------------------------------------------------------------------- #
def register_gam():
    import ultralytics.nn.tasks as tasks
    import ultralytics.nn.modules.block as block
    from models.modules.attention import GAMAttention

    setattr(tasks, "GAMAttention", GAMAttention)
    setattr(block, "GAMAttention", GAMAttention)
    return GAMAttention


def make_gam_yaml(at: str = "p5") -> Path:
    """Insert one GAM after the P3/P4/P5 neck output of stock YOLO11n."""
    import yaml
    import ultralytics

    base = Path(ultralytics.__file__).parent / "cfg" / "models" / "11" / "yolo11.yaml"
    d = yaml.safe_load(base.read_text(encoding="utf-8"))
    d["nc"] = 3
    d["names"] = ["R_mask", "W_mask", "N_mask"]

    nb = len(d["backbone"])
    k = {"p3": 16, "p4": 19, "p5": 22}[at]       # absolute layer index to tap
    hi = k - nb                                  # its index inside head
    channels = {"p3": 64, "p4": 128, "p5": 256}[at]  # YOLO11n width=0.25

    def shift(ref):
        if isinstance(ref, int):
            return ref + 1 if ref >= k + 1 else ref
        return [x + 1 if x >= k + 1 else x for x in ref]

    for row in d["backbone"] + d["head"]:
        row[0] = shift(row[0])

    d["head"].insert(hi + 1, [-1, 1, "GAMAttention", [channels, channels]])

    # The Detect branch that used layer k must now use the GAM output k+1.
    detect_from = d["head"][-1][0]
    d["head"][-1][0] = [(k + 1 if x == k else x) for x in detect_from]

    out = OUT_ROOT / "configs" / f"yolo11n_gam_{at}.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(d, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return out


def make_stock_yaml() -> Path:
    """Stock YOLO11n topology with the project's nc=3 head (no architecture change)."""
    import yaml
    import ultralytics

    base = Path(ultralytics.__file__).parent / "cfg" / "models" / "11" / "yolo11.yaml"
    d = yaml.safe_load(base.read_text(encoding="utf-8"))
    d["nc"] = 3
    d["names"] = ["R_mask", "W_mask", "N_mask"]
    out = OUT_ROOT / "configs" / "yolo11n_3class.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(d, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return out


def build_model(exp: int, gam_at: str = "p5", pretrained: bool = True):
    from ultralytics import YOLO

    if exp in (2, 3):
        register_gam()
        model = YOLO(str(make_gam_yaml(gam_at)))
        # Same starting point for every group when pretrained=True. GAM and the
        # shifted Detect keys are new; name-based transfer is partial (see the
        # report). --scratch removes this confound entirely.
        if pretrained:
            model.load("yolo11n.pt")
        return model
    model = YOLO(str(make_stock_yaml()))
    if pretrained:
        model.load("yolo11n.pt")
    return model


def patch_wiou_criterion(model, wiou_cls):
    """Make DetectionModel.loss lazily create WIoU after the model is on device."""
    def _init_criterion(self, *a, **k):
        return wiou_cls(self)

    model.model.init_criterion = types.MethodType(_init_criterion, model.model)


# --------------------------------------------------------------------------- #
# WIoU call assertion (on_train_epoch_end) + stats helpers
# --------------------------------------------------------------------------- #
def _dist(records, stem: str):
    """Aggregate per-call <stem>_{min,mean,max} stats (exact for a single call)."""
    lo = [float(r[f"{stem}_min"]) for r in records if f"{stem}_min" in r]
    mid = [float(r[f"{stem}_mean"]) for r in records if f"{stem}_mean" in r]
    hi = [float(r[f"{stem}_max"]) for r in records if f"{stem}_max" in r]
    if not mid:
        return None
    return {"n_calls": len(mid), "min": min(lo), "mean": sum(mid) / len(mid), "max": max(hi)}


def _scalar_stats(records, key: str):
    """min/mean/max over a per-call scalar stat."""
    vals = [float(r[key]) for r in records if key in r]
    if not vals:
        return None
    return {"min": min(vals), "mean": sum(vals) / len(vals), "max": max(vals)}


def _summarize_stats(stats) -> dict:
    """Turn a WiouStats recorder into a JSON-friendly summary."""
    if stats is None:
        return {}
    recs = list(stats.records)
    out = {
        "calls": int(stats.calls),
        "records": len(recs),
        "anchors_total": int(sum(int(r.get("m", 0)) for r in recs)),
        "iou": _dist(recs, "iou"),
        "r": _dist(recs, "r"),
    }
    rw = [float(r["rw_max"]) for r in recs if "rw_max" in r]
    out["r_wiou_max"] = max(rw) if rw else None
    for key in ("loss_iou", "target_scores_sum"):
        out[key] = _scalar_stats(recs, key)
    running = [float(r["iou_mean_running"]) for r in recs if "iou_mean_running" in r]
    out["iou_mean_running_last"] = running[-1] if running else None
    return out


def _fmt_dist(d, digits: int = 4) -> str:
    if not d:
        return "n/a"
    return f"{d['min']:.{digits}f}/{d['mean']:.{digits}f}/{d['max']:.{digits}f}"


def make_wiou_epoch_end_callback(state: dict):
    """on_train_epoch_end callback: raise if the real trainer never ran WIoU.

    `state` is an output dict the caller can read after training (it survives
    even when this callback raises).
    """

    def _on_train_epoch_end(trainer):
        model = trainer.model
        stats = getattr(model, "wiou_stats", None)
        calls = int(getattr(model, "wiou_calls", 0))
        criterion = getattr(model, "criterion", None)
        crit_name = type(criterion).__name__ if criterion is not None else "None"
        epoch = int(getattr(trainer, "epoch", -1)) + 1
        state["model_class"] = type(model).__name__
        state["trainer_class"] = type(trainer).__name__
        state["criterion_class"] = None if criterion is None else crit_name
        state["calls"] = calls
        state["epoch"] = epoch

        if not isinstance(criterion, WIoUDetectionLoss):
            raise RuntimeError(
                f"[WIoU-ASSERT] epoch {epoch}: model criterion is {crit_name}, not "
                f"WIoUDetectionLoss - WIoU was never wired into the trainer")

        if stats is None or calls <= 0:
            raise RuntimeError(
                f"[WIoU-ASSERT] epoch {epoch}: WIoUBboxLoss.forward was never called "
                f"(wiou_calls={calls}, model={type(model).__name__}). "
                f"Training is NOT using the WIoU box loss.")

        records = stats.records[state.get("record_offset", 0):]
        state["record_offset"] = len(stats.records)
        summary = {
            "epoch": epoch,
            "wiou_calls": calls,
            "calls_this_epoch": len(records),
            "iou": _dist(records, "iou"),
            "r": _dist(records, "r"),
            "loss_iou": _scalar_stats(records, "loss_iou"),
        }
        state.setdefault("epoch_summaries", []).append(summary)
        if not records:
            print(f"[wiou-epoch] WARNING epoch {epoch}: forward ran {len(records)} time(s) with "
                  f"zero foreground anchors; no r/IoU distribution to report")
        print(f"[wiou-epoch] epoch={epoch} wiou_calls={calls} "
              f"calls_this_epoch={len(records)} criterion={state['criterion_class']} "
              f"model={state['model_class']} trainer={state['trainer_class']}")
        print(f"[wiou-epoch] iou(min/mean/max)={_fmt_dist(summary['iou'])} "
              f"r(min/mean/max)={_fmt_dist(summary['r'])} "
              f"loss_iou(min/mean/max)={_fmt_dist(summary['loss_iou'])}")

    return _on_train_epoch_end


# --------------------------------------------------------------------------- #
# Dry-run / benchmark
# --------------------------------------------------------------------------- #
def synthetic_batch(imgsz: int, batch: int, device: str):
    import torch

    return {
        "img": torch.rand(batch, 3, imgsz, imgsz, device=device),
        "cls": torch.zeros(batch, 1, device=device),
        "bboxes": torch.tensor([[0.5, 0.5, 0.1, 0.1]] * batch, device=device),
        "batch_idx": torch.arange(batch, dtype=torch.float32, device=device),
    }


def move_model(model, device: str):
    import torch

    model.model.to(device)
    model.model.train()
    model.model.requires_grad_(True)
    from ultralytics.cfg import get_cfg
    model.model.args = get_cfg()


def dry_run(exp: int, args) -> dict:
    import torch
    from ultralytics.utils.torch_utils import get_flops

    device = "cpu" if args.device == "cpu" else f"cuda:{args.device}"
    model = build_model(exp, args.gam_at, pretrained=not args.scratch)
    n_params = sum(p.numel() for p in model.model.parameters())
    head = model.model.model[-1]
    flops = get_flops(model.model, imgsz=args.imgsz)

    wiou_bbox_cls = None
    if exp in (1, 3):
        wiou_bbox_cls, wiou_cls = _build_wiou_classes()
        patch_wiou_criterion(model, wiou_cls)

    move_model(model, device)

    counters = {"gam": 0, "wiou_bbox": 0, "bbox": 0}
    handles = []
    if exp in (2, 3):
        from models.modules.attention import GAMAttention
        orig = GAMAttention.forward

        def gam_fwd(self, x):
            counters["gam"] += 1
            return orig(self, x)
        GAMAttention.forward = gam_fwd
        handles.append((GAMAttention, "forward", orig))

    from ultralytics.utils.loss import BboxLoss
    orig_bbox = BboxLoss.forward

    def bbox_fwd(self, *a, **k):
        counters["bbox"] += 1
        return orig_bbox(self, *a, **k)
    BboxLoss.forward = bbox_fwd
    handles.append((BboxLoss, "forward", orig_bbox))

    if exp in (1, 3):
        orig_wb = wiou_bbox_cls.forward

        def wb_fwd(self, *a, **k):
            counters["wiou_bbox"] += 1
            return orig_wb(self, *a, **k)
        wiou_bbox_cls.forward = wb_fwd
        handles.append((wiou_bbox_cls, "forward", orig_wb))

    batch = synthetic_batch(args.imgsz, args.dry_batch, device)
    t0 = time.time()
    loss, items = model.model.loss(batch)
    loss.sum().backward()
    if device != "cpu":
        torch.cuda.synchronize()
    dt = time.time() - t0

    grads = [p.grad for p in model.model.parameters() if p.grad is not None]
    grad_norm = float(sum(float(g.detach().pow(2).sum()) for g in grads) ** 0.5)
    nan = any(bool(torch.isnan(g).any()) for g in grads)

    for obj, attr, orig in handles:
        setattr(obj, attr, orig)

    row = {
        "exp": exp,
        "name": EXP_NAMES[exp],
        "params": int(n_params),
        "gflops": float(flops),
        "levels": int(getattr(head, "nl", -1)),
        "strides": [float(s) for s in head.stride] if hasattr(head, "stride") else None,
        "criterion": type(model.model.criterion).__name__,
        "loss": [float(v) for v in loss.detach().cpu()],
        "step_sec": float(dt),
        "grad_norm": grad_norm,
        "grad_nan": bool(nan),
        "gam_forward": int(counters["gam"]),
        "wiou_bbox_forward": int(counters["wiou_bbox"]),
        "bbox_forward": int(counters["bbox"]),
    }
    return row


def benchmark(exp: int, args) -> dict:
    import torch
    from ultralytics.utils.torch_utils import get_flops

    device = "cpu" if args.device == "cpu" else f"cuda:{args.device}"
    model = build_model(exp, args.gam_at, pretrained=not args.scratch)
    n_params = sum(p.numel() for p in model.model.parameters())
    flops = get_flops(model.model, imgsz=args.imgsz)
    if exp in (1, 3):
        _, wiou_cls = _build_wiou_classes()
        patch_wiou_criterion(model, wiou_cls)
    move_model(model, device)

    batch = synthetic_batch(args.imgsz, args.bench_batch, device)
    optimizer = torch.optim.SGD(model.model.parameters(), lr=0.01, momentum=0.937)
    scaler = torch.cuda.amp.GradScaler(enabled=(device != "cpu" and args.amp))
    times = []
    for i in range(args.warmup + args.bench_steps):
        optimizer.zero_grad(set_to_none=True)
        if device != "cpu":
            torch.cuda.synchronize()
        t0 = time.time()
        with torch.cuda.amp.autocast(enabled=(device != "cpu" and args.amp)):
            loss, _ = model.model.loss(batch)
            loss = loss.sum()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if device != "cpu":
            torch.cuda.synchronize()
        dt = time.time() - t0
        if i >= args.warmup:
            times.append(dt)

    med = statistics.median(times)
    row = {
        "exp": exp,
        "name": EXP_NAMES[exp],
        "params": int(n_params),
        "gflops": float(flops),
        "bench_batch": args.bench_batch,
        "median_step_ms": med * 1000.0,
        "img_per_sec": args.bench_batch / med,
        "steps": times,
    }
    del model
    if device != "cpu":
        torch.cuda.empty_cache()
    return row


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train_one(exp: int, args) -> int:
    import yaml

    data_yaml = Path(args.data)
    if not data_yaml.is_absolute():
        data_yaml = (PROJECT_ROOT / data_yaml).resolve()
    try:
        data_cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    except Exception as exc:
        print(f"\n[BLOCKED] cannot read dataset yaml {data_yaml}: {exc}")
        return 2
    if not isinstance(data_cfg, dict):
        print(f"\n[BLOCKED] dataset yaml is not a mapping: {data_yaml}")
        return 2
    missing = [k for k in ("path", "train", "val") if not data_cfg.get(k)]
    if missing:
        print(f"\n[BLOCKED] dataset yaml {data_yaml} is missing keys: {missing}")
        return 2
    data_root = Path(str(data_cfg["path"]))
    if not data_root.is_absolute():
        data_root = (data_yaml.parent / data_root).resolve()
    train_rel = str(data_cfg["train"])
    val_rel = str(data_cfg["val"])
    train_img = data_root / train_rel
    train_lbl = data_root / train_rel.replace("images", "labels")
    n_train = len([p for p in train_img.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")]) if train_img.is_dir() else 0
    n_lbl = len(list(train_lbl.glob("*.txt"))) if train_lbl.is_dir() else 0
    if n_train == 0 or n_lbl == 0:
        print(f"\n[BLOCKED] {data_yaml} train split is empty or has no labels.")
        print(f"  data={data_yaml} path={data_root} train={train_rel} val={val_rel}")
        print(f"  images={n_train}, labels={n_lbl}")
        print("  Run: python scripts/build_clean_dataset.py --root E:/graduation_project/all-maskdataset --out E:/graduation_project/all-maskdataset/combined_v3")
        return 2

    model = build_model(exp, args.gam_at, pretrained=not args.scratch)
    trainer_cls = None
    wiou_state = {}
    if exp in (1, 3):
        # Real path: the trainer's get_model() returns WIoUDetectionModel, whose
        # init_criterion() returns WIoUDetectionLoss. The epoch-end callback
        # fails loudly if the trainer never actually invoked WIoUBboxLoss.
        model.add_callback("on_train_epoch_end", make_wiou_epoch_end_callback(wiou_state))
        trainer_cls = WIoUDetectionTrainer

    print(f"\n[run] {EXP_NAMES[exp]}  params={sum(p.numel() for p in model.model.parameters()):,}  "
          f"trainer={trainer_cls.__name__ if trainer_cls else 'DetectionTrainer'}")
    t0 = time.time()
    model.train(
        trainer=trainer_cls,
        data=str(args.data),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        workers=args.workers,
        seed=42,
        deterministic=True,
        optimizer="SGD",
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        cos_lr=True,
        close_mosaic=15,
        patience=100,
        nbs=64,
        box=7.5,
        cls=0.5,
        dfl=1.5,
        amp=args.amp,
        val=True,
        plots=True,
        save=True,
        project=str(OUT_ROOT),
        name=EXP_NAMES[exp],
        exist_ok=True,
    )
    if exp in (1, 3):
        print(f"[done] {EXP_NAMES[exp]} in {(time.time() - t0) / 3600:.2f} h  "
              f"wiou_calls_at_end={wiou_state.get('calls')} "
              f"criterion={wiou_state.get('criterion_class')}")
    else:
        print(f"[done] {EXP_NAMES[exp]} in {(time.time() - t0) / 3600:.2f} h")
    return 0


# --------------------------------------------------------------------------- #
# Probe: genuine 1-epoch model.train() run proving WIoU is wired into the trainer
# --------------------------------------------------------------------------- #
PROBE_ROOT = OUT_ROOT / "probe_dataset"
PROBE_RUN_DIR = OUT_ROOT / "probe_run"
PROBE_LOG = OUT_ROOT / "probe_run.log"
PROBE_JSON = OUT_ROOT / "probe_result.json"


class _TeeStream:
    """Write to the real console stream and to the probe log file."""

    def __init__(self, path: Path, stream):
        self._file = open(path, "w", encoding="utf-8", buffering=1)
        self._stream = stream

    @property
    def encoding(self):
        return "utf-8"

    def write(self, s):
        try:
            self._stream.write(s)
        except Exception:
            pass
        self._file.write(s)
        return len(s)

    def flush(self):
        try:
            self._stream.flush()
        except Exception:
            pass
        self._file.flush()

    def isatty(self):
        return False

    def close(self):
        self.flush()
        self._file.close()


def _tee_logger_handlers(tee: _TeeStream, streams) -> list:
    """Point already-configured logging handlers at the tee stream."""
    patched, seen = [], set()
    for logger in (logging.getLogger(), LOGGER):
        for handler in list(logger.handlers):
            if id(handler) in seen:
                continue
            seen.add(id(handler))
            if isinstance(handler, logging.StreamHandler) and getattr(handler, "stream", None) in streams:
                patched.append((handler, handler.stream))
                handler.stream = tee
    return patched


def prepare_probe_dataset(data_yaml=None):
    """Copy a deterministic <=16-image val subset into runs/.../probe_dataset.

    The source comes from the dataset yaml's `path` + `val` keys. Selection is
    deterministic: sorted by filename, take the first 8 images whose labels
    contain W_mask (class 1), then the earliest remaining images until 16.
    No original config is touched: probe.yaml is written inside the probe dir
    with an absolute `path`, nc=3 and the project class names.
    """
    import yaml

    data_yaml = Path(data_yaml) if data_yaml else DATA_YAML
    if not data_yaml.is_absolute():
        data_yaml = (PROJECT_ROOT / data_yaml).resolve()
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    if not isinstance(cfg, dict) or not cfg.get("path") or not cfg.get("val"):
        raise RuntimeError(f"dataset yaml missing 'path' or 'val': {data_yaml}")
    base = Path(str(cfg["path"]))
    if not base.is_absolute():
        base = (data_yaml.parent / base).resolve()
    val_rel = str(cfg["val"])
    src_img = base / val_rel
    src_lbl = base / val_rel.replace("images", "labels")
    exts = (".jpg", ".jpeg", ".png", ".bmp")
    images = sorted(p for p in src_img.iterdir()
                    if p.is_file() and p.suffix.lower() in exts) if src_img.is_dir() else []
    if not images:
        raise RuntimeError(f"no val images found in {src_img}; cannot build the probe dataset")

    labels_for = {}
    for img in images:
        lbl = src_lbl / f"{img.stem}.txt"
        if not lbl.is_file():
            raise RuntimeError(f"missing label for {img.name}: {lbl}")
        labels_for[img] = lbl

    def has_w_mask(img) -> bool:
        for raw in labels_for[img].read_text(encoding="utf-8").splitlines():
            parts = raw.split()
            if len(parts) == 5 and parts[0] == "1":
                return True
        return False

    selected = [img for img in images if has_w_mask(img)][:8]
    selected_set = set(selected)
    for img in images:
        if len(selected) >= 16:
            break
        if img not in selected_set:
            selected.append(img)
            selected_set.add(img)

    for split in ("train", "val"):
        img_out = PROBE_ROOT / "images" / split
        lbl_out = PROBE_ROOT / "labels" / split
        if img_out.exists():
            shutil.rmtree(img_out)
        if lbl_out.exists():
            shutil.rmtree(lbl_out)
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
    for cache in PROBE_ROOT.rglob("*.cache"):
        cache.unlink()

    for img in selected:
        lbl = labels_for[img]
        for split in ("train", "val"):
            shutil.copy2(img, PROBE_ROOT / "images" / split / img.name)
            shutil.copy2(lbl, PROBE_ROOT / "labels" / split / lbl.name)

    probe_yaml = PROBE_ROOT / "probe.yaml"
    probe_yaml.write_text(yaml.safe_dump({
        "path": str(PROBE_ROOT.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": 3,
        "names": ["R_mask", "W_mask", "N_mask"],
    }, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return probe_yaml, [p.name for p in selected]


def _read_results_csv(path: Path) -> list:
    if not Path(path).is_file():
        return []
    try:
        with Path(path).open("r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    except Exception:
        return []


def _last_loss(result: dict) -> str:
    row = result.get("last_row") or {}
    parts = []
    for key, label in (("train/box_loss", "box"), ("train/cls_loss", "cls"),
                       ("train/dfl_loss", "dfl")):
        if key in row:
            try:
                parts.append(f"{label}={float(row[key]):.4f}")
            except (TypeError, ValueError):
                parts.append(f"{label}={row[key]}")
    return " ".join(parts) if parts else "n/a"


def _probe_train(args, result: dict) -> None:
    """Run one real model.train() epoch and record everything in `result`."""
    exp = int(args.exp_int)
    model = build_model(exp, args.gam_at, pretrained=not args.scratch)
    result["initial_model_class"] = type(model.model).__name__

    cb_state: dict = {}
    trainer_cls = None
    if exp in (1, 3):
        trainer_cls = WIoUDetectionTrainer
        model.add_callback("on_train_epoch_end", make_wiou_epoch_end_callback(cb_state))
        print(f"[probe] wiring: trainer={WIoUDetectionTrainer.__name__} "
              f"model={WIoUDetectionModel.__name__} criterion={WIoUDetectionLoss.__name__} "
              f"bbox_loss={WIoUBboxLoss.__name__}")
    else:
        print(f"[probe] exp {exp} does not use WIoU; stock DetectionTrainer, no WIoU assertion")

    train_kwargs = dict(
        data=str(result["dataset"]),
        epochs=1,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        workers=args.workers,
        seed=42,
        deterministic=True,
        optimizer="SGD",
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        # one iteration per epoch: warmup would set lr=0 for the only step
        warmup_epochs=0.0,
        cos_lr=False,
        close_mosaic=0,
        patience=10,
        # nbs == batch -> accumulate == 1 -> a real optimizer step happens
        nbs=args.batch,
        box=7.5,
        cls=0.5,
        dfl=1.5,
        amp=False,
        val=True,
        plots=False,
        save=False,
        cache=False,
        project=str(OUT_ROOT),
        name="probe_run",
        exist_ok=True,
        verbose=True,
    )
    tname = trainer_cls.__name__ if trainer_cls else "DetectionTrainer"
    print(f"[probe] model.train(trainer={tname}, epochs=1, imgsz={args.imgsz}, "
          f"batch={args.batch}, device={args.device}, workers={args.workers}, "
          f"amp=False, val=True, plots=False, save=False)")
    t0 = time.time()
    try:
        model.train(trainer=trainer_cls, **train_kwargs)
    finally:
        result["train_elapsed_sec"] = round(time.time() - t0, 2)
        if cb_state:
            result["callback_state"] = {k: cb_state.get(k) for k in
                                        ("epoch", "calls", "criterion_class",
                                         "model_class", "trainer_class")}
            result["epoch_summaries"] = cb_state.get("epoch_summaries", [])
        trainer = getattr(model, "trainer", None)
        result["trainer_class"] = type(trainer).__name__ if trainer is not None else None
        tmodel = getattr(trainer, "model", None) if trainer is not None else None
        if tmodel is not None:
            result["trained_model_class"] = type(tmodel).__name__
            criterion = getattr(tmodel, "criterion", None)
            result["criterion_class"] = type(criterion).__name__ if criterion is not None else None
            result["bbox_loss_class"] = (type(getattr(criterion, "bbox_loss", None)).__name__
                                         if criterion is not None else None)
            result["wiou_calls"] = int(getattr(tmodel, "wiou_calls", 0))
            result["stats"] = _summarize_stats(getattr(tmodel, "wiou_stats", None))
            result["epochs_ran"] = int(getattr(trainer, "epoch", -1)) + 1
        csv_path = PROBE_RUN_DIR / "results.csv"
        rows = _read_results_csv(csv_path)
        result["results_csv"] = str(csv_path)
        result["results_csv_rows"] = len(rows)
        result["epochs_completed"] = len(rows) if rows else int(result.get("epochs_ran", 0) or 0)
        if rows:
            last = rows[-1]
            result["last_row"] = {k: last[k] for k in last
                                  if k.startswith(("train/", "metrics/")) or k in ("epoch", "time")}
        print(f"[probe] model.train() returned; results.csv rows={len(rows)} "
              f"epochs_ran={result.get('epochs_ran')} wiou_calls={result.get('wiou_calls')}")


def run_probe(args) -> int:
    """Execute the probe with full stdout/stderr tee'd to probe_run.log."""
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    exp = int(args.exp_int)
    result = {
        "probe": True,
        "ok": False,
        "exp": exp,
        "name": EXP_NAMES.get(exp, str(exp)),
        "device": args.device,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "workers": args.workers,
        "epochs_requested": 1,
        "amp": False,
        "pretrained": not args.scratch,
        "log": str(PROBE_LOG),
        "dataset": str(PROBE_ROOT / "probe.yaml"),
        "run_dir": str(PROBE_RUN_DIR),
        "wiou_calls": 0,
        "epochs_completed": 0,
        "stats": {},
    }

    old_out, old_err = sys.stdout, sys.stderr
    tee = _TeeStream(PROBE_LOG, old_out)
    patched_handlers = _tee_logger_handlers(tee, {old_out, old_err})
    sys.stdout = tee
    sys.stderr = tee
    error = None
    try:
        import ultralytics

        print("=" * 78)
        print("TRACK A WIoU PROBE - genuine 1-epoch model.train() smoke test")
        print("=" * 78)
        print(f"exp        : {exp} ({EXP_NAMES.get(exp, '?')})  pretrained={not args.scratch}")
        print(f"device     : {args.device}  imgsz={args.imgsz}  batch={args.batch}  workers={args.workers}")
        print(f"versions   : python={sys.version.split()[0]} torch={torch.__version__} "
              f"cuda_available={torch.cuda.is_available()} ultralytics={ultralytics.__version__}")
        result["torch"] = torch.__version__
        result["ultralytics"] = ultralytics.__version__
        result["cuda_available"] = bool(torch.cuda.is_available())

        probe_yaml, copied = prepare_probe_dataset(args.data)
        result["dataset"] = str(probe_yaml)
        result["train_images"] = len(copied)
        result["val_images"] = len(copied)
        print(f"dataset    : {probe_yaml} (train={len(copied)} images, val={len(copied)} images)")
        print(f"images     : {', '.join(copied)}")
        print(f"log        : {PROBE_LOG}")

        _probe_train(args, result)
    except BaseException as exc:
        error = exc
        result["error"] = f"{type(exc).__name__}: {exc}"
        print("\n[probe] TRAINING FAILED - traceback follows")
        traceback.print_exc()
    finally:
        calls = int(result.get("wiou_calls", 0) or 0)
        epochs_done = int(result.get("epochs_completed", 0) or 0)
        assertion = None
        if exp in (1, 3):
            assertion = bool(error is None
                             and result.get("criterion_class") == "WIoUDetectionLoss"
                             and calls > 0)
        result["callback_assertion_passed"] = assertion
        ok = bool(error is None and epochs_done >= 1 and (exp not in (1, 3) or assertion))
        result["ok"] = ok
        stats = result.get("stats") or {}
        assertion_txt = "n/a" if assertion is None else ("passed" if assertion else "FAILED")
        status = "PASS" if ok else "FAIL"
        print(
            f"[PROBE-RESULT] {status} exp={exp}({EXP_NAMES.get(exp)}) "
            f"model={result.get('trained_model_class')} trainer={result.get('trainer_class')} "
            f"criterion={result.get('criterion_class')} bbox_loss={result.get('bbox_loss_class')} "
            f"wiou_calls={calls} epochs_completed={epochs_done}/{result['epochs_requested']} "
            f"callback_assertion={assertion_txt} "
            f"r(min/mean/max)={_fmt_dist(stats.get('r'))} "
            f"iou(min/mean/max)={_fmt_dist(stats.get('iou'))} "
            f"r_wiou_max={stats.get('r_wiou_max')} losses({_last_loss(result)}) "
            f"elapsed={result.get('train_elapsed_sec')}s error={result.get('error')!r}"
        )
        sys.stdout, sys.stderr = old_out, old_err
        for handler, stream in patched_handlers:
            handler.stream = stream
        tee.flush()
        tee.close()

    try:
        PROBE_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[probe] result json -> {PROBE_JSON}")
    except Exception as exc:  # pragma: no cover - disk failure only
        print(f"[probe] could not write {PROBE_JSON}: {exc}")
    return 0 if result.get("ok") else 1


# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exp", default="0", help="0/1/2/3 or 'all'")
    ap.add_argument("--gam-at", choices=["p3", "p4", "p5"], default="p5")
    ap.add_argument("--data", default=str(DATA_YAML))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--device", default=None,
                    help="device, e.g. 0 / cpu (default: 0; --probe defaults to cpu)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--scratch", action="store_true",
                    help="do not load yolo11n.pt (strict from-scratch comparison)")
    ap.add_argument("--execute", action="store_true", help="actually run long training")
    ap.add_argument("--dry-run", action="store_true", help="model build + 1 step (default)")
    ap.add_argument("--probe", action="store_true",
                    help="genuine 1-epoch model.train() run that asserts WIoUBboxLoss.forward "
                         "was invoked (default exp=1, imgsz=320, batch=4, workers=0, device=cpu)")
    ap.add_argument("--benchmark", action="store_true", help="timing benchmark only")
    ap.add_argument("--bench-batch", type=int, default=8)
    ap.add_argument("--bench-steps", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--dry-batch", type=int, default=2)
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = ap.parse_args(raw_argv)

    if args.device is None:
        args.device = "cpu" if args.probe else "0"

    if args.probe:
        # Probe defaults: small/fast CPU run unless the user overrode a flag.
        for key, val in (("imgsz", 320), ("batch", 4), ("workers", 0)):
            if not any(a == f"--{key}" or a.startswith(f"--{key}=") for a in raw_argv):
                setattr(args, key, val)
        # The probe always trains with amp=False (CPU smoke test); see _probe_train.
        args.amp = False
        if args.exp == "all":
            print("[probe] --exp all is not applicable; probing Exp1_WIoU instead")
            args.exp = "1"
        args.exp_int = int(args.exp)
        return run_probe(args)

    exps = [0, 1, 2, 3] if args.exp == "all" else [int(args.exp)]

    print("=" * 78)
    print("TRACK A 4-GROUP ABLATION")
    print("=" * 78)
    print(f"groups      : {', '.join(EXP_NAMES[i] for i in exps)}")
    print(f"GAM tap     : {args.gam_at} (only Exp2/Exp3)")
    print(f"data        : {args.data}")
    print(f"epochs/batch: {args.epochs}/{args.batch}  imgsz={args.imgsz}  device={args.device}")
    print(f"init        : {'SCRATCH' if args.scratch else 'pretrained yolo11n.pt'}")
    print(f"mode        : {'EXECUTE' if args.execute else 'BENCHMARK' if args.benchmark else 'DRY-RUN'}")
    print(f"cost ref    : {HIST_EPOCH_SEC_B16:.2f} s/epoch (historical stock, batch=16, 200 ep)")

    if args.execute:
        rc = 0
        for i in exps:
            rc = train_one(i, args)
            if rc != 0:
                return rc
        return rc

    rows = []
    for i in exps:
        if args.benchmark:
            row = benchmark(i, args)
            rows.append(row)
            print(f"\n[{row['name']}] params={row['params']:,} GFLOPs={row['gflops']:.3f} "
                  f"batch={row['bench_batch']} median={row['median_step_ms']:.1f} ms/step "
                  f"({row['img_per_sec']:.1f} img/s)")
        else:
            row = dry_run(i, args)
            rows.append(row)
            print(f"\n[{row['name']}] params={row['params']:,} GFLOPs={row['gflops']:.3f} "
                  f"levels={row['levels']} strides={row['strides']}")
            print(f"  criterion={row['criterion']} loss={[round(v, 3) for v in row['loss']]} "
                  f"step={row['step_sec']:.2f}s grad_norm={row['grad_norm']:.3f} nan={row['grad_nan']}")
            print(f"  calls: GAM={row['gam_forward']} WIoU_bbox={row['wiou_bbox_forward']} "
                  f"BboxLoss={row['bbox_forward']}")

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    tag = "benchmark" if args.benchmark else "dryrun"
    out = OUT_ROOT / f"trackA_{tag}.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[json] {out}")

    if args.benchmark and rows:
        stock = next((r for r in rows if r["exp"] == 0), None)
        print("\n  -- epoch / total cost estimate (GPU-compute ratio vs stock) --")
        for r in rows:
            ratio = r["median_step_ms"] / stock["median_step_ms"] if stock else 1.0
            # historical 77.53 s/epoch is at batch 16; scale by 16/batch for the
            # number of optimizer steps, then by the measured per-step ratio.
            epoch_s = HIST_EPOCH_SEC_B16 * (16.0 / args.bench_batch) * ratio
            total_h = 4 * 100 * epoch_s / 3600.0
            print(f"    {r['name']:<14} ratio={ratio:.2f}x  ~{epoch_s:.0f} s/epoch  "
                  f"4x100ep ~{total_h:.1f} h  (4x200ep ~{total_h * 2:.1f} h)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
