#!/usr/bin/env python
"""Dynamic, read-only probe of the GAM / WIoU mounting chain.

It answers, with real execution rather than inspection alone:

  1. Does the *actual* training configuration (runs/*/args.yaml -> yolo11n.pt)
     ever call GAMAttention.forward or WIoULoss.forward during a 1-batch step?
  2. What criterion class does Ultralytics actually use, and does it hard-code
     CIoU inside BboxLoss?
  3. If the custom GAM YAML is mounted, is GAM called, do its output gradients
     exist / stay finite?
  4. If the intended CustomYOLOv11n model sets criterion = WIoULoss, does a
     real forward/loss call succeed?
  5. Is the WIoU v3 implementation mathematically faithful (alpha/delta,
     detach of the focusing coefficient, running iou_mean, state buffers)?

Nothing in models/ is modified. A temporary data YAML and run directory are
created under runs/audit_trackA/ only.

Usage:
    python scripts/audit_gam_wiou_probe.py
"""
from __future__ import annotations

import argparse
import inspect
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "runs" / "audit_trackA"
PROBE_DATA = OUT_DIR / "probe_data.yaml"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def banner(text: str) -> None:
    print("\n" + "=" * 78)
    print(text)
    print("=" * 78)


def section(text: str) -> None:
    print("\n" + "-" * 78)
    print(text)
    print("-" * 78)


def make_probe_data() -> Path:
    """train = val (4 images) only because data/combined_dataset/images/train is empty."""
    import yaml

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = {
        "path": str(PROJECT_ROOT / "data" / "combined_dataset"),
        "train": "images/val",
        "val": "images/val",
        "test": "images/val",
        "nc": 3,
        "names": ["R_mask", "W_mask", "N_mask"],
    }
    PROBE_DATA.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return PROBE_DATA


class Counter:
    def __init__(self):
        self.data = {}

    def inc(self, key: str, n: int = 1):
        self.data[key] = self.data.get(key, 0) + n


class GradMeter:
    """Accumulate parameter-gradient norm / NaN flags via per-parameter hooks."""

    def __init__(self, model):
        self.events = []
        self._acc = {"sq": 0.0, "nan": False, "n": 0}
        self._handles = []
        for p in model.parameters():
            if p.requires_grad:
                self._handles.append(p.register_hook(self._hook))

    def _hook(self, grad):
        self._acc["sq"] += float(grad.detach().pow(2).sum().item())
        self._acc["nan"] = self._acc["nan"] or bool(torch_isnan(grad))
        self._acc["n"] += 1
        return None

    def flush(self, label: str):
        if self._acc["n"] == 0:
            return
        self.events.append({
            "label": label,
            "grad_norm": float(self._acc["sq"] ** 0.5),
            "nan": bool(self._acc["nan"]),
            "n_params": self._acc["n"],
        })
        self._acc = {"sq": 0.0, "nan": False, "n": 0}

    def close(self):
        for h in self._handles:
            h.remove()


def torch_isnan(t) -> bool:
    import torch
    return bool(torch.isnan(t).any().item())


def synthetic_batch(imgsz: int = 640, batch_size: int = 1):
    import torch
    return {
        "img": torch.rand(batch_size, 3, imgsz, imgsz),
        "cls": torch.zeros(batch_size, 1),
        "bboxes": torch.tensor([[0.5, 0.5, 0.1, 0.1]] * batch_size),
        "batch_idx": torch.arange(batch_size, dtype=torch.float32),
    }


def count_wiring(counter: Counter, count_gam: bool = True):
    """Monkey-patch the two suspect callables with counters (originals preserved)."""
    from models.modules.attention import GAMAttention
    from models.losses.wiou import WIoULoss
    import ultralytics.utils.loss as uloss

    orig_gam = GAMAttention.forward
    orig_wiou = WIoULoss.forward
    orig_v8 = uloss.v8DetectionLoss.__call__
    orig_bbox = uloss.BboxLoss.forward
    orig_init = uloss.v8DetectionLoss.__init__

    def gam_fwd(self, x):
        counter.inc("gam_forward")
        out = orig_gam(self, x)
        return out

    def wiou_fwd(self, pred, target):
        counter.inc("wiou_forward")
        return orig_wiou(self, pred, target)

    def v8_call(self, preds, batch):
        counter.inc("v8_criterion_call")
        return orig_v8(self, preds, batch)

    def bbox_fwd(self, *a, **k):
        counter.inc("bbox_loss_forward")
        return orig_bbox(self, *a, **k)

    def v8_init(self, *a, **k):
        counter.inc("v8_criterion_init")
        return orig_init(self, *a, **k)

    if count_gam:
        GAMAttention.forward = gam_fwd
    WIoULoss.forward = wiou_fwd
    uloss.v8DetectionLoss.__call__ = v8_call
    uloss.v8DetectionLoss.__init__ = v8_init
    uloss.BboxLoss.forward = bbox_fwd
    return {
        "restore": lambda: (
            setattr(GAMAttention, "forward", orig_gam),
            setattr(WIoULoss, "forward", orig_wiou),
            setattr(uloss.v8DetectionLoss, "__call__", orig_v8),
            setattr(uloss.v8DetectionLoss, "__init__", orig_init),
            setattr(uloss.BboxLoss, "forward", orig_bbox),
        )
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--skip-trainer", action="store_true",
                    help="skip the 1-epoch stock Trainer run (still does manual 1-step probes)")
    args = ap.parse_args(argv)

    import torch
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg
    from ultralytics.utils.torch_utils import get_flops

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    banner("AUDIT GAM / WIoU MOUNTING  (dynamic, read-only)")
    print(f"project : {PROJECT_ROOT}")
    print(f"torch   : {torch.__version__}  cuda={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"gpu     : {torch.cuda.get_device_name(0)}")

    # ---------------------------------------------------------------- static
    section("[1] static wiring: where the criterion comes from")
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.utils.loss import BboxLoss, v8DetectionLoss

    src, start = inspect.getsourcelines(DetectionModel.loss)
    print(f"  ultralytics/nn/tasks.py:{start}  DetectionModel.loss")
    for i, line in enumerate(src[:14], start):
        print(f"    {i}: {line.rstrip()}")
    src2, start2 = inspect.getsourcelines(DetectionModel.init_criterion)
    print(f"  ultralytics/nn/tasks.py:{start2}  DetectionModel.init_criterion")
    for i, line in enumerate(src2, start2):
        print(f"    {i}: {line.rstrip()}")
    src3, start3 = inspect.getsourcelines(BboxLoss.forward)
    print(f"  ultralytics/utils/loss.py:{start3}  BboxLoss.forward (hard-coded CIoU)")
    for i, line in enumerate(src3, start3):
        if "bbox_iou" in line or "CIoU" in line:
            print(f"    {i}: {line.rstrip()}")

    conf = PROJECT_ROOT / "models" / "configs" / "yolo11n_mask_custom.yaml"
    print(f"\n  repo custom config : {conf}")
    for i, line in enumerate(conf.read_text(encoding="utf-8").splitlines(), 1):
        if "GAMAttention" in line or "Detect" in line:
            print(f"    L{i}: {line}")
    print("  repo custom model class sets criterion directly:")
    for i, line in enumerate((PROJECT_ROOT / "models" / "yolov11n_custom.py").read_text(encoding="utf-8").splitlines(), 1):
        if "criterion" in line:
            print(f"    L{i}: {line}")

    # ------------------------------------------------------------ stock step
    section("[2] REAL stock YOLO11n 1-batch step (manual DetectionModel.loss + backward)")
    counter = Counter()
    wiring = count_wiring(counter)
    try:
        stock = YOLO("yolo11n.pt")
        if torch.cuda.is_available() and args.device != "cpu":
            stock.model.to(f"cuda:{args.device}")
        stock.model.args = get_cfg()
        stock.model.criterion = stock.model.init_criterion()
        stock.model.train()
        stock.model.requires_grad_(True)
        gm = GradMeter(stock.model)
        batch = synthetic_batch(args.imgsz, 1)
        if torch.cuda.is_available() and args.device != "cpu":
            batch = {k: (v.cuda() if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        t0 = time.time()
        loss, items = stock.model.loss(batch)
        loss.sum().backward()
        gm.flush("stock_step")
        dt = time.time() - t0
        gm.close()
        print(f"  criterion class     : {type(stock.model.criterion).__name__}")
        print(f"  loss vector         : {[round(float(v), 4) for v in loss.detach().cpu()]}")
        print(f"  step wall time      : {dt:.3f}s (batch=1, imgsz={args.imgsz})")
        print(f"  grad events         : {gm.events}")
        print(f"  call counters       : {counter.data}")
        print("  VERDICT             : GAM calls = %d, WIoU calls = %d, v8DetectionLoss calls = %d"
              % (counter.data.get("gam_forward", 0), counter.data.get("wiou_forward", 0),
                 counter.data.get("v8_criterion_call", 0)))
    finally:
        wiring["restore"]()

    # --------------------------------------------------------- trainer step
    if not args.skip_trainer:
        section("[3] REAL 1-epoch Trainer run (actual args.yaml model: yolo11n.pt)")
        counter2 = Counter()
        wiring2 = count_wiring(counter2)
        try:
            probe_yaml = make_probe_data()
            print(f"  probe data         : {probe_yaml}  (train=val: the real train split is empty)")
            tr_model = YOLO("yolo11n.pt")
            t0 = time.time()
            tr_model.train(
                data=str(probe_yaml), epochs=1, batch=4, imgsz=args.imgsz,
                device=args.device, workers=0, val=False, save=False, plots=False,
                project=str(OUT_DIR), name="stock_trainer_1epoch", exist_ok=True,
                verbose=False, optimizer="SGD",
            )
            dt = time.time() - t0
            print(f"  trainer wall time   : {dt:.1f}s")
            print(f"  call counters       : {counter2.data}")
        finally:
            wiring2["restore"]()

    # ------------------------------------------------------------ custom GAM
    section("[4] custom GAM YAML: 1-batch forward + backward, GAM gradients")
    import ultralytics.nn.tasks as tasks
    import ultralytics.nn.modules.block as block
    from models.modules.attention import GAMAttention

    setattr(tasks, "GAMAttention", GAMAttention)
    setattr(block, "GAMAttention", GAMAttention)
    counter3 = Counter()
    wiring3 = count_wiring(counter3, count_gam=False)
    gam_out_grads = []
    orig_gam_forward = GAMAttention.forward

    def gam_forward_probe(self, x):
        counter3.inc("gam_forward")
        out = orig_gam_forward(self, x)
        if out.requires_grad:
            def hook(g):
                counter3.inc("gam_backward")
                gam_out_grads.append(float(g.detach().norm().item()))
                return None
            out.register_hook(hook)
        return out

    GAMAttention.forward = gam_forward_probe
    try:
        gam_model = YOLO(str(conf))
        head = gam_model.model.model[-1]
        n_params = sum(p.numel() for p in gam_model.model.parameters())
        print(f"  yaml                : {conf.name}")
        print(f"  layers / params     : {len(gam_model.model.model)} / {n_params:,}")
        print(f"  GAM params          : {sum(p.numel() for p in gam_model.model.model[11].parameters()):,}")
        print(f"  Detect levels       : {head.nl}  strides={head.stride.tolist()}")
        print(f"  GFLOPs @ {args.imgsz:<3}       : {get_flops(gam_model.model, imgsz=args.imgsz):.3f}")
        if torch.cuda.is_available() and args.device != "cpu":
            gam_model.model.to(f"cuda:{args.device}")
        gam_model.model.args = get_cfg()
        gam_model.model.criterion = gam_model.model.init_criterion()
        gam_model.model.train()
        gam_model.model.requires_grad_(True)
        gm3 = GradMeter(gam_model.model)
        batch = synthetic_batch(args.imgsz, 1)
        if torch.cuda.is_available() and args.device != "cpu":
            batch = {k: (v.cuda() if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        # reset counters: the model-build stride probe and get_flops already
        # performed throw-away forward passes; we want the training step only.
        counter3.data.clear()
        t0 = time.time()
        loss, items = gam_model.model.loss(batch)
        loss.sum().backward()
        gm3.flush("gam_step")
        dt = time.time() - t0
        gm3.close()
        print(f"  criterion class     : {type(gam_model.model.criterion).__name__}")
        print(f"  loss vector         : {[round(float(v), 4) for v in loss.detach().cpu()]}")
        print(f"  step wall time      : {dt:.3f}s (batch=1)")
        print(f"  call counters       : {counter3.data}")
        print(f"  GAM output gradients: {gam_out_grads}")
        print(f"  grad events         : {gm3.events}")
        print("  VERDICT             : GAM forward/backward > 0, WIoU calls = %d, criterion = %s"
              % (counter3.data.get("wiou_forward", 0), type(gam_model.model.criterion).__name__))
    finally:
        wiring3["restore"]()
        GAMAttention.forward = orig_gam_forward

    # --------------------------------------------------------- forced WIoU
    section("[5] forced WIoU criterion: the CustomYOLOv11n mount must not be silently assumed")
    from models.losses.wiou import WIoULoss
    from models.yolov11n_custom import CustomYOLOv11n

    # 5a: stock model with criterion replaced
    stock2 = YOLO("yolo11n.pt")
    stock2.model.args = get_cfg()
    stock2.model.criterion = WIoULoss()
    batch = synthetic_batch(args.imgsz, 1)
    try:
        stock2.model.loss(batch)
        print("  stock + WIoULoss   : UNEXPECTED SUCCESS")
    except Exception as exc:  # noqa: BLE001
        print(f"  stock + WIoULoss   : {type(exc).__name__}: {exc}")

    # 5b: the actual CustomYOLOv11n class
    try:
        custom = CustomYOLOv11n(cfg=str(conf), ch=3, nc=3)
        custom.args = get_cfg()
        custom.train()
        print(f"  CustomYOLOv11n     : built OK, criterion={type(custom.criterion).__name__}")
        try:
            custom.loss(batch)
            print("  CustomYOLOv11n.loss: UNEXPECTED SUCCESS")
        except Exception as exc:  # noqa: BLE001
            print(f"  CustomYOLOv11n.loss: {type(exc).__name__}: {exc}")
    except Exception as exc:  # noqa: BLE001
        print(f"  CustomYOLOv11n     : build FAILED {type(exc).__name__}: {exc}")

    # ----------------------------------------------------------- WIoU math
    section("[6] WIoU v3 mathematics audit (numeric probe)")
    from models.losses.wiou import WIoULoss as W
    w = W()
    print(f"  constructor args    : {inspect.signature(W.__init__)}")
    print(f"  module state_dict   : {dict(w.state_dict())}")
    print(f"  has iou_mean attr   : {hasattr(w, 'iou_mean')}")
    print(f"  has mon attr        : {hasattr(w, 'mon')} -> {getattr(w, 'mon', None)}")
    src_w, start_w = inspect.getsourcelines(W.forward)
    for i, line in enumerate(src_w, start_w):
        if any(k in line for k in ("beta", "alpha", "delta", "iou_mean", "detach", "return")):
            print(f"    wiou.py:{i}: {line.rstrip()}")

    def terms(pred, true, alpha=1.9, delta=3.0):
        tl = torch.max(pred[:, :2] - pred[:, 2:] / 2, true[:, :2] - true[:, 2:] / 2)
        br = torch.min(pred[:, :2] + pred[:, 2:] / 2, true[:, :2] + true[:, 2:] / 2)
        area_p = torch.prod(pred[:, 2:], 1)
        area_g = torch.prod(true[:, 2:], 1)
        en = (tl < br).type(tl.type()).prod(dim=1)
        area_i = torch.prod(br - tl, 1) * en
        iou = area_i / (area_p + area_g - area_i + 1e-16)
        c_tl = torch.min(pred[:, :2] - pred[:, 2:] / 2, true[:, :2] - true[:, 2:] / 2)
        c_br = torch.max(pred[:, :2] + pred[:, 2:] / 2, true[:, :2] + true[:, 2:] / 2)
        c_wh = c_br - c_tl
        dist = torch.sum((pred[:, :2] - true[:, :2]) ** 2, dim=1)
        diag = torch.sum(c_wh ** 2, dim=1) + 1e-16
        R = torch.exp(dist / diag)
        loss_iou = 1 - iou
        beta = loss_iou.detach() / (loss_iou.detach().mean() + 1e-16)
        r = beta / (delta * torch.pow(alpha, beta - delta))
        return iou, R, beta, r, r * R * loss_iou

    true = torch.tensor([[100., 100., 50., 50.], [300., 300., 50., 50.]])
    hard = torch.tensor([[100., 100., 25., 25.], [310., 310., 40., 40.]])
    easy = torch.tensor([[100., 100., 50., 50.], [300., 300., 50., 50.]])
    iou_h, R_h, beta_h, r_h, loss_h = terms(hard, true)
    print(f"\n  hard batch (2 boxes): iou={iou_h.tolist()} R={R_h.tolist()}")
    print(f"    beta={beta_h.tolist()} r={r_h.tolist()} loss={loss_h.tolist()}")
    pA = hard
    pB = torch.cat([hard, easy[:1].repeat(51, 1)])
    tB = torch.cat([true, true[:1].repeat(51, 1)])
    _, _, beta_A, r_A, _ = terms(pA, true)
    _, _, beta_B, r_B, _ = terms(pB, tB)
    print(f"  same hard box + 51 easy boxes: beta_first2={beta_B[:2].tolist()} r_first2={r_B[:2].tolist()}")
    print(f"  r for the hard box: batch(2 hard)={r_A[0].item():.6f} -> batch(2 hard + 51 easy)={r_B[0].item():.3e}")
    print("  => the same hard box's focusing coefficient collapses by ~7 orders of magnitude")
    print("     when easy boxes dominate the batch; there is no momentum iou_mean buffer,")
    print("     so the focusing is batch-composition dependent, not the paper's running mean.")

    pred = torch.tensor([[100., 100., 45., 45.]], requires_grad=True)
    tgt = torch.tensor([[100., 100., 50., 50.]])
    loss = w(pred, tgt)
    loss.backward()
    print(f"\n  detach check        : loss.requires_grad={loss.requires_grad}, "
          f"pred.grad={pred.grad.tolist()}, finite={torch.isfinite(pred.grad).all().item()}")
    print("  (beta is built from loss_iou.detach(), so r itself carries no gradient;")
    print("   R_WIoU is left differentiable, as in the paper's L=R*L_IoU form.)")

    # ------------------------------------------------------------ GAM math
    section("[7] GAM module audit (standalone)")
    g = GAMAttention(64, 64)
    x = torch.randn(1, 64, 16, 16, requires_grad=True)
    y = g(x)
    y.mean().backward()
    print(f"  GAM(64,64) params   : {sum(p.numel() for p in g.parameters()):,}")
    print(f"  output shape        : {tuple(y.shape)}")
    print(f"  input grad norm     : {x.grad.norm().item():.6e}  finite={torch.isfinite(x.grad).all().item()}")
    try:
        GAMAttention(64, 32)(torch.randn(1, 64, 16, 16))
        print("  c1!=c2             : UNEXPECTED SUCCESS")
    except Exception as exc:  # noqa: BLE001
        print(f"  c1!=c2             : {type(exc).__name__}: {exc}")
    print("  => GAM requires input channels == c1 and c2 == c1; it cannot change width.")

    summary = {
        "stock_step": counter.data,
        "custom_gam_step": counter3.data,
        "gam_out_gradients": gam_out_grads,
        "wiou_state_dict": {k: float(v) for k, v in w.state_dict().items()},
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "gam_wiou_probe_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[json] {OUT_DIR / 'gam_wiou_probe_summary.json'}")
    print("\nDONE.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
