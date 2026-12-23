# 赛道 A（第一阶段）：算法真伪与 GAM / WIoU 挂载链路只读取证报告

> 执行时间：2026-11-24（Asia/Shanghai）
> 工作目录：`E:\graduation_project\Mask-Wearing-Detection`
> 运行环境：Windows / Python 3.11.8 / torch 2.1.2+cu118 / ultralytics 8.4.14 / CUDA 11.8
> 硬件：NVIDIA GeForce RTX 3050 Laptop GPU（4 GB，`nvidia-smi` 显示 4096 MiB）/ i5-12500H / 15.7 GB RAM
> 审计对象：`artifacts/source/best.pt`（SHA256 `dbb2b48d…f075f3d9a`）
> 只读边界：**未修改 `models/`、未修改任何现有训练脚本、未伪造/平滑任何指标**。新增内容仅在 `scripts/`、`docs/audit/`；运行产物在 `runs/`（已被 `.gitignore` 忽略），临时 `labels/val.cache` 已删除。

---

## 0. 结论速览（先看这里）

| # | 待验证问题 | 结论 | 关键证据 |
|---|---|---|---|
| 1 | `artifacts/source/best.pt` 是不是原生 YOLO11n？ | **是**，`yaml_file: yolo11n.yaml`，3 类，3 个检测头，stride 8/16/32 | `[2]/[5]`，`assets/audit_model_truth.log` |
| 2 | 权重里有没有 GAM / 自定义 Attention / P2 stride=4 头？ | **没有**。GAM 计数 0；只有 C2PSA 内置 `Attention`（不是 GAM）；`nl=3`，无 stride 4 | `[4]/[5]`，`Verdict.has_gam=false` |
| 3 | checkpoint 记录的 epoch / best_fitness 是多少？ | `epoch=-1`、`best_fitness=None`、optimizer/ema/scaler 均未保存；但内嵌 `train_results` 有 **185 轮**，峰值 **mAP50=0.72064 / mAP50-95=0.46353 @ epoch 85** | `[7]`，`model_truth.json` |
| 4 | 这与仓库里的 200 轮 `results.csv`（0.850/0.539）一致吗？ | **不一致**。CSV 是另一次 200 轮运行：峰值 mAP50=0.8519@171、mAP50-95=0.54341@130，总耗时 15506.6 s；checkpoint 内嵌 185 轮总耗时 8614.06 s | 下表 §2.6 |
| 5 | 当前 val 上真实指标是多少？ | 4 张图、8 个 GT、**全部 class 0**；P=0.993585、R=1.0、mAP50=0.995、mAP50-95=0.626703；W/N 无 GT，逐类 AP 不可定义 | `[2]`，`assets/audit_val_truth.log` |
| 6 | `sample.jpg` 为什么把未戴口罩人脸判成 R_mask？ | **训练标签 ID 碰撞/脏标注**：m1 沿用的 2 类语义 `no_mask=0 / mask=1` 被原样并入 3 类命名 `R/W/N`，于是 `no_mask(0) → R_mask`、`mask(1) → W_mask`。模型是被这样监督出来的，不是单纯泛化误判 | §4，`prepare_dataset.py:36-39`、`merge_datasets.py:104-108/126-130` |
| 7 | GAM 在真实训练中调用过吗？ | **没有**。实际 `args.yaml` 的 `model` 全是 `yolo11n.pt`；1-batch/1-epoch 探针 GAM forward = **0** | §5.2，`assets/audit_gam_wiou_probe.log` |
| 8 | WIoU 在真实训练中调用过吗？ | **没有**。实际 criterion 是 `v8DetectionLoss`，`BboxLoss.forward` 硬编码 `CIoU=True`；WIoU forward = **0** | `loss.py:131`，`[2]` |
| 9 | 把 WIoU 强制挂上去会怎样？ | **直接崩溃**：`stock + WIoULoss` → `TypeError: tuple indices must be integers or slices, not tuple`；`CustomYOLOv11n.loss` → `TypeError: unhashable type: 'slice'` | §5.4 |
| 10 | `models/losses/wiou.py` 是 WIoU v3 吗？ | **不是**。没有 `iou_mean` 滑动均值，`state_dict()` 为空，`mon` 未使用，`alpha/delta` 硬编码；`beta` 用当前 batch 的 detached 均值归一化。同一个难样本的 r 可从 1.251821 塌到 2.932e-07（batch 里加入 51 个易样本） | §5.5 |
| 11 | 能否现在启动 4 组消融长训练？ | **不能**。`data/combined_dataset/images/train` 与 `labels/train` 均为 0；脚本会明确 `[BLOCKED]` 并退出 2。必须先恢复训练集 | §6.5 |
| 12 | 四组消融的算力大概多少？ | batch=8、640、AMP：约 120–126 ms/step；按历史 77.53 s/epoch（batch=16）外推，4×100 轮约 **17.2–18.1 h**，4×200 轮约 **34.5–36.1 h** | §6.6 |

> 一句话：**“0.850/0.539 的对外指标”不是这个 `best.pt` 的自带成绩；GAM/WIoU 从未进入任何可核验的训练记录；当前 val 只有 4 张标签全为 R_mask 的图，0.995 是标签污染造成的假高。**

---

## 1. 审计对象、环境与方法

### 1.1 环境实测

```text
python 3.11.8
torch 2.1.2+cu118
ultralytics 8.4.14
cuda_available True
cuda 11.8
device_count 1
gpu NVIDIA GeForce RTX 3050 Laptop GPU
```

`nvidia-smi`（2026-11-24 13:25）：

```text
NVIDIA-SMI 610.62       Driver Version: 610.62       CUDA Version: 13.3
NVIDIA GeForce RTX 3050 ...  4096MiB   513MiB / 4096MiB   67C   20W / 61W
```

### 1.2 只读边界与副作用

- 没有修改 `models/` 下任何文件；没有修改 `models/train_thesis.py`、已删除的 `models/train_yolov11_mask_detection.py` 或任何 `runs/*/args.yaml`。
- 新增只读诊断脚本：
  - `scripts/audit_model_truth.py`
  - `scripts/audit_val_truth.py`
  - `scripts/audit_gam_wiou_probe.py`
  - `scripts/run_trackA_ablations.py`（默认 dry-run，只有显式 `--execute` 才会长训练）
  - `scripts/audit_gam_onnx_cost.py`
- 运行产生的 `runs/audit_trackA/`、`runs/trackA_ablation/` 均在被忽略的 `runs/` 下。
- Ultralytics 运行 val 时会生成 `data/combined_dataset/labels/val.cache`；审计结束后已删除。

### 1.3 原始日志

| 日志 | 内容 |
|---|---|
| [`assets/audit_model_truth.log`](assets/audit_model_truth.log) | 权重身份、names、yaml、模块统计、参数量、GFLOPs、checkpoint 元数据 |
| [`assets/audit_val_truth.log`](assets/audit_val_truth.log) | 真实 val、逐类 AP、混淆矩阵、sample.jpg 预测、标签溯源 |
| [`assets/audit_gam_wiou_probe.log`](assets/audit_gam_wiou_probe.log) | GAM/WIoU 动态探针、强制挂载崩溃、WIoU 数学审计、GAM 模块审计 |
| [`assets/ablation_dryrun.log`](assets/ablation_dryrun.log) | 四组消融 dry-run（参数/GFLOPs/调用计数/梯度） |
| [`assets/ablation_benchmark.log`](assets/ablation_benchmark.log) | 四组消融 GPU 步时与算力外推 |
| [`assets/gam_onnx_cost.log`](assets/gam_onnx_cost.log) | ONNX 体积与 ORT CPU 延迟 |

---

## 2. `artifacts/source/best.pt` 真身

### 2.1 文件身份

```text
checkpoint      : E:\graduation_project\Mask-Wearing-Detection\artifacts\source\best.pt
size            : 5,482,387 bytes (5.23 MiB)
mtime           : 2026-01-21 19:33:50
sha256          : dbb2b48de600c259066c0e2708ecf60c4267f3c431e4b992bf40b66f075f3d9a
checkpoint keys : ['best_fitness', 'date', 'docs', 'ema', 'epoch', 'git', 'license', 'model',
                   'optimizer', 'scaler', 'train_args', 'train_metrics', 'train_results',
                   'updates', 'version']
ckpt date       : 2026-01-21T18:16:27.563430
ckpt version    : 8.4.6
ckpt epoch      : -1
ckpt best_fit   : None
optimizer saved : False
scaler saved    : False
ema saved       : False
updates saved   : None
```

> `epoch=-1`、`best_fitness=None`、optimizer/ema/scaler 全空，说明这不是原始训练 checkpoint，而是**被重新保存/剥离过的推理权重**。它不能 resume，也不能用 `epoch` 字段判断训练轮数；唯一可信的训练历史是内嵌的 `train_results`。

### 2.2 类别 ID → 名称（完整映射）

```text
[1] model.names (complete id -> name mapping)
  0 -> 'R_mask'
  1 -> 'W_mask'
  2 -> 'N_mask'
  nc = 3
```

结合 README 第 246 行“R_mask 规范戴口罩”，可确认语义为：`0=R_mask=规范佩戴`、`1=W_mask=未规范佩戴`、`2=N_mask=未佩戴`。

### 2.3 网络结构、模块类型统计、参数量、GFLOPs

```text
[2] model.yaml (the architecture actually stored in the checkpoint)
  yaml_file : yolo11n.yaml
  scale     : n   nc: 3   ch: 3
  backbone  : 11 layers
    b00  [-1, 1, 'Conv', [64, 3, 2]]
    ...
    b09  [-1, 1, 'SPPF', [1024, 5]]
    b10  [-1, 2, 'C2PSA', [1024]]
  head      : 13 layers
    h00  [-1, 1, 'nn.Upsample', ['None', 2, 'nearest']]
    ...
    h12  [[16, 19, 22], 1, 'Detect', ['nc']]
```

顶层 24 层（`model.model`）的类型统计：

```text
  00  Conv           params=         464
  01  Conv           params=       4,672
  02  C3k2           params=       6,640
  03  Conv           params=      36,992
  04  C3k2           params=      26,080
  05  Conv           params=     147,712
  06  C3k2           params=      87,040
  07  Conv           params=     295,424
  08  C3k2           params=     346,112
  09  SPPF           params=     164,608
  10  C2PSA          params=     249,728
  11  Upsample       params=           0
  12  Concat         params=           0
  13  C3k2           params=     111,296
  14  Upsample       params=           0
  15  Concat         params=           0
  16  C3k2           params=      32,096
  17  Conv           params=      36,992
  18  Concat         params=           0
  19  C3k2           params=      86,720
  20  Conv           params=     147,712
  21  Concat         params=           0
  22  C3k2           params=     378,880
  23  Detect         params=     431,257
```

全部模块类（含容器）：

```text
[4a] all module classes (including containers)
  Conv2d               x 88
  BatchNorm2d          x 81
  Conv                 x 75
  Sequential           x 18
  Bottleneck           x 11
  ModuleList           x 10
  C3k2                 x 8
  DWConv               x 6
  Identity             x 5
  Concat               x 4
  C3k                  x 3
  Upsample             x 2
  Attention            x 1
  C2PSA                x 1
  DFL                  x 1
  Detect               x 1
  DetectionModel       x 1
  MaxPool2d            x 1
  PSABlock             x 1
  SPPF                 x 1
  SiLU                 x 1
  distinct types = 21
```

叶子模块（真正带参数的卷积/BN 等）：

```text
[4b] concrete leaf module types
  Conv2d               x 88
  BatchNorm2d          x 81
  Identity             x 5
  Concat               x 4
  Upsample             x 2
  MaxPool2d            x 1
  SiLU                 x 1
  distinct types = 7
```

> 说明：`Attention x 1` 是 `C2PSA` 内部自带的 `ultralytics.nn.modules.block.Attention`，不是本项目的 `GAMAttention`。审计脚本已按“模块类名 + 模块来源”区分，避免把内置 Attention 误判成 GAM。

参数量 / GFLOPs：

```text
[6] parameters and GFLOPs
  parameters (unfused, total)     : 2,590,425
  requires_grad after YOLO() load : 0  (inference mode freezes params)
  YOLO11n summary (fused): 101 layers, 2,582,737 parameters, 0 gradients, 6.3 GFLOPs
  parameters (fused, inference)   : 2,582,737
  GFLOPs @ 640                    : 6.443
```

- 训练态未融合：**2,590,425**；
- 推理态 BN 融合：**2,582,737**（与 `artifacts/source/README.md:20`、README:113 一致）；
- `get_flops(imgsz=640)`：**6.443 GFLOPs**（Ultralytics 打印 6.3，是显示精度/融合差异）。

### 2.4 明确回答：GAM / 自定义 Attention / P2 stride=4？

```text
[5] detection head / strides
  head type      : Detect
  nl (levels)    : 3
  nc             : 3
  reg_max        : 16
  strides        : [8.0, 16.0, 32.0]
  P2 stride==4 ? : False
  Detect inputs  : [16, 19, 22]

  project-custom attention modules : NONE
  built-in ultralytics attention   : ['model.10.m.0.attn']
  GAM present in architecture      : False
```

结论：

1. **不含 GAM**；
2. **不含项目自定义 Attention**（`models.modules.attention.GAMAttention` 计数为 0）；
3. **不含 P2 stride=4 检测头**（只有 P3/P4/P5 三尺度，stride 8/16/32）。

### 2.5 checkpoint 内嵌训练历史

```text
[7] training provenance embedded in the checkpoint
  train_args.model          : yolo11n.pt
  train_args.data           : data/mask_detection_combined.yaml
  train_args.epochs         : 200
  train_args.patience       : 100
  train_args.batch          : 16
  train_args.imgsz          : 640
  train_args.device         : 0
  train_args.workers        : 8
  train_args.project        : runs/yolov11_mask_detection
  train_args.name           : custom_v2_accum
  train_args.optimizer      : auto
  train_args.seed           : 0
  train_args.cos_lr         : False
  train_args.close_mosaic   : 15
  train_args.box            : 7.5
  train_args.cls            : 0.5
  train_args.dfl            : 1.5

  embedded train_results keys     : ['epoch', 'time', 'train/box_loss', ...]
  embedded epochs                 : 185  (first=1, last=185)
  metrics/mAP50(B)            : last=0.68287  max=0.72064 @ epoch 85
  metrics/mAP50-95(B)         : last=0.44138  max=0.46353 @ epoch 85
  metrics/precision(B)        : last=0.69750  max=0.76363 @ epoch 78
  metrics/recall(B)           : last=0.71296  max=0.78301 @ epoch 29
  embedded train_metrics      : {'metrics/precision(B)': 0.66537,
                                 'metrics/recall(B)': 0.75279,
                                 'metrics/mAP50(B)': 0.72064,
                                 'metrics/mAP50-95(B)': 0.46353,
                                 'fitness': 0.46353}
```

> 内嵌历史只有 **185 轮**，峰值在 **epoch 85**；`patience=100` 意味着“best@85 之后 100 轮无提升 → 185 轮早停”。这条历史与 200 轮 CSV 不是同一次运行。

### 2.6 关键矛盾：checkpoint 185 轮 vs `results.csv` 200 轮 vs README

| 来源 | 轮数 | best mAP50 | best mAP50-95 | best P | best R | 总耗时 |
|---|---:|---:|---:|---:|---:|---:|
| `best.pt` 内嵌 `train_results` | **185（早停）** | **0.72064 @85** | **0.46353 @85** | 0.76363 @78 | 0.78301 @29 | **8614.06 s** |
| `runs/yolov11_mask_detection/custom_v2_accum/results.csv` | **200** | **0.8519 @171** | **0.54341 @130** | 0.97095 @2 | 0.8607 @180 | **15506.6 s** |
| README:244-245 引用值 | 200 | 0.850 | 0.539 | 0.822 | 0.839 | — |
| 当前 4 图 val（本次实测） | — | 0.995 | 0.627 | 0.994 | 1.000 | —（8 个 GT，全 R） |

进一步核对 `results.csv` 末轮：

```text
200,15506.6,0.71559,0.26493,1.0706,0.82228,0.83911,0.84976,0.53858,...
```

即 README 的 0.850/0.539/P0.822/R0.839 来自 **200 轮 CSV 的末轮**，而不是 `best.pt` 内嵌的 185 轮历史。两者至少有一个不是“这个权重”的成绩。

可能解释（按证据强度排序）：

1. `best.pt` 是 185 轮早停那次运行的权重，CSV 是另一次 200 轮运行的结果；两者同名 `custom_v2_accum`，但文件日期、总耗时、峰值轮次都不同；
2. `best.pt` 的权重来自 200 轮运行，但 `train_results`/`train_metrics` 是旧的/被覆盖的元数据；
3. `weights/best.pt` 被手工替换过。

仅凭 checkpoint 无法区分 1 和 2；但可以确定：**“0.850/0.539”不能直接归因于 `artifacts/source/best.pt`**。若在对外材料中写“本权重 mAP50=0.850”，复现时就会暴露。

旁证：

- `weights/backup_20260123_142652/best.pt` 不是可读的 torch zip（首字节 `IUentry_`，`torch.load` 报 `ValueError: could not convert string to int`），无法用于交叉核对；
- `runs/detect/runs/yolov11_mask_detection/thesis_custom_wiou/` 的 `args.yaml` 明确 `epochs: 1`、`patience: 0`、`model: yolo11n.pt`，其 `results.csv` 只有 1 轮（mAP50 0.39374 / mAP50-95 0.16196），是冒烟训练，不是 200 轮结果；
- `artifacts/source/README.md:14-20` 只说“原生三尺度 YOLO11n，2,582,737 参数，6.4 GFLOPs”，没有声称 0.850。

### 2.7 小结

- 权重本体：**原生 YOLO11n、3 类、3 尺度、无 GAM、无 P2、2.59M 参数、6.44 GFLOPs**。
- 权重身份：**被剥离的推理权重**（epoch=-1，无 optimizer/ema），不是原始训练 checkpoint。
- 权重成绩：**内嵌历史峰值 0.72064/0.46353 @85，185 轮早停**；与仓库 200 轮 CSV 的 0.8519/0.54341 不是同一次运行。
- 因此，**“best.pt = 0.850/0.539 的模型”这一说法目前不成立**，必须先解决 provenance。

---

## 3. 在 `data/combined_dataset/images/val` 上的真实 val

### 3.1 当前 val 集状态：4 张图、8 个 GT、全部 class 0

```text
[1] label audit of data/combined_dataset/images/val
  val images : 4
    m1_13_Interview_Interview_On_Location_13_1014.jpg  (99,321 B)
    m1_13_Interview_Interview_On_Location_13_17.jpg  (83,776 B)
    m1_13_Interview_Interview_On_Location_13_510.jpg  (204,671 B)
    m1_13_Interview_Interview_On_Location_13_522.jpg  (104,150 B)
  train images: 0
  train labels: 0
  class-id histogram across all val labels: {0: 8}
    m1_13_Interview_Interview_On_Location_13_1014.txt: n=5 class_ids=[0, 0, 0, 0, 0]
    m1_13_Interview_Interview_On_Location_13_17.txt: n=1 class_ids=[0]
    m1_13_Interview_Interview_On_Location_13_510.txt: n=1 class_ids=[0]
    m1_13_Interview_Interview_On_Location_13_522.txt: n=1 class_ids=[0]
```

即**训练集完全是空的**（`train images: 0`、`train labels: 0`），当前仓库无法复现 200 轮训练；val 也只剩 4 张图。

### 3.2 原始终端输出（真实 Ultralytics val）

命令：

```powershell
& .\.venv\Scripts\python.exe scripts\audit_val_truth.py --device 0 --batch 4
```

关键输出：

```text
Ultralytics 8.4.14  Python-3.11.8 torch-2.1.2+cu118 CUDA:0 (NVIDIA GeForce RTX 3050 Laptop GPU, 4096MiB)
YOLO11n summary (fused): 101 layers, 2,582,737 parameters, 0 gradients, 6.3 GFLOPs

val: Scanning .../labels/val... 4 images, 0 backgrounds, 0 corrupt: 100% 4/4
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% 1/1
                   all          4          8      0.994          1      0.995      0.627
                R_mask          4          8      0.994          1      0.995      0.627
Speed: 2.0ms preprocess, 195.0ms inference, 0.0ms loss, 7.2ms postprocess per image
Results saved to runs/audit_trackA/val_truth

  -- overall --
    metrics/precision(B)        : 0.9935850704799146
    metrics/recall(B)           : 1.0
    metrics/mAP50(B)            : 0.995
    metrics/mAP50-95(B)         : 0.626703082706767
    fitness                     : 0.626703082706767
```

### 3.3 逐类 AP 与完整混淆矩阵

```text
  -- per class --
     id  name                P          R       AP50    AP50-95      GT
      0  R_mask       0.993585   1.000000   0.995000   0.626703       8
      1  W_mask            n/a        n/a        n/a        n/a       0  (no GT instance)
      2  N_mask            n/a        n/a        n/a        n/a       0  (no GT instance)
```

```text
  Confusion matrix (rows = PREDICTED, cols = TRUE; last = background)
                        R_mask        W_mask        N_mask    background
          R_mask             7             0             0             1
          W_mask             0             0             0             0
          N_mask             1             0             0             0
      background             0             0             0             0
```

解读：

- 8 个 GT 全部是 R_mask；预测出 9 个框（7 个正确 R、1 个 R→N、1 个 R 的误检/重复框）。
- Recall=1.0 是因为没有任何“漏检”（background 行全 0）；那 1 个 R→N 只是分类错，不是漏检。
- P=0.994 是在最大 F1 置信度下的值，不是 conf=0.001 时的原始 P；conf=0.001 时共 9 个预测，只有 7 个类正确（1 个 R→N、1 个背景 FP），原始检测 P≈7/9≈0.78。
- **W_mask / N_mask 没有 GT，AP 不可定义**；“逐类 AP 三个数”在当前 val 上无法得到，任何把 W/N 的 AP 写成 0 或 n/a 以外的数字都缺乏依据。

混淆矩阵 CSV：[`runs/audit_trackA/confusion_matrix_val.csv`](../../runs/audit_trackA/confusion_matrix_val.csv)；图：[`assets/confusion_matrix_4img.png`](assets/confusion_matrix_4img.png)。

### 3.4 为什么 0.995 是“假高”

1. val 只有 4 张图、8 个实例，统计量极小；单个框的变动就能让 mAP 大幅跳动。
2. 8 个 GT **全部是 class 0（R_mask）**；模型只要偏向 R_mask，就能拿到高 P/R/AP。
3. 这 4 张图的视觉内容全是**未戴口罩**的人脸（见 §4）；把未戴口罩标成 R_mask 本身就是错的。
4. 因此 0.995/0.627 **不能代表三分类口罩检测性能**，只能说明“模型在这 4 张被污染标签的图上拟合得很好”。

结论：**这次 val 是“标签污染下的自洽”，不是“模型真实泛化”。**

### 3.5 与全量 val 的关系

`runs/detect/runs/yolov11_mask_detection/thesis_custom_wiou/` 的 1 轮冒烟训练曾在一个更大的 val 上跑过（其 `confusion_matrix.png` 有 937 个 GT）。本次仓库只剩 4 张图，无法复现那次的 937 个 GT，也无法复现 200 轮指标。详见 §4.5。

---

## 4. `artifacts/golden/sample.jpg` 误判根因

### 4.1 图像身份：它就是 val 里的 `m1_..._1014.jpg`

```text
  sample : artifacts/golden/sample.jpg  (99,321 B)
  sha256 : a4a893e10944124ecf2d809fb521ba1251bb60866b4a95cc1e91f75b58c1af1b
  byte-identical val image(s): ['m1_13_Interview_Interview_On_Location_13_1014.jpg']
```

`sample.jpg` 与 val 的 1014 图**字节完全一致**；它不是“额外测试图”，而是 val 的一个成员。它的 GT 是 5 个框、全部 class 0。

### 4.2 真实预测：6 个原始框 → 5 张唯一人脸

```text
  raw predictions @ conf>=0.25 : 6
     #  class          conf  xyxy
     0  R_mask       0.8179  [149.8, 398.3, 236.9, 508.8]
     1  R_mask       0.8013  [478.7, 517.0, 894.5, 915.8]
     2  R_mask       0.6960  [86.1, 712.4, 294.2, 911.5]
     3  N_mask       0.6212  [654.9, 101.9, 802.6, 273.4]
     4  R_mask       0.5509  [126.3, 38.9, 218.8, 151.3]
     5  R_mask       0.3991  [655.1, 104.1, 801.8, 273.7]
```

```text
  deduplicated unique faces (IoU<0.6 across classes): 5
    face 0: R_mask     conf=0.8179 xyxy=[149.8, 398.3, 236.9, 508.8]
    face 1: R_mask     conf=0.8013 xyxy=[478.7, 517.0, 894.5, 915.8]
    face 2: R_mask     conf=0.6960 xyxy=[86.1, 712.4, 294.2, 911.5]
    face 3: N_mask     conf=0.6212 xyxy=[654.9, 101.9, 802.6, 273.4]
    face 4: R_mask     conf=0.5509 xyxy=[126.3, 38.9, 218.8, 151.3]
  deduplicated class counts: {R_mask:4, N_mask:1}
```

`sample.jpg` 是一张 5 格拼图（杨幂童年照），视觉上有 **5 张未戴口罩的人脸**：

| 位置 | 人脸 | GT | 模型预测 | 置信度 |
|---|---|---|---|---|
| 左上 | 小男孩 | R_mask (0) | **R_mask** | 0.5509 |
| 右上 | 成年女性 | R_mask (0) | **N_mask** | 0.6212（另有 R_mask 0.3991 重复框，跨类 NMS 未抑制） |
| 左中 | 女孩 | R_mask (0) | **R_mask** | 0.8179 |
| 左下 | 女孩 | R_mask (0) | **R_mask** | 0.6960 |
| 右下 | 成年女性 | R_mask (0) | **R_mask** | 0.8013 |

因此：

- **5 张人脸中 4 张判 R_mask、1 张判 N_mask**；
- 如果只数 **4 张成年人脸**：右上 N_mask，其余 3 张 R_mask → **正好是“4 张里 3 张 R_mask”**；
- 小男孩也被判 R_mask，所以总共 4 张 R_mask；
- 从语义上说，**右上女性的 N_mask 是唯一“判对”的**；但对着这份 GT，它被记成 R→N 的分类错误。

预测可视化：[`assets/sample_pred.jpg`](assets/sample_pred.jpg)

![sample.jpg 预测](assets/sample_pred.jpg)

### 4.3 它的 GT 是什么？

```text
  GT for the identical val image (m1_13_Interview_Interview_On_Location_13_1014.txt, 1024x930):
    cls=0 (R_mask)  xyxy=[131.0, 33.0, 211.0, 143.0]
    cls=0 (R_mask)  xyxy=[671.0, 95.0, 793.0, 265.0]
    cls=0 (R_mask)  xyxy=[159.0, 383.0, 235.0, 511.0]
    cls=0 (R_mask)  xyxy=[101.0, 679.0, 289.0, 915.0]
    cls=0 (R_mask)  xyxy=[511.0, 401.0, 895.0, 917.0]
  GT class histogram: {0: 5}
  GT instances: 5
```

5 个框恰好对应 5 张脸，但**全部标成 class 0 = R_mask（规范戴口罩）**。图像上没有任何口罩。这不是“模型看错”，而是“标签告诉模型：这些裸脸就是 R_mask”。

### 4.4 根因链：2 类标注 → 3 类命名，ID 碰撞

这是本报告最关键的发现。证据链如下（全部可在仓库中逐行核对）：

#### (1) 数据集准备脚本使用的是 2 类方案：`no_mask=0, mask=1`

`data/prepare_dataset.py:35-39`：

```python
# YOLO类别定义（按项目需求仅保留戴口罩/未戴口罩两类）
self.classes = {
    'no_mask': 0,
    'mask': 1,
}
```

`data/simple_dataset_prep.py:26-30` 同样是：

```python
# YOLO类别定义
self.classes = {
    'no_mask': 0,      # 未戴口罩
    'mask': 1,         # 戴口罩
}
```

#### (2) 合并脚本把 m1/m3 的标签文件原样复制，不做 ID 重映射

`data/merge_datasets.py:104-108`：

```python
dst_img_path = target_img_dir / f"{prefix}_{img_path.name}"
dst_lbl_path = target_lbl_dir / f"{prefix}_{lbl_name}"

shutil.copy(img_path, dst_img_path)
shutil.copy(src_lbl_path, dst_lbl_path)   # 标签原样复制，未改 class_id
```

#### (3) 合并脚本只为 m4 定义了 3 类映射

`data/merge_datasets.py:125-130`：

```python
# 2. Define Class Mapping (for Maskdata4)
mapping = {
    'with_mask': 0,
    'mask_weared_incorrect': 1,
    'without_mask': 2
}
```

#### (4) 最终 YAML 的类别名是 3 类

`data/mask_detection_combined.yaml:11-14`：

```yaml
names:
  - R_mask
  - W_mask
  - N_mask
```

#### (5) m1 的标签实际全是 0，而 m1 图像是裸脸

本次审计统计：

```text
maskdata1/train label class histogram: {0: 9}
maskdata1/val   label class histogram: {0: 13}
spot-checked maskdata1 images are bare-faced interview stills; all 22 labels are class 0
merge maps class 0 -> R_mask  ==>  bare faces are supervised as R_mask
```

抽查看图：`maskdataset/maskdata1/mark-datas/images/train/13_Interview_Interview_2_People_Visible_13_102.jpg` 是典型的无口罩采访照，标签为 `0 ...`；val 的 4 张图（1014/17/510/522）也都是无口罩人脸，标签全 0。

#### (6) 结论

```text
m1（仓库 2 类准备脚本定义；m1 标签实测全 0）：0 = no_mask，1 = mask
合并后的 3 类语义：0 = R_mask（规范佩戴），1 = W_mask（未规范佩戴），2 = N_mask（未佩戴）

0: no_mask  →  R_mask   （语义反转）
1: mask     →  W_mask   （语义反转）
```

> 这里只说 m1：m1 的 22 个标签全 0，抽查图像是裸脸，2 类语义有直接证据。m3 的标签只剩不可读的 `.cache`；m4 只剩 8 个 XML 且 images 为空。不对它们的映射做超出证据的断言；但它们经过同一 `merge_datasets.py` 路径，风险相同，重建时必须一并审计。

这就是为什么：

- `sample.jpg` 上 5 张裸脸的 GT 全是 R_mask；
- 模型把 4 张裸脸判成 R_mask 时，**在标签意义上它是“对的”**；
- 当前 val 的 mAP50=0.995 是“模型学会了这个错误映射”，不是“模型学会了戴口罩检测”；
- 全量 1 轮混淆矩阵里出现 **R→W 135、W→R 33、R→N 26、N→R 45** 的混乱，以及 N 类 62 个漏检，正是 2 类/3 类语义错位的典型表现（见 §4.5）。

> 因此，`sample.jpg` 的定性不是“模型泛化误判”，而是 **训练集标注脏 + class_id 映射错**。模型只是忠实地拟合了脏标签。

### 4.5 全量 val 旁证：1 轮冒烟训练的 937 个 GT

`runs/detect/runs/yolov11_mask_detection/thesis_custom_wiou/confusion_matrix.png`（1 epoch，stock YOLO11n，非最终模型）读数如下：

| Predicted \ True | R_mask | W_mask | N_mask | background |
|---|---:|---:|---:|---:|
| R_mask | 380 | 33 | 45 | 282 |
| W_mask | 135 | 39 | 17 | 89 |
| N_mask | 26 | 1 | 24 | 55 |
| background | 159 | 16 | 62 | 0 |

GT 合计：`R=380+135+26+159=700`、`W=33+39+1+16=89`、`N=45+17+24+62=148`，共 **937** 个实例。val 的类别分布是 **R 74.7% / W 9.5% / N 15.8%**，严重偏向 R_mask。

同一 1 轮运行的 `val_batch0_labels.jpg` 提供了更直接的视觉旁证：`m1_test_*` 的**戴口罩**人脸被标成 `W_mask`，而 `m1_...` 的**裸脸**被标成 `R_mask`。这正是 `mask(1)→W_mask`、`no_mask(0)→R_mask` 的语义反转。

图：[`assets/fullval_labels_1epoch.jpg`](assets/fullval_labels_1epoch.jpg)

![全量 val 标签（1 轮冒烟）](assets/fullval_labels_1epoch.jpg)

训练集标签分布（同一 combined 数据集，`labels.jpg` 柱状图）：

```text
R_mask 7817
W_mask 3169
N_mask 2309
合计 13295（R 58.8% / W 23.8% / N 17.4%）
```

两个现象互相印证：

- 训练集与 val 都严重偏向 R_mask；
- 混淆矩阵中 R/W 大量互串（R→W 135、W→R 33），N 的 45 个被误判成 R、62 个漏检。

> 注意：这是 **1 轮冒烟模型**，不能当作最终精度；它只用于证明“标签分布/映射”问题，不用于评价 200 轮模型。

图：[`assets/confusion_matrix_fullval_1epoch.png`](assets/confusion_matrix_fullval_1epoch.png)、[`assets/train_labels_1epoch.jpg`](assets/train_labels_1epoch.jpg)

### 4.6 定性结论

| 假设 | 是否成立 | 依据 |
|---|---|---|
| 模型泛化差，把裸脸误判成 R_mask | **不是主因** | 裸脸 GT 本身就是 R_mask；模型在有监督地拟合 |
| 训练集标注脏（裸脸标成 R_mask） | **成立** | 4 张 val 图 + m1 22 个标签全 0，抽查图像为裸脸 |
| class_id 映射错（2 类 → 3 类碰撞） | **成立，且是根因** | `prepare_dataset.py:36-39`、`merge_datasets.py:104-108/126-130`、YAML names |
| val 指标 0.995 可信 | **不成立** | 8 个 GT 全 R；W/N 无 GT；样本仅 4 张 |
| 模型完全没学到东西 | **不成立** | 结构/权重是正常 YOLO11n；它在脏标签上拟合得很好，右上女性甚至判了 N_mask |

---

## 5. GAM 与 WIoU 是否真正挂载进训练管线

### 5.1 静态审查：代码存在 ≠ 训练使用

#### 5.1.1 `models/train_thesis.py` 只用 stock 权重

`models/train_thesis.py:8-9`：

```python
pt_path = r"E:\graduation_project\Mask-Wearing-Detection\yolo11n.pt"
model = YOLO(pt_path)
```

`models/train_thesis.py:12-25` 的 `model.train(...)` 只传 `data/epochs/imgsz/batch/device/project/name/plots/save/save_period/verbose`；**没有自定义 YAML、没有 GAM、没有 WIoU、没有 criterion 替换**。

#### 5.1.2 已删除的 `train_yolov11_mask_detection.py` 也没有真正使用

该文件在 commit `3824274^` 中存在（本次用 `git show "3824274^:models/train_yolov11_mask_detection.py"` 读取），关键行：

- `L179`：`use_custom = self.model_size in ["yolo11n_mask_custom", "custom"]`
- `L184`：只有 `use_custom=True` 才 `model = YOLO(custom_cfg)`
- `L442`：`--model` 默认值是 `yolo11n`，所以默认路径是 stock
- `L32-36`：`WIoULoss` 只是 `try: from models.losses.wiou import WIoULoss`，注释写“保留 WIoU 模块引用（原设计一致性）”，**后续从未使用**
- `L210-215`：所谓“WIoU 策略对齐”只是把 `box` 从 7.5 改成 8.0、`dfl` 从 1.5 改成 2.0，**没有替换损失函数**
- 全文没有 `CustomYOLOv11n` 的实例化，也没有 `criterion = ...` 的赋值

> 参数对不上：该脚本写的是 `optimizer='SGD'`、`box=8.0`、`dfl=2.0`、`seed=42`；而实际 `custom_v2_accum/args.yaml` 是 `optimizer=auto`、`box=7.5`、`dfl=1.5`、`seed=0`，`thesis_custom_wiou/args.yaml` 又是 `SGD`、`box=8.0`、`dfl=2.0`、`seed=42`。**三套参数互不一致**，说明这个脚本也不是 200 轮运行的启动脚本；“WIoU 对齐”的注释与实际运行参数也对不上。

#### 5.1.3 两个真实 `args.yaml` 都写 `model: yolo11n.pt`

`runs/yolov11_mask_detection/custom_v2_accum/args.yaml:3`：

```yaml
model: yolo11n.pt
```

`runs/detect/runs/yolov11_mask_detection/thesis_custom_wiou/args.yaml:3-7`：

```yaml
model: yolo11n.pt
data: data/mask_detection_combined.yaml
epochs: 1
time: null
patience: 0
```

- `custom_v2_accum`：200 轮、patience 100、batch 16、seed 0、optimizer auto；
- `thesis_custom_wiou`：**1 轮冒烟**、patience 0、batch 8、seed 42、optimizer SGD；
- 两次都是 stock YOLO11n，**都没有走 custom YAML**。

#### 5.1.4 `CustomYOLOv11n` 是死代码

`models/yolov11n_custom.py:10-20`：

```python
class CustomYOLOv11n(DetectionModel):
    def __init__(self, cfg='models/configs/yolo11n_mask_custom.yaml', ch=3, nc=3, **kwargs):
        super().__init__(cfg=cfg, ch=ch, nc=nc, **kwargs)
        # ...
        self.criterion = WIoULoss()
```

问题：

1. 没有任何训练脚本 import 它；`models/train_thesis.py` 不 import，已删除的 `train_yolov11_mask_detection.py` 也不 import；
2. 即使 import，`DetectionModel.loss` 的调用约定是 `self.criterion(preds, batch)`（见 `ultralytics/nn/tasks.py:321-333`），而 `WIoULoss.forward(pred_bboxes, true_bboxes)` 需要两个框张量；`preds` 是模型输出（tuple/dict），不是框张量；
3. 动态探针已实测：`CustomYOLOv11n.loss(batch)` 直接 `TypeError`（§5.4）。

#### 5.1.5 配置/文档自己承认是“待实现”

`models/configs/yolov11n_improved.yaml:10-13`：

```yaml
# Architecture improvements (待实现)
# - DyHead: 动态检测头（文献[18]）
# - GAM Attention: 全局注意力机制（文献[17]）
# - PConv: 部分卷积轻量化（文献[2][16]）
```

同文件 `:29-32`：

```yaml
# Advanced loss (待集成)
# - PIoU: 像素IoU损失（文献[17]）
# - WIoU: 加权IoU损失（文献[10]）
# - Inner-MPDIoU: 内部最小点距离IoU（文献[16]）
```

`models/configs/yolo11n_mask_custom.yaml` 确实是唯一带 GAM 的配置：

```yaml
L24:  - [-1, 1, GAMAttention, [256, 256]]
L59:  # === Detect (4个头) ===
L60:  - [[20, 23, 26, 29], 1, Detect, [nc]]
```

但它同时加了 P2 四头（`L39-42`），即使训练也无法把“GAM 的收益”与“P2 四头的收益”分开。

#### 5.1.6 导出脚本的 GAM 注册只服务于导出

`scripts/export_yolov11n_onnx.py:43-59` 会 `setattr(ultralytics.nn.tasks, "GAMAttention", ...)`，注释明确“Not required by artifacts/source/best.pt (plain YOLO11n backbone), but harmless and keeps this shim usable for the GAM variants under runs/”。这是**导出兼容**，不是训练挂载。

### 5.2 动态探针 A：实际训练配置（stock YOLO11n）的 1-batch/1-epoch

命令：

```powershell
& .\.venv\Scripts\python.exe scripts\audit_gam_wiou_probe.py --device 0
```

#### (A) 手工 1-batch `DetectionModel.loss + backward`

```text
[2] REAL stock YOLO11n 1-batch step (manual DetectionModel.loss + backward)
  criterion class     : v8DetectionLoss
  loss vector         : [2.7294, 9.8999, 2.7305]
  step wall time      : 3.394s (batch=1, imgsz=640)
  grad events         : [{'label': 'stock_step', 'grad_norm': 1614.5026176630508,
                          'nan': False, 'n_params': 255}]
  call counters       : {'v8_criterion_init': 1, 'v8_criterion_call': 1,
                         'bbox_loss_forward': 1}
  VERDICT             : GAM calls = 0, WIoU calls = 0, v8DetectionLoss calls = 1
```

#### (B) 真实 1-epoch Trainer（`model=yolo11n.pt`，train=val 的 4 张图）

```text
[3] REAL 1-epoch Trainer run (actual args.yaml model: yolo11n.pt)
  probe data         : .../runs/audit_trackA/probe_data.yaml  (train=val: the real train split is empty)
  trainer wall time   : 14.4s
  call counters       : {'v8_criterion_init': 2, 'v8_criterion_call': 2,
                         'bbox_loss_forward': 2}
```

- `v8=2`：1 次训练 forward/backward + 1 次训练结束后的 final val；
- `GAM=0`、`WIoU=0`：整条 Trainer 路径没有调用过这两个模块；
- criterion 类型：`v8DetectionLoss`；
- 其内部 `BboxLoss.forward` 硬编码 CIoU：

```text
ultralytics/utils/loss.py:117  BboxLoss.forward (hard-coded CIoU)
  131: iou = bbox_iou(pred_bboxes[fg_mask], target_bboxes[fg_mask], xywh=False, CIoU=True)
```

> **“WIoU 被默认 BboxLoss/CIoU 静默覆盖”这个判断成立**：默认路径根本不看 `models/losses/wiou.py`；它用的是 `v8DetectionLoss → BboxLoss → CIoU=True`。

### 5.3 动态探针 B：只把 GAM 配置真正构建起来

为了回答“如果 GAM 挂上了，前向/反向是否正常”，本次把 `GAMAttention` 注册进 `ultralytics.nn.tasks`，再构建 `models/configs/yolo11n_mask_custom.yaml`，跑 1 个 batch 的 forward/backward：

```text
[4] custom GAM YAML: 1-batch forward + backward, GAM gradients
  yaml                : yolo11n_mask_custom.yaml
  layers / params     : 31 / 4,306,444
  GAM params          : 1,639,360
  Detect levels       : 4  strides=[4.0, 8.0, 16.0, 32.0]
  GFLOPs @ 640       : 11.711
  criterion class     : v8DetectionLoss
  loss vector         : [1.274, 6.7453, 4.4362]
  step wall time      : 0.894s (batch=1)
  call counters       : {'gam_forward': 1, 'v8_criterion_call': 1,
                         'bbox_loss_forward': 1, 'gam_backward': 1}
  GAM output gradients: [0.6845139861106873]
  grad events         : [{'label': 'gam_step', 'grad_norm': 102.56139334268566,
                          'nan': False, 'n_params': 314}]
  VERDICT             : GAM forward/backward > 0, WIoU calls = 0,
                        criterion = v8DetectionLoss
```

结论：

- GAM **本身能跑**：forward=1、backward=1、GAM 输出梯度范数 0.6845（非零、无 NaN）、全模型梯度范数 102.56；
- 但 criterion 仍是 `v8DetectionLoss`，**WIoU=0**；
- 该 custom YAML **同时**引入了 P2 四头（`nl=4`、stride 4），所以它不能作为“只验证 GAM”的实验；
- 模型规模：4,306,444 参数 / 11.711 GFLOPs，相比 stock 的 2,590,425 / 6.443：
  - 参数 **+66.2%**；
  - GFLOPs **+81.7%**；
  - GAM 单模块 1,639,360 参数，占 38.1%。

### 5.4 动态探针 C：把 WIoU 强制挂上去

#### (A) stock 模型 + `criterion = WIoULoss()`

```text
  stock + WIoULoss   : TypeError: tuple indices must be integers or slices, not tuple
```

#### (B) 真正的 `CustomYOLOv11n` 类

```text
  CustomYOLOv11n     : built OK, criterion=WIoULoss
  CustomYOLOv11n.loss: TypeError: unhashable type: 'slice'
```

原因：

- `DetectionModel.loss` 调用 `self.criterion(preds, batch)`；
- `WIoULoss.forward` 期待 `pred_bboxes, true_bboxes` 两个形状为 `[N,4]` 的张量；
- 实际拿到的是 tuple/dict，`pred_bboxes[:, :2]` 立即 TypeError。

因此，**`models/yolov11n_custom.py` 的“WIoU 挂载”不仅没被使用，而且一用就崩**。这不是“效果不好”，是接口不兼容。

### 5.5 WIoU 数学审计：不是 WIoU v3

`models/losses/wiou.py` 的关键行：

```python
L51: beta = loss_iou.detach() / (loss_iou.detach().mean() + 1e-16)
L54: alpha = 1.9
L55: delta = 3.0
L56: r = beta / (delta * torch.pow(alpha, beta - delta))
L58: return (r * R_WIoU * loss_iou).mean()
```

动态审计：

```text
[6] WIoU v3 mathematics audit (numeric probe)
  constructor args    : (self, mon=False)
  module state_dict   : {}
  has iou_mean attr   : False
  has mon attr        : True -> False
    wiou.py:51: beta = loss_iou.detach() / (loss_iou.detach().mean() + 1e-16)
    wiou.py:54: alpha = 1.9
    wiou.py:55: delta = 3.0
    wiou.py:56: r = beta / (delta * torch.pow(alpha, beta - delta))
    wiou.py:58: return (r * R_WIoU * loss_iou).mean()

  hard batch (2 boxes): iou=[0.25, 0.426...] R=[1.0, 1.0336]
    beta=[1.1330, 0.8670] r=[1.2518, 1.1363] loss=[0.9389, 0.6740]
  same hard box + 51 easy boxes: beta_first2=[30.0246, 22.9754]
    r_first2=[2.9319e-07, 2.0698e-05]
  r for the hard box: batch(2 hard)=1.251821 -> batch(2 hard + 51 easy)=2.932e-07
```

#### 逐条判定

| 检查项 | 结果 | 说明 |
|---|---|---|
| `alpha=1.9, delta=3.0` | ✅ 与论文经验值一致 | 硬编码在 forward 内，不能从外部配置 |
| `beta` 是否 detach | ✅ 是 | `loss_iou.detach() / mean(detach())`，r 不带梯度 |
| 是否有 `iou_mean` 滑动均值 | ❌ **没有** | `hasattr=False`，`state_dict()` 为空，没有 buffer |
| 是否 `detach()` 了滑动均值 | ❌ **无对象可 detach** | 分母是当前 batch 的 `loss_iou.detach().mean()`，不是 EMA |
| 是否 batch 相关 | ❌ **强相关** | 同一个难框 r 从 1.251821 塌到 2.932e-07（batch 里加了 51 个易样本） |
| `mon` 单调性标志 | ❌ 未使用 | `self.mon` 只赋值，forward 不读 |
| `math` | ❌ 未使用 | 文件顶部 `import math` |
| 是否包含 cls/DFL | ❌ 只有 box | 作为 criterion 会丢掉分类/DFL，不能直接替代 `v8DetectionLoss` |
| `R_WIoU` 是否 detach | 未 detach（梯度流入 R） | 与论文 `L = R * L_IoU` 的形式一致；问题不在 R，而在 `iou_mean` 和接口 |

**数学定性**：这是一个“batch-normalized WIoU 变体”，不是论文的 WIoU v3（v3 的 β 应对**滑动平均** `iou_mean` 归一化）。batch 中易样本一多，难样本的聚焦系数会被压到接近 0；训练动态会随 batch 组成剧烈变化。即使修好接口，也不能直接拿它当 v3 对外宣称。

### 5.6 GAM 模块审计

```text
[7] GAM module audit (standalone)
  GAM(64,64) params   : 102,640
  output shape        : (1, 64, 16, 16)
  input grad norm     : 2.349007e-03  finite=True
  c1!=c2             : RuntimeError: The size of tensor a (64) must match the size of tensor b (32)
                       at non-singleton dimension 1
  => GAM requires input channels == c1 and c2 == c1; it cannot change width.
```

- GAM 模块本身实现可运行，梯度有限；
- **它不能改变通道数**：`c1` 必须等于输入通道，`c2` 必须等于 `c1`；
- 这也解释了为什么 `yolo11n_mask_custom.yaml` 在 n 尺度（P5 实际 256 通道）能跑：`[256,256]` 正好匹配；若换成 s/m/l 尺度，P5 通道变为 512/1024，`[256,256]` 就会崩；
- GAM 放在 P5 的代价：1,639,360 参数（+63.3% 于 stock），GFLOPs 6.443→7.754（+20.4%，单独 GAM、无 P2）；若同时加 P2，则 +66.2% 参数 / +81.7% GFLOPs。

### 5.7 挂载链路结论

| 问题 | 答案 |
|---|---|
| GAM 是否曾进入真实训练？ | **没有**。所有可核验 `runs/` 的 `args.yaml` 都是 `model: yolo11n.pt`；1-batch/1-epoch 探针 GAM forward=0 |
| WIoU 是否曾进入真实训练？ | **没有**。criterion 实际是 `v8DetectionLoss`；`BboxLoss` 硬编码 CIoU；WIoU forward=0 |
| 实际“改进”是什么？ | 只改了 `box`/`dfl` 权重、数据增强、batch/seed/optimizer 等训练超参；没有改结构/损失 |
| GAM 代码能跑吗？ | 能（若手动注册 + custom YAML），但会同时引入 P2 四头，且从未在 `runs/` 中出现 |
| WIoU 代码能跑吗？ | **不能**。接口不兼容，强制挂载直接 TypeError |
| WIoU 数学是 v3 吗？ | **不是**。没有 `iou_mean`，β 用 batch 均值；`mon` 未使用 |

> 因此，原方案中“GAM + WIoU 改进”的算法贡献，在当前仓库里**没有训练证据**；`0.850/0.539` 只能归因于 stock YOLO11n + 训练超参/数据，而不是 GAM/WIoU。

---

## 6. 四组消融实验方案（暂不启动长训练）

### 6.1 设计原则

1. **只变 GAM / WIoU 两个因子**：数据划分、seed、超参、增强、batch、epochs 全部一致；
2. **不使用仓库里坏掉的 custom YAML**：`yolo11n_mask_custom.yaml` 同时加 P2 四头，不能隔离 GAM；本方案用 stock 3 头 YOLO11n + 单个 GAM（默认 P5，可切 P3/P4）；
3. **WIoU 用可运行的 `v8DetectionLoss` 子类**：保留原生 cls/DFL，只替换 box IoU 项；`iou_mean` 用 buffer + momentum，`beta` 全 detach，避免梯度流入聚焦系数；
4. **默认 dry-run**：`scripts/run_trackA_ablations.py` 只有显式 `--execute` 才长训练；默认只做模型构建 + 1 step + 算力报告；
5. **不伪造数据**：训练集为空时脚本直接 `[BLOCKED]` 退出 2。

### 6.2 四组定义

| 组 | 模型 | 注意力 | Box loss | 目的 |
|---|---|---|---|---|
| `Exp0_Baseline` | YOLO11n（3 头，P3/P4/P5） | 无 | CIoU（原生 `v8DetectionLoss`） | 基线 |
| `Exp1_WIoU` | YOLO11n（3 头） | 无 | WIoU v3（本脚本子类） | 单独验证损失 |
| `Exp2_GAM` | YOLO11n + GAM(P5) | GAM | CIoU | 单独验证注意力 |
| `Exp3_GAM_WIoU` | YOLO11n + GAM(P5) | GAM | WIoU v3 | 联合验证 |

GAM 位置说明：

- 默认 `--gam-at p5`：匹配仓库“GAM 放在 backbone 末端 P5”的原意；
- 也可 `--gam-at p3|p4`：P3 约 0.1M 参数、P4 约 0.4M、P5 约 1.64M；如果方案强调“轻量化”，应先做 P3/P4 的预算对比，而不是直接 P5；
- 无论选哪个位置，**四组必须使用同一位置**（Exp2/Exp3 一致），否则不是消融。

### 6.3 脚本与命令

脚本：[`scripts/run_trackA_ablations.py`](../../scripts/run_trackA_ablations.py)

#### (1) 安全 dry-run（不训练）

```powershell
& .\.venv\Scripts\python.exe scripts\run_trackA_ablations.py `
  --exp all --dry-run --device 0 --dry-batch 2
```

#### (2) GPU 步时 benchmark（不训练）

```powershell
& .\.venv\Scripts\python.exe scripts\run_trackA_ablations.py `
  --exp all --benchmark --device 0 --bench-batch 8 --bench-steps 10 --warmup 3
```

#### (3) 单组正式训练

```powershell
& .\.venv\Scripts\python.exe scripts\run_trackA_ablations.py `
  --exp 0 --execute --epochs 100 --batch 8 --device 0 --workers 4
```

#### (4) 四组顺序训练

```powershell
& .\.venv\Scripts\python.exe scripts\run_trackA_ablations.py `
  --exp all --execute --epochs 100 --batch 8 --device 0 --workers 4
```

#### (5) 严格 from-scratch（去掉预训练迁移不对称）

```powershell
& .\.venv\Scripts\python.exe scripts\run_trackA_ablations.py `
  --exp all --execute --epochs 100 --batch 8 --scratch
```

#### (6) ONNX 端侧代价

```powershell
& .\.venv\Scripts\python.exe scripts\audit_gam_onnx_cost.py
```

### 6.4 固定超参（四组完全一致）

```text
data        : data/mask_detection_combined.yaml
imgsz       : 640
epochs      : 100（默认；最终实验可改 200，四组必须一致）
batch       : 8（4GB 显存安全值；若显存允许可统一改 16）
nbs         : 64
optimizer   : SGD
lr0 / lrf   : 0.01 / 0.01
momentum    : 0.937
weight_decay: 0.0005
warmup      : 3.0 epochs
cos_lr      : True
close_mosaic: 15
patience    : 100
box/cls/dfl : 7.5 / 0.5 / 1.5
amp         : True
seed        : 42
deterministic: True
workers     : 4
```

> WIoU 实现的 `iou_mean` 是 criterion 内的 buffer，不是模型参数。Ultralytics 保存 checkpoint 时会剥离 criterion，因此**中断 resume 会重置滑动均值**。正式实验应一次跑完，或把 `iou_mean` 注册进模型 buffer 再保存；本阶段只给方案，不启动长训练，故未改 Ultralytics 的 checkpoint 逻辑。

#### 预训练迁移的公平性警告- 四组默认都从 `yolo11n.pt` 加载；
- `Exp0/Exp1` 传 448/499 个 key；
- `Exp2/Exp3` 因为插入 GAM 导致后续层索引整体 +1，按名字匹配只传 378/515 个 key；
- 这意味着 GAM 组的 Detect 头/部分层可能是随机初始化，**对 GAM 不公平**；
- 严格做法：加 `--scratch`，四组全部从零训练；或实现“按 shape 匹配、忽略层索引”的权重迁移。报告建议至少做一次 `--scratch` 的 100 轮对照，再决定最终用哪套。

### 6.5 数据前置条件（当前阻塞）

```text
data/combined_dataset/images/train : 0
data/combined_dataset/labels/train : 0
```

执行 `--execute` 的真实输出：

```text
[BLOCKED] data/combined_dataset train split is empty.
  images=0, labels=0
  The 200-epoch run's labels.jpg shows 7,817 R / 3,169 W / 2,309 N instances,
  but only 4 val images remain in this checkout. Restore the train split
  (images + labels) before launching any long ablation. Refusing to fabricate data.
EXIT=2
```

因此，**当前不能启动任何长训练**；必须先恢复 `data/combined_dataset/images/train` 与 `labels/train`（约 13,295 个实例，按 `labels.jpg` 的 7817/3169/2309 分布）。在恢复数据之前，任何“4 组消融已跑完”的说法都是不真实的。

### 6.6 算力评估（本机实测 + 历史外推）

GPU：RTX 3050 Laptop 4GB / CUDA 11.8 / torch 2.1.2+cu118 / AMP。

benchmark 原始输出（batch=8，640，synthetic batch，3 warmup + 10 timed）：

```text
[Exp0_Baseline] params=2,590,425 GFLOPs=6.443 batch=8 median=120.3 ms/step (66.5 img/s)
[Exp1_WIoU]     params=2,590,425 GFLOPs=6.443 batch=8 median=123.8 ms/step (64.6 img/s)
[Exp2_GAM]      params=4,229,785 GFLOPs=7.754 batch=8 median=123.7 ms/step (64.7 img/s)
[Exp3_GAM_WIoU] params=4,229,785 GFLOPs=7.754 batch=8 median=126.2 ms/step (63.4 img/s)
```

外推（以历史 stock 200 轮、batch=16 的 77.53 s/epoch 为基准，按 `16/batch × 步时比` 缩放）：

| 组 | 参数 | GFLOPs | ms/step (b8) | 相对步时 | 估计 s/epoch | 4×100 轮 | 4×200 轮 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Exp0_Baseline | 2,590,425 | 6.443 | 120.3 | 1.00× | ~155 | **~17.2 h** | **~34.5 h** |
| Exp1_WIoU | 2,590,425 | 6.443 | 123.8 | 1.03× | ~160 | **~17.7 h** | **~35.4 h** |
| Exp2_GAM | 4,229,785 | 7.754 | 123.7 | 1.03× | ~159 | **~17.7 h** | **~35.4 h** |
| Exp3_GAM_WIoU | 4,229,785 | 7.754 | 126.2 | 1.05× | ~163 | **~18.1 h** | **~36.1 h** |

说明：

- 历史 stock 单次 200 轮：15506.6 s = 4.31 h（batch=16）；batch=8 步数翻倍，约 8.6 h/次；
- 上表是**GPU 计算外推**，不含 dataloader/增强的额外开销，属于下界；真实 epoch 时间可能更高；
- 若显存允许统一 batch=16，四组总时长约减半（4×100 约 8.6–9.1 h，4×200 约 17.2–18.1 h）；但 GAM 组在 4GB 上 batch=16 是否 OOM 需先跑一次 `--bench-batch 16` 验证；
- 这不是“跑完的耗时”，是**方案预估**；本阶段没有启动长训练。

### 6.7 ONNX 端侧代价（Exp0 vs Exp2）

命令：

```powershell
& .\.venv\Scripts\python.exe scripts\audit_gam_onnx_cost.py
```

结果：

```text
[export] Exp0_Baseline -> .../Exp0_Baseline.onnx  (10.11 MiB)
[ort-cpu] Exp0_Baseline: median=75.7 ms  mean=78.7 ms  p90=83.5 ms  size=10.11 MiB
[export] Exp2_GAM -> .../Exp2_GAM.onnx  (16.37 MiB)
[ort-cpu] Exp2_GAM: median=79.7 ms  mean=81.2 ms  p90=89.8 ms  size=16.37 MiB

-- GAM overhead --
  size : 10.11 -> 16.37 MiB (+61.9%)
  ORT CPU latency : 75.7 -> 79.7 ms (+5.2%)
```

说明：

- 这是 **ONNX Runtime CPU EP** 的结果，不是浏览器 WASM/手机端；目标部署是 ORT Web，必须在 `edge-web` 里重新测；
- GAM(P5) 让 ONNX 体积 +61.9%，但桌面 CPU 延迟只 +5.2%——说明它主要是**参数/内存**代价，而不是纯 FLOPs 代价；
- 对 4GB 端侧/浏览器缓存来说，16.37 MiB 的 FP32 模型是否可接受，需要结合 Phase 2/5 的量化预算重新评估。

### 6.8 执行顺序与验收标准

建议顺序：

1. **先修数据**：按 §7.3 重建标签和划分，确保 train/val 都有 3 类、无泄漏；
2. 跑 `Exp0_Baseline` 100 轮，确认能复现一个可信的基线（不看 0.850，先看 per-class AP/CM 是否合理）；
3. 跑 `Exp1_WIoU`、`Exp2_GAM`、`Exp3_GAM_WIoU` 各 100 轮；
4. 每组用**同一份** val 做 per-class AP + 混淆矩阵 + 可视化，不用单一总体 mAP；
5. 对 Exp2/Exp3 导出 ONNX，在 `edge-web` 里测 WASM/手机延迟；
6. 最后再决定是否加长到 200 轮；四组必须同轮数。

验收标准（建议写进报告）：

- 每组都有 `results.csv`、`args.yaml`、`best.pt`、`confusion_matrix.png`、per-class AP 表；
- 固定 seed=42，记录 CUDA/cuDNN/驱动版本；
- 报告 `mAP50`、`mAP50-95`、每类 P/R/AP、混淆矩阵；
- 报告 ONNX 体积与目标端延迟；
- 任何“提升”必须同时给出 3 个 seed 或至少 1 次重复，避免单次噪声。

---

## 7. 结论与整改建议

### 7.1 可以写进报告的结论（有证据）

1. `artifacts/source/best.pt` 是原生 3 尺度 YOLO11n（2,590,425 参数 / 6.443 GFLOPs），**不含 GAM、不含 P2、不含自定义 Attention**。
2. 该 checkpoint 的内嵌训练历史是 **185 轮早停，峰值 mAP50=0.72064 / mAP50-95=0.46353 @85**；它不是仓库 200 轮 CSV（0.8519/0.54341）的同一次运行。
3. 当前 `data/combined_dataset` 训练集为空，val 只剩 4 张图/8 个 GT，且 8 个 GT 全为 R_mask；在该 val 上 P=0.993585、R=1.0、mAP50=0.995、mAP50-95=0.626703，**不能代表三分类真实性能**。
4. `sample.jpg` 的 5 张裸脸 GT 全为 R_mask；模型判 4 R + 1 N（4 张成年人脸中 3 R + 1 N）。根因是 **m1 沿用的 2 类语义（no_mask=0/mask=1）被原样并入 3 类命名（R/W/N）**，`no_mask→R_mask`、`mask→W_mask` 语义反转。
5. 在可核验的 `runs/` 记录中，GAM/WIoU **从未进入训练**；实际 criterion 是 `v8DetectionLoss`，`BboxLoss` 硬编码 `CIoU=True`。
6. 把 WIoU 强制挂到 `DetectionModel` 上会 **TypeError**；`models/losses/wiou.py` 没有 `iou_mean`，不是 WIoU v3，且 batch 组成会把难样本 r 从 1.251821 压到 2.932e-07。

### 7.2 不能写进报告的结论（当前无证据/被证伪）

1. ❌ “`best.pt` 的 mAP50=0.850 / mAP50-95=0.539” —— 这是 200 轮 CSV 的末轮，不是 checkpoint 内嵌历史。
2. ❌ “GAM 提升了 mAP” / “WIoU 提升了 mAP” —— 没有任何一次训练调用过它们。
3. ❌ “R_mask P=0.97 / R=0.96” —— 仓库里找不到对应的 per-class 评测产物；当前 4 图 val 只有 R 类 8 个 GT，P=0.994/R=1.0，不能支撑 0.97/0.96。
4. ❌ “GAM 是轻量化改进” —— GAM(P5) 单模块 1.64M 参数，+63.3% 参数；加 P2 后 +66.2% 参数 / +81.7% GFLOPs；ONNX +61.9% 体积。
5. ❌ “WIoU 已经集成” —— 代码存在但不可调用；`CustomYOLOv11n` 未被任何训练脚本使用。

### 7.3 整改清单（按优先级）

#### P0：标签与数据

1. **重建 class_id 映射**，并加自动校验：
   - m1/m3（2 类）：`no_mask → 2 (N_mask)`，`mask → 0 (R_mask)`；如果 m3 本身是 3 类，则单独审计，不要假定；
   - m4（3 类）：`with_mask → 0`，`mask_weared_incorrect → 1`，`without_mask → 2`；
   - 合并后校验每个 label 的 id ∈ [0, nc-1]，并统计每类实例数/图像数。
2. **重新划分 train/val/test**：分层抽样，确保 val 含 3 类；检查同一原图/mosaic 是否跨 split 泄漏。
3. **人工抽检 50–100 张**每类样本，特别是 m1 的裸脸/口罩脸，确认语义没有反转。
4. 在数据修复前，**不要引用任何 0.850/0.995 指标**。

#### P1：模型 provenance

5. 明确 `artifacts/source/best.pt` 到底来自哪次运行：用训练日志、`results.csv`、checkpoint 内嵌 `train_results` 三方对齐；如果不一致，重新导出/重新训练，并在 `artifacts/source/README.md` 写清楚。
6. 若保留 200 轮 CSV 的权重，重新保存时不要剥离 `train_results`；若保留 185 轮权重，README 改回 0.7206/0.4635。
7. 修复/删除损坏的 `weights/backup_20260123_142652/best.pt`（首字节 `IUentry_`，不可读）。

#### P2：GAM / WIoU

8. GAM：决定放在 P3/P4/P5，是否保留 P2；**一次只改一个变量**。如果方案主张“轻量”，优先 P3/P4，并给出参数量/ONNX 体积/端侧延迟。
9. WIoU：用本报告的 `WIoUDetectionLoss`（保留 cls/DFL、`iou_mean` buffer、beta detach）替换，或删除“WIoU 已集成”的表述；不要直接用 `models/losses/wiou.py`。
10. 四组消融按 §6 执行；如果预训练迁移不对称无法接受，用 `--scratch` 四组同条件重跑。

#### P3：文档

11. README:244-246 增加“指标来源：200 轮 CSV 末轮，不是 `artifacts/source/best.pt` 的内嵌历史”；或直接改成 checkpoint 的 0.7206/0.4635。
12. `artifacts/source/README.md` 增加“checkpoint epoch=-1、无 optimizer/ema；内嵌历史 185 轮”说明。
13. 在报告附录保留本报告的原始日志/命令，确保可复现。

---

## 附录 A：证据索引（文件:行号）

| 结论 | 证据 |
|---|---|
| 权重是 stock YOLO11n | `artifacts/source/best.pt` 的 `model.yaml.yaml_file = yolo11n.yaml`；`assets/audit_model_truth.log` §[2] |
| 无 GAM/自定义 Attention/P2 | `assets/audit_model_truth.log` §[5]：`GAM present=False`、`P2 stride==4=False`、`nl=3` |
| checkpoint 185 轮 / 0.72064 | `assets/audit_model_truth.log` §[7]；`assets/model_truth.json` |
| 200 轮 CSV 0.8519/0.54341 | `runs/yolov11_mask_detection/custom_v2_accum/results.csv`；本次 pandas 统计 |
| README 引用 0.850/0.539 | `README.md:244-246` |
| 当前 val 4 图/8 GT 全 0 | `assets/audit_val_truth.log` §[1]；`data/combined_dataset/labels/val/*.txt` |
| val 指标 0.995/0.627 | `assets/audit_val_truth.log` §[2] |
| sample.jpg = val 1014 | `assets/audit_val_truth.log` §[3]；SHA256 相同 |
| sample 预测 4 R + 1 N | `assets/audit_val_truth.log` §[3]；`assets/sample_pred.jpg` |
| m1 2 类映射 no_mask=0 | `data/prepare_dataset.py:36-39`；`data/simple_dataset_prep.py:27-30` |
| m1/m3 标签原样复制 | `data/merge_datasets.py:104-108` |
| m4 3 类映射 | `data/merge_datasets.py:126-130` |
| 最终 names R/W/N | `data/mask_detection_combined.yaml:11-14` |
| 实际训练 criterion 是 v8DetectionLoss | `ultralytics/nn/tasks.py:321-333,510-512`（8.4.14） |
| BboxLoss 硬编码 CIoU | `ultralytics/utils/loss.py:131` |
| CustomYOLOv11n 设置 WIoULoss | `models/yolov11n_custom.py:20` |
| 两个 args.yaml 都是 yolo11n.pt | `runs/yolov11_mask_detection/custom_v2_accum/args.yaml:3`；`runs/detect/runs/yolov11_mask_detection/thesis_custom_wiou/args.yaml:3` |
| WIoU 没有 iou_mean | `models/losses/wiou.py:51`；`assets/audit_gam_wiou_probe.log` §[6] |
| GAM 不能改通道 | `models/modules/attention.py:40-66`；`assets/audit_gam_wiou_probe.log` §[7] |
| 消融 dry-run | `assets/ablation_dryrun.log`；`runs/trackA_ablation/trackA_dryrun.json` |
| 消融 benchmark | `assets/ablation_benchmark.log`；`runs/trackA_ablation/trackA_benchmark.json` |
| ONNX 代价 | `assets/gam_onnx_cost.log`；`runs/trackA_ablation/onnx/gam_onnx_cost.json` |

## 附录 B：复现命令（本次实际执行）

```powershell
# 0) 环境
& .\.venv\Scripts\python.exe -c "import torch,ultralytics; print(torch.__version__, ultralytics.__version__, torch.cuda.is_available())"

# 1) 权重真身
& .\.venv\Scripts\python.exe scripts\audit_model_truth.py `
  --json-out docs\audit\assets\model_truth.json

# 2) 真实 val + 标签审计 + sample.jpg
& .\.venv\Scripts\python.exe scripts\audit_val_truth.py --device 0 --batch 4

# 3) GAM/WIoU 动态探针
& .\.venv\Scripts\python.exe scripts\audit_gam_wiou_probe.py --device 0

# 4) 四组消融 dry-run / benchmark
& .\.venv\Scripts\python.exe scripts\run_trackA_ablations.py --exp all --dry-run --device 0 --dry-batch 2
& .\.venv\Scripts\python.exe scripts\run_trackA_ablations.py --exp all --benchmark --device 0 --bench-batch 8 --bench-steps 10 --warmup 3

# 5) ONNX 体积/延迟
& .\.venv\Scripts\python.exe scripts\audit_gam_onnx_cost.py

# 6) 训练集为空时确认阻塞（不会训练）
& .\.venv\Scripts\python.exe scripts\run_trackA_ablations.py --exp 0 --execute --epochs 1 --device 0
```

## 附录 C：本次新增/修改文件清单

新增（未修改 `models/` 与现有训练脚本）：

```text
scripts/audit_model_truth.py
scripts/audit_val_truth.py
scripts/audit_gam_wiou_probe.py
scripts/run_trackA_ablations.py
scripts/audit_gam_onnx_cost.py
docs/audit/trackA_algorithm_truth_report.md
docs/audit/assets/audit_model_truth.log
docs/audit/assets/audit_val_truth.log
docs/audit/assets/audit_gam_wiou_probe.log
docs/audit/assets/ablation_dryrun.log
docs/audit/assets/ablation_benchmark.log
docs/audit/assets/gam_onnx_cost.log
docs/audit/assets/model_truth.json
docs/audit/assets/sample_pred.jpg
docs/audit/assets/confusion_matrix_4img.png
docs/audit/assets/confusion_matrix_fullval_1epoch.png
docs/audit/assets/train_labels_1epoch.jpg
docs/audit/assets/fullval_labels_1epoch.jpg
docs/audit/assets/val4_labels.jpg
docs/audit/assets/val4_pred.jpg
runs/audit_trackA/...
runs/trackA_ablation/...
```

> 最后再强调一次：本报告没有改动 `models/`，没有改动任何现有训练脚本，也没有为了让指标好看而改数据/标签。所有数字都来自上述原始终端输出；唯一“修”的是 WIoU 的**提案实现**（在 `scripts/run_trackA_ablations.py` 内，仅用于未来消融，不是对 `models/losses/wiou.py` 的修改）。
