# archive/phase1_deprecated — Phase 1 归档清单

本目录保存 **已确认失效、不再参与运行** 的代码，仅作历史留档与论文溯源之用。
归档不等于删除：目录结构保持原仓库相对路径，便于随时 `git mv` 回滚。

归档日期：2026-11-23（Phase 1：Source 源头止血）

## 清单

| 原路径 | 归档后路径 | 归档原因 |
| --- | --- | --- |
| `backend/app_onnx_fastapi.py` | `archive/phase1_deprecated/backend/app_onnx_fastapi.py` | 依赖的 `backend/utils/onnx_loader.py` 硬编码了不存在的模型路径 `runs/yolov11_mask_custom_test/custom/weights/best.onnx`，fallback 的 `yolo11n.onnx` 也不存在 → 进程启动后 `session=None`，只能返回 `{"status":"error"}`；且其 JSON 契约（`bbox` 为 `[cx,cy,w,h]`、字段 `score`、坐标未还原、无 `image_shape`）与小程序端 `Web/pages/realtime/realtime.js` 约定的 `xyxy`/`confidence`/`image_shape` 完全不兼容。 |
| `backend/utils/onnx_loader.py` | `archive/phase1_deprecated/backend/utils/onnx_loader.py` | 全仓库唯一调用方是 `backend/app_onnx_fastapi.py`（已归档，`grep -r "onnx_loader"` 仅此一处）。它实现的是第二套单例加载器，与在用的 `backend/utils/model_loader.py` 职责重复，且模型路径与协议均已失效。 |
| `deployment/docker/Dockerfile` | `archive/phase1_deprecated/deployment/docker/Dockerfile` | 无法构建：① `apt-get install libgl1-mesa-glx` 在 `python:3.9-slim`（Debian bookworm）已被移除，包名应为 `libgl1`；② `RUN chmod +x deployment/scripts/start.sh`，而根 `.dockerignore` 明确排除 `deployment/`，构建上下文中不存在该路径；③ `HEALTHCHECK` 调用 `curl`，但镜像只安装了 `wget`。 |
| `deployment/docker/docker-compose.yml` | `archive/phase1_deprecated/deployment/docker/docker-compose.yml` | 与上述 Dockerfile 配套；且把 `../../models/weights` 挂到 `/app/models/weights`，而 `backend/utils/model_loader.py:49` 实际读取 `<project>/weights`（容器内 `/app/weights`）→ 权重永远找不到，会退回 `yolo11n.pt`。 |
| `deployment/docker/`（空目录） | 已移除 | 内容全部归档后为空目录。 |

## 未归档但已登记

| 文件 | 状态 |
| --- | --- |
| `backend/utils/image_utils.py` | 当前 **0 处 import**（`grep -r "image_utils" --include=*.py` 无结果）。Phase 1 **刻意保留不动**，供 Phase 2 对比 `Stretch vs Letterbox` 预处理使用。 |
| `deployment/scripts/start.sh` | 仅被已归档的 `deployment/docker/Dockerfile` 引用，当前无调用方；按 Phase 1 边界未移动，留待后续清理。 |
| `models/weights/best.pt` | **文件已损坏**（非 zip/pickle 结构，首字节 `49 55 65 6e 74 72 79 5f 74 ...`，`torch.load` 抛 `ValueError: could not convert string to int`）。未被任何代码引用，当前仅登记，未删除。 |
| `scripts/export_yolov11n_onnx.py` | 其 `model_path` 指向 `runs/yolov11_mask_detection/custom_v2_accum/weights/best.pt`，该 `weights/` 目录已不存在；且脚本声明 `opset=12`，而仓库所有有效 `.onnx` 均为 opset 17。属于 Phase 2 待重构项。 |
| `deployment/README.md` | 已同步移除 `docker/` 子树说明，并指向根目录 `Dockerfile`。 |

## 恢复方式

```bash
git mv archive/phase1_deprecated/backend/app_onnx_fastapi.py backend/app_onnx_fastapi.py
git mv archive/phase1_deprecated/backend/utils/onnx_loader.py backend/utils/onnx_loader.py
git mv archive/phase1_deprecated/deployment/docker deployment/docker
```

> ⚠️ 恢复前请先修复上文列出的模型路径、JSON 契约、基础镜像包名与 `.dockerignore` 问题，否则恢复即故障。
