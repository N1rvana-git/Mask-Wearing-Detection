# 全仓 P0/P1 确定性修雷（Track C-Fix）与地狱级混沌压测（Track B）报告

> 执行时间：2026-11-24（Asia/Shanghai）
> 环境：Windows / Node v24.14.0 / Chrome 157.0.0.0 / Python 3.11.8 / torch 2.1.2+cu118 / ultralytics 8.4.14 / onnxruntime 1.24.1 / FastAPI 0.128.0
> 冻结边界：`artifacts/edge/*.onnx`、`artifacts/golden/sample.jpg`、`artifacts/golden/expected.json` **未修改**。Phase 3 黄金对账仍为 **WebGPU 0.300 px / WASM 0.338 px（4/4，classMismatch=0）**。
> 原始证据目录：[docs/audit/assets/hell_chaos/](assets/hell_chaos/)

## 0. 执行摘要

| 项目 | 结果 | 证据 |
|---|---|---|
| P0/P1 修复 | 6 个指定区域全部闭环，另修 3 个压测中新发现的确定性缺陷 | 本报告 §1 |
| edge-web 单测 | **9 files / 71 tests passed** | [edge-web-vitest.log](assets/hell_chaos/edge-web-vitest.log) |
| 小程序 + 背压 | **11/11 passed**，含 1,000 次随机 Fuzz | [mini-program-tests.log](assets/hell_chaos/mini-program-tests.log) |
| 后端单测 | **16/16 passed** | [backend-pytest.log](assets/hell_chaos/backend-pytest.log) |
| TypeScript | `tsc --noEmit` exit 0 | [tsc.log](assets/hell_chaos/tsc.log) |
| 生产构建 + 静态冒烟 | **21/21 PASS**，22 files / 73.98 MiB | [verify-prod.log](assets/hell_chaos/verify-prod.log) |
| Phase 3 黄金对账 | **3/3 combos ok**，WASM 0.338 px，WebGPU 0.300 px | [phase3-harness.log](assets/hell_chaos/phase3-harness.log) |
| Phase 4 E2E | **32/32 PASS**，WebGPU 0.300 px / WASM 0.338 px | [phase4-e2e.log](assets/hell_chaos/phase4-e2e.log) |
| 混沌关卡 1–5 | **5/5 PASS，60/60 checks** | [levels1-5.json](assets/hell_chaos/levels1-5.json) |
| 混沌关卡 6 | **9/9 PASS** | [level6.json](assets/hell_chaos/level6.json) |
| Track A WIoU 探针 | 真实 `model.train()` 1 epoch，`wiou_calls=1`，PASS | [trackA-probe.log](assets/hell_chaos/trackA-probe.log) |

---

## 1. P0/P1 确定性修复清单（精确到文件:行号）

### 1.1 `edge-web/src/engine/MaskDetectorEngine.ts`

| 编号 | 位置 | 缺陷 | 修复 | 回归证据 |
|---|---|---|---|---|
| E1 | `MaskDetectorEngine.ts:47-62` | `loadOrtRuntime()` 把 rejected promise 永久缓存，单次 chunk 失败后整页砖化 | 失败时仅清空自己那次 attempt，下一次 init 可重试 | `engineLifecycle.test.ts` “clears a rejected runtime promise…” |
| E2 | `MaskDetectorEngine.ts:209-213, 245-263` | `init()` 可并发重入，可能创建两个 session | 增加 `initializing` 锁；实际初始化拆到 `initializeInternal()`；失败统一 `releaseSession()` | “rejects a concurrent init…”、“releases the session when warmup throws…” |
| E3 | `MaskDetectorEngine.ts:276-421` | 下载/编译/预热期间 dispose 无感知，会发布半成品 session | `EngineInitOptions.signal` 透传给 `loadModelWithCache()`；每个 `await` 后 `throwIfInterrupted()`；dispose/abort 立刻抛中断并释放半成品 | “aborts after an in-flight dispose instead of publishing a zombie session” |
| E4 | `MaskDetectorEngine.ts:486-490, 588-626` | `dispose()` 未等待在途推理；`session.release()` 抛错会卡死状态 | 追踪 `activeRunPromise`；先置 `session=null; activeBackend=null; disposed=true`，再等推理、最后 release；release 异常只 warn；`disposePromise` 单例 | “detaches state first…”、“does not wedge when session.release() throws” |

### 1.2 `edge-web/src/worker/inference.worker.ts`

| 编号 | 位置 | 缺陷 | 修复 | 回归证据 |
|---|---|---|---|---|
| W1 | `inference.worker.ts:74-79, 190-262` | `initRoute()` 的下载不可取消；dispose 后 init 仍可能复活 | `initAbortController` + `initPromise`；dispose 时 `abort()`，并先 `await initPromise` 再 `releaseEngine()`；initRoute 返回后、initAuto 降级前、`ready=true` 前三处检查 `disposed` | 关卡 1/2/5 |
| W2 | `inference.worker.ts:124-134, 380-395` | 重复 `close()` 异常可中断帧循环；`disposed`/`!ready` 分支漏记 `droppedPosted` | `closeBitmap()` 捕获重复 close 并始终计数；两处分支补 `messageAudit.droppedPosted += 1` | 关卡 3 的 `messageAudit` 对账 |
| W3 | `inference.worker.ts:439-477` | `finishCurrent()` 之后若异常，下一帧可能泄漏 | 把 `finishCurrent()` 放进独立 try；异常时清空 next 并上报；processFrame 的 finally 仍独占 bitmap close，避免双计数 | 关卡 1/3 的 `closedBitmaps === framesSent` |
| W4 | `inference.worker.ts:306-340` | 下载进度按精确 percent 去重，`Content-Length` 缺失时永不更新 | 5% 分桶（`Math.floor(percent/5)*5`）；无长度时按 256 KiB 字节桶上报 | 代码审查 + 关卡日志 |
| W5 | `inference.worker.ts:542-580, 594-602` | dispose 无单例，二次 dispose 可能重复 close | `abort() → queue.close() → await initPromise → await currentPump → releaseEngine()`；dispatcher 记录 `initPromise` | 关卡 1/2/5 |

### 1.3 `edge-web/src/app/engineClient.ts`

| 编号 | 位置 | 缺陷 | 修复 | 回归证据 |
|---|---|---|---|---|
| C1 | `engineClient.ts:120-144` | `initialize()` 重入会覆盖 `initSettler`/`initTimer`，旧 Promise 永久悬挂 | `initPromise` 单例；并发调用返回**同一个** Promise；ready/error/dispose 时清理 | “posts init once and returns the exact same promise” |
| C2 | `engineClient.ts:53, 245-313` | dispose 可重入且默认 20 s，Worker 崩溃时傻等 | `disposePromise` 单例；默认 **3,000 ms**；`finally` 清 timer；`workerErrored` 时直接 terminate | “shared 3 s-bounded teardown”、“crashed worker terminates immediately” |
| C3 | `engineClient.ts:331-411` | 收到 `dropped` 或可关联的非致命 `frame N:` error 时，waiter 仍等 180 s | 新增 `rejectResultWaiter()`；`dropped` 立刻按 frameId reject；`frame <id>:` 正则关联；唯一 waiter 作为保守 fallback | “rejects a frame waiter immediately on a dropped message”、“rejects the matching waiter on a non-fatal frame error” |

### 1.4 `edge-web/src/app/main.ts` & `edge-web/src/engine/modelCache.ts`

| 编号 | 位置 | 缺陷 | 修复 | 回归证据 |
|---|---|---|---|---|
| M1 | `main.ts:247-313, 579-690` | stop 窗口期 busy 未置位，重复点击/停止期 start 会锁死按钮 | `stopPromise` 单例 + `runStopDetection()` 入口立刻 `busy=true`，`finally` 复位 | 关卡 1 的 25 轮 + final buttons |
| M2 | `main.ts:540-557` | 生产路径 `await sleep(400)`；静态图 30 Hz 空转 | 删除生产 sleep；`image-file` 源只推 1 帧 | 生产静态冒烟 1 sent / 1 closed |
| M3 | `main.ts:301-313, 429-488, 1074-1132` | 运行期可切输入源；pagehide 后按钮保持 disabled；init 中 stop 无效 | 运行期禁用源按钮；`pagehide` 复位 UI；`startEpoch` + `pendingStart` 让 stop 真正取消 init；`pageshow`/`visibilitychange` 恢复 | 关卡 1、关卡 4 |
| M4 | `main.ts:1193-1195` | `window.__PHASE4__` 在生产泄露 | 仅在 `import.meta.env.DEV || ?e2e=1` 时暴露；E2E/smoke 脚本补 `?e2e=1` | `run-phase4-e2e.mjs`、`run-static-smoke.mjs` |
| M5 | `main.ts:867-966` | 缺少任意分辨率/畸形帧的可重复注入路径 | E2E-only `runFrameBatch()`：真实 canvas → `createImageBitmap` → Worker → 逐帧等待 result | 关卡 3 |
| M6 | `sources.ts:323-407, main.ts:379-387, 1124-1132` | 长跑使用合成火柴人，不是真实人脸；后台节流会在唤醒后堆积 | 新增 `FaceStreamSource`（真实 `sample.jpg` 平移/缩放 30 Hz）；隐藏时暂停 capture，可见时重启 | 关卡 4 |
| M7 | `modelCache.ts:191-225` | `cache.put()` 失败仍返回 `cached: true`；未验字节可能写缓存 | `storedInCache` 仅在 put 成功后置 true；`verifySha256 && digest===null` 时禁止写 Cache API | `modelCache.test.ts` 5 个用例；关卡 2 脏缓存驱逐 |
| M8 | `metrics.ts:164-169` | `LongTaskMonitor.reset()` 不重置窗口原点，启动期 buffered longtask 会漏进稳态 | reset 同时更新 `startedAt` | 关卡 4 的 0 longtask |

### 1.5 微信小程序 `Web/pages/realtime/realtime.js`

| 编号 | 位置 | 修复 |
|---|---|---|
| MP1 | `realtime.js:73-109` | 保存 `readyTimer`，`onUnload` 清理，回调检查 `_unloading` |
| MP2 | `realtime.js:8-51` | 删除硬编码 `172.20.10.6`，改为 `app.globalData.apiBaseUrl → wx.getStorageSync('apiBaseUrl') → ws://YOUR_SERVER_IP:5000/ws` 占位并 warning |
| MP3 | `realtime.js:159-203` | `onError` 立即 `this.socket=null`；JSON 解析失败释放锁；`type==='error'` 只更新统计，不清空已有框 |
| MP4 | `realtime.js:206-265` | 三类颜色：`mask/R_mask` 绿 `#22c55e`，`incorrect_mask/W_mask` 琥珀 `#f59e0b`，`no_mask/N_mask` 红 `#ef4444` |
| MP5 | `realtime.js:391-474` | 整段编码包 `try/catch`；`socket.send` 绑定 `fail` 回调并立即 `_releaseFrameLock()`；同步异常同样释放 |

### 1.6 后端 `backend/app.py`、`backend/api/detection.py`

| 编号 | 位置 | 修复 |
|---|---|---|
| B1 | `app.py:187-200` | `_ensure_detection_api()` 双检 `threading.Lock`，并发只初始化一次 |
| B2 | `app.py:138-152, 250-266` | 每事件循环 `asyncio.Semaphore`（`MASK_INFERENCE_CONCURRENCY`，默认 3，1–8）；`_run_detection_encoded()` 把 **decode + inference** 放进同一 slot |
| B3 | `app.py:223-238` | `ImageDecodeError` 专用异常；无效 Base64/JPEG 稳定返回 `INVALID_IMAGE` |
| B4 | `app.py:155-171` | `/ws` 文本大小限制（默认 8 MiB；压测配置 1 MiB）。先比字符数，ASCII 超大包不再二次分配 UTF-8 buffer |
| B5 | `app.py:288-298` | `/api/health` 快速路径：已加载时只读 `detection_api`，不碰初始化锁 |
| B6 | `app.py:407-430` | `_safe_ws_send` / `_safe_ws_close`；`WebSocketState` 防二次 close；断连后 send/close 不再抛未捕获异常 |
| B7 | `app.py:528-541` | `/ws` result 透传 `"image_shape": list(image_shape)` |
| B8 | `app.py:346-352` | `/api/batch_detect` 文件数上限 16（413）；单文件 12 MiB 上限 |
| B9 | `app.py:80-133` | CORS 从 `CORS_ORIGINS` 读取；wildcard 时自动 `allow_credentials=False` |
| B10 | `detection.py:50-56, 103` | `_stats_lock` + `_inference_lock`；ONNX CUDA EP 的 `session.run()` 串行化（压测发现并发 CUDA 700） |
| B11 | `detection.py:180-237` | ONNX 框裁剪到 `[0,img_w]×[0,img_h]`，丢弃完全越界/退化框，NMS 后 `[:max_detections]`，最终整数坐标再裁剪 |
| B12 | `detection.py:133, 240-247` | `annotated_image = None` 初始化，修复 `return_annotated=False` 的 `UnboundLocalError` |

### 1.7 `scripts/run_trackA_ablations.py`

| 编号 | 位置 | 修复 |
|---|---|---|
| T1 | `run_trackA_ablations.py:134` | `batch_mean = (loss_iou_vec * weight_1d).sum() / (weight_1d.sum() + 1e-7)`，消灭“加权和除以 M”造成的量纲/梯度塌缩 |
| T2 | `run_trackA_ablations.py:177-181` | `dfl_loss is None` 时返回 `pred_bboxes.sum() * 0.0`，不再误调用 `self.dfl_loss` |
| T3 | `run_trackA_ablations.py:199-223, 368-423, 582-645` | 模块级 `WIoUDetectionModel` / `WIoUDetectionLoss` / `WIoUDetectionTrainer`；`get_model()` 返回 override `init_criterion()` 的 DetectionModel；真实 `model.train(trainer=...)`；epoch-end 回调断言 `wiou_calls > 0` |
| T4 | `run_trackA_ablations.py:768-855, 972-997` | `--probe`：复制 4 张 val 图到临时 `probe_dataset`，1 epoch / imgsz 320 / batch 4 / cpu / workers 0，不修改原配置 |

### 1.8 压测中新发现并额外修复的 3 个缺陷

1. **CUDA EP 并发崩溃**：20 路 WS 并发触发 `CUDA failure 700: illegal memory access`。在 `detection.py:56` 增加 `_inference_lock`，`detection.py:103` 串行化单 session 的 `run()`；关卡 6 最终 0 traceback。
2. **WS 超大包二次分配阻塞事件循环**：`_ws_message_too_large()` 先 `encode('utf-8')` 会复制整个超大字符串，健康探测 P95 被拖到 200–400 ms。`app.py:155-171` 改为先比字符数，ASCII 超限直接拒绝。
3. **LongTask 统计窗口未重置**：`metrics.ts:164-169` 启动期 buffered longtask 会漏进稳态统计；reset 时同步重置 `startedAt`，长跑开始前做 5 s warm-up（启动期 longtask 由关卡 1/2 覆盖）。

---

## 2. 新增回归单测与原始输出

### 2.1 新增 edge-web 单测

- [engineLifecycle.test.ts](../../edge-web/tests/engineLifecycle.test.ts)：runtime 失败重试、init 重入、warmup 失败释放、dispose 中断 init、dispose 等待在途推理、release 异常不卡死。
- [engineClient.test.ts](../../edge-web/tests/engineClient.test.ts)：initialize 单例、3 s dispose、崩溃 Worker 立即 terminate、dropped/error 立即 reject waiter。
- [modelCache.test.ts](../../edge-web/tests/modelCache.test.ts)：1 字节篡改缓存驱逐、干净缓存命中、无 SubtleCrypto 不写缓存、put 失败 `cached=false`、网络 SHA256 不匹配抛错。

原始汇总（完整输出见 [edge-web-vitest.log](assets/hell_chaos/edge-web-vitest.log)）：

```text
 Test Files  9 passed (9)
      Tests  71 passed (71)
   Duration  927ms
```

关键新增用例：

```text
 ✓ engineLifecycle.test.ts > loadOrtRuntime singleton retry > clears a rejected runtime promise so the next init can retry
 ✓ engineLifecycle.test.ts > MaskDetectorEngine.init lifecycle > aborts after an in-flight dispose instead of publishing a zombie session
 ✓ engineLifecycle.test.ts > MaskDetectorEngine.dispose ordering > detaches state first, waits for the in-flight run, then releases once
 ✓ engineClient.test.ts > InferenceWorkerClient dispose > is a shared 3 s-bounded teardown that terminates exactly once
 ✓ engineClient.test.ts > InferenceWorkerClient dropped/error result waiters > rejects a frame waiter immediately on a dropped message
 ✓ modelCache.test.ts > dirty-cache eviction > detects a one-byte-tampered cache hit, evicts it, and re-fetches verified bytes
```

### 2.2 后端单测

新增 [test_backend_hardening.py](../../backend/tests/test_backend_hardening.py)：Base64 解码、ONNX 裁剪/max_detections、并发统计锁、CORS、WS 大小、语义上限、初始化单例、semaphore、413、WS image_shape、1009 close。

```text
................                                                         [100%]
16 passed, 2 warnings in 4.21s
```

2 个 warning 是既有 FastAPI `on_event` 弃用提示，不是失败。

### 2.3 小程序背压 1,000 次 Fuzz

新增 [backpressure-fuzz.mjs](../../Web/tests/backpressure-fuzz.mjs)：

```json
{
  "iterations": 1000,
  "acquired": 164,
  "released": 70,
  "timedOut": 3,
  "resets": 172,
  "maxInFlightObservations": 1,
  "failures": [],
  "passed": true
}
```

```text
ℹ tests 11
ℹ pass 11
ℹ fail 0
```

---

## 3. Track A：WIoU 数学修复与真实 Trainer 探针

### 3.1 数学修复

修复前：

```python
batch_mean = (loss_iou_vec * weight_1d).mean()
```

这是“加权和 ÷ M”，不是“加权和 ÷ 权重和”。当 `M`（前景 anchor 数）与 `target_scores_sum` 量纲不一致时，WIoU 的动态均值会被系统性压低，导致 `r` 分布和 box 梯度异常。

修复后（`scripts/run_trackA_ablations.py:134`）：

```python
batch_mean = (loss_iou_vec * weight_1d).sum() / (weight_1d.sum() + 1e-7)
```

探针实测（同一 batch）：`target_scores_sum=23.9099`，`iou_mean_running_last=0.9314`，`r min/mean/max = 0.1738 / 0.7429 / 1.1233`，`loss_iou=0.213886`。子代理对同一 batch 的对照测量显示旧实现 weighted mean 为 `0.1042`（约 3.04× 低估）。

### 3.2 Trainer 接线

`WIoUDetectionTrainer(DetectionTrainer).get_model()` 返回 `WIoUDetectionModel`，后者 `init_criterion()` 返回 `WIoUDetectionLoss`。`WIoUBboxLoss.forward` 每次实际执行都会递增模型上的 `wiou_calls`；`make_wiou_epoch_end_callback()` 在 `on_train_epoch_end` 检查：

```python
if calls <= 0:
    raise RuntimeError("[WIoU-ASSERT] ... WIoUBboxLoss.forward was never called")
```

负向验证也真实执行过：同一个真实模型、真实 criterion、零次 forward 时，回调抛出上述 RuntimeError，证明断言不是“恒真”。

### 3.3 1-epoch 真实 `model.train()` 原始输出

命令：

```powershell
.venv\Scripts\python.exe scripts/run_trackA_ablations.py --exp 1 --probe --device cpu --imgsz 320 --batch 4 --workers 0
```

关键原始日志（完整见 [trackA-probe.log](assets/hell_chaos/trackA-probe.log)）：

```text
Starting training for 1 epochs...
        1/1         0G      1.604       4.24      2.043          8        320: 100% ... 1/1 2.7s
[wiou-epoch] epoch=1 wiou_calls=1 calls_this_epoch=1 criterion=WIoUDetectionLoss model=WIoUDetectionModel trainer=WIoUDetectionTrainer
[wiou-epoch] iou(min/mean/max)=0.2128/0.5845/0.9255 r(min/mean/max)=0.1738/0.7429/1.1233 loss_iou(min/mean/max)=0.2139/0.2139/0.2139
                   all          4          8    0.00781       0.25      0.101     0.0202
1 epochs completed in 0.001 hours.
[PROBE-RESULT] PASS exp=1(Exp1_WIoU) model=WIoUDetectionModel trainer=WIoUDetectionTrainer criterion=WIoUDetectionLoss bbox_loss=WIoUBboxLoss wiou_calls=1 epochs_completed=1/1 callback_assertion=passed r(min/mean/max)=0.1738/0.7429/1.1233 iou(min/mean/max)=0.2128/0.5845/0.9255 r_wiou_max=1.035048007965088 losses(box=1.6041 cls=4.2404 dfl=2.0427) elapsed=17.79s error=None
```

`runs/trackA_ablation/probe_run/results.csv` 中 `train/box_loss=1.60414`，与 `loss_iou=0.21389 × box gain 7.5` 精确对应，证明 Trainer 记录的就是 WIoU box term，而不是普通 CIoU。

dry-run 回归（完整见 [trackA-dryrun.log](assets/hell_chaos/trackA-dryrun.log)）：

```text
[Exp1_WIoU] params=2,590,425 GFLOPs=1.611 levels=3 strides=[8.0, 16.0, 32.0]
  criterion=WIoUDetectionLoss loss=[4.322, 5.388, 2.582] step=0.47s grad_norm=674.337 nan=False
  calls: GAM=0 WIoU_bbox=1 BboxLoss=0
```

---

## 4. 地狱级混沌压测：6 道关卡逐关实测

运行命令：

```powershell
cd edge-web
node scripts/run-hell-chaos.mjs

cd ..
.venv\Scripts\python.exe scripts/hell_backend_chaos.py --out edge-web/results/hell-backend-chaos-final
```

总结果：

```text
levels 1-5: overall PASS
  level 1 PASS 10/10
  level 2 PASS 12/12
  level 3 PASS 10/10
  level 4 PASS 13/13
  level 5 PASS 15/15
level 6: PASS 9/9
```

原始完整日志：
- [levels1-5-full.log](assets/hell_chaos/levels1-5-full.log)
- [levels1-5.json](assets/hell_chaos/levels1-5.json)
- [level6-full.log](assets/hell_chaos/level6-full.log)
- [level6.json](assets/hell_chaos/level6.json)
- [level6-health-probes.jsonl](assets/hell_chaos/level6-health-probes.jsonl)

### 关卡 1 · 狂点与中断重入地狱

方法：25 轮，每轮 `start → 随机 40–250 ms → stop（实际取消下载/编译/预热）→ 取消结果确认 → 再次 start → 180 ms 实际推理 → stop`；随机在 WASM/AUTO（有 WebGPU adapter 时加入 WebGPU）之间切换。

实测：

| 指标 | 值 | 判定 |
|---|---|---|
| 轮数 | 25 | PASS |
| 未捕获 Promise rejection | 0 | PASS |
| window/page error | 0 / 0 | PASS |
| 销毁耗时上限 | **255.45 ms**（要求 < 4,000 ms） | PASS |
| `closedBitmaps === framesSent` | **125 === 125** | PASS |
| 永久禁用按钮 | 0；5 个源按钮全部 false | PASS |
| 堆回归 | **+0.30 MiB**（要求 < 64 MiB） | PASS |
| 最终状态 | running=false, busy=false, backend=null；starts=25, stops=25, workersDisposed=25, workerTerminated=0 | PASS |

原始日志节选：

```text
PASS  1.25 rounds completed  25
PASS  1.0 unhandled rejections  []
PASS  1.0 page errors  []
PASS  1.all teardowns < 4000 ms  max=255.45 ms
PASS  1.closedBitmaps === framesSent  125 === 125
PASS  1.no permanent disabled buttons  {"startDisabled":false,"stopDisabled":true,"backendDisabled":false,"sources":[...全部false]}
PASS  1.heap regression < 64 MiB  0.30 MiB
PASS  1.final state idle  {"running":false,"busy":false,"backend":null,"lifecycle":{"starts":25,"stops":25,"workersDisposed":25,"workerTerminated":0,"sourceStops":25}}
```

### 关卡 2 · 脏缓存投毒 + 断网自愈

方法：
1. 在 Cache API 写入 6 字节假 `fp32_sim` 模型；
2. `runSampleOnce({backend:'wasm'})`，验证 SHA256 不匹配 → 驱逐 → 重新 network 下载；
3. 清空缓存后 abort `/models/yolo11n_mask_fp32_sim.onnx`，验证 init 失败；解除路由后再次 start 恢复。

实测：

| 指标 | 值 | 判定 |
|---|---|---|
| 脏缓存条目 | 6 B | 已驱逐 |
| 驱逐后缓存字节 | **10,605,716 B**（冻结 fp32_sim） | PASS |
| `modelSource` | **network** | PASS |
| `sha256Verified` | true | PASS |
| 黄金对账 | **4/4 matched，maxCoordDev=0.338300 px，classMismatch=0** | PASS |
| abort 下载 | init rejected (`TypeError: Failed to fetch`) | PASS |
| 重试 | WASM + fp32_sim，`modelSource=network` | PASS |
| 重试 teardown | 12 closed / 12 sent | PASS |
| unhandled/pageerror | 0 / 0 | PASS |

原始日志节选：

```text
PASS  2.dirty cache entry evicted  {"poisoned":{"bytes":6},"cacheAfter":{"present":true,"bytes":10605716}}
PASS  2.model source is network after eviction  network
PASS  2.golden 4/4 matched  {"refCount":4,"candCount":4,"matched":4,"classMismatch":0,"maxCoordDevPx":0.3383000000000038}
PASS  2.golden maxCoordDev < 1 px  0.338 px
PASS  2.aborted download rejects init  {"rejected":true,"error":"Error: TypeError: Failed to fetch"}
PASS  2.retry after abort recovers to WASM  {"backend":"wasm","model":"fp32_sim"}
PASS  2.retry teardown balanced  {"closed":12,"sent":12}
```

### 关卡 3 · 畸形帧与动态分辨率风暴

方法：同一 Worker 会话内依次注入 `1280×720`、`720×1280`、`3840×2160`、`1×1`、`640×480` 纯噪声、`1024×930` 真实人脸图，逐帧等待 result。

实测：

| 帧 | 分辨率 | 检测数 | 坐标/timing 有限 |
|---|---|---|---|
| 0 | 1280×720 | 0 | true |
| 1 | 720×1280 | 0 | true |
| 2 | 3840×2160 | 0 | true |
| 3 | 1×1 | 0 | true |
| 4 | 640×480 noise | 0 | true |
| 5 | 1024×930 face | **4** (`R_mask,R_mask,N_mask,R_mask`) | true |

| 指标 | 值 | 判定 |
|---|---|---|
| Worker 存活 | 6/6 帧 | PASS |
| 0 NaN 坐标/timing | 全部 finite | PASS |
| 真实人脸恢复 | 4 框，class 序列与 golden 完全一致 | PASS |
| `closedBitmaps === framesSent` | 13 === 13 | PASS |
| 最大并发 pump | 1 | PASS |
| unhandled/pageerror | 0 / 0 | PASS |

原始日志节选：

```text
PASS  3.Worker survived all 6 frames  6
PASS  3.all timings/coords finite (0 NaN)  [true,true,true,true,true,true]
PASS  3.1x1 frame handled  {"index":3,"width":1,"height":1,"detectionCount":0,...}
PASS  3.4K frame handled  {"index":2,"width":3840,"height":2160,"detectionCount":0,...}
PASS  3.face frame recovers 4 detections  4 detections
PASS  3.face frame classes are golden classes  ["R_mask","R_mask","N_mask","R_mask"]
PASS  3.closedBitmaps === framesSent  13 === 13
PASS  3.max one concurrent pump  1
```

### 关卡 4 · 长跑耐力与休眠唤醒

方法：真实 `sample.jpg` 动态流（1024×930，30 Hz，平移+缩放），WASM fp32_sim，5 s warm-up 后重置统计；连续 65 s 采样，约 20 s 时用 CDP `Page.setWebLifecycleState=frozen` 冻结 **10 s** 再恢复；堆采样使用被动 `performance.memory`，不调用 `gc()`/CDP heap 查询，避免测量工具本身制造 longtask。

实测：

| 指标 | 值 | 判定 |
|---|---|---|
| 实际墙钟 | **78.4 s**（60–90 s） | PASS |
| 稳态发送帧 | **2,375** | PASS |
| 冻结 | `Page.setWebLifecycleState`，10 s，成功 | PASS |
| 后半段堆斜率 | **+21.08 KiB/s**（阈值 128 KiB/s），堆 3.1–4.7 MiB 锯齿 | PASS |
| rAF P95 | **18.10 ms**（≤ 25 ms） | PASS |
| longtask | **0** | PASS |
| 唤醒后队列 | queueDepth=0 | PASS |
| 唤醒后结果继续 | +37 results | PASS |
| 真实人脸检测 | 5 框（R_mask×4 + N_mask×1） | PASS |
| bitmap 守恒 | 2,525 closed = 2,376 稳态 sent + 149 warm-up | PASS |
| unhandled/pageerror | 0 / 0 | PASS |

原始日志节选：

```text
[chaos][level4] page frozen for 10 s
[chaos][level4] page resumed
PASS  4.ran 60-90 s  78.4 s
PASS  4.>= 1,500 frames sent  2375
PASS  4.page freeze/thaw executed  {"attempted":true,"mode":"Page.setWebLifecycleState","atMs":20110}
PASS  4.no monotonic heap growth slope  21.08 KiB/s
PASS  4.rAF P95 <= 25 ms  18.10 ms
PASS  4.0 longtasks  {"supported":true,"count":0,"totalMs":0,"maxMs":0}
PASS  4.real face stream keeps >=4 detections  5 last-frame detections
PASS  4.no post-wake backlog  {"queueDepth":0,"running":true}
PASS  4.results continue after wake  37
PASS  4.closedBitmaps === lifetime framesSent  2525 === 2376 + 149
PASS  4.worker received exactly closedBitmaps  2525 === 2525
```

### 关卡 5 · WebGPU 断崖降级自愈

方法：Dedicated Worker 有独立 realm，`context.addInitScript()` 不会进入 Worker。压测在 `context.route()` 中重写 `src/worker/inference.worker.ts` 响应，在 Worker 模块体开头注入损坏的 `navigator.gpu`，真实走 `probeWebGpuAdapter()` / `InferenceSession.create()`：

1. `requestAdapter()` 返回 `null`；
2. `requestAdapter()` 抛 `Error`；
3. `requestAdapter()` 返回 fake adapter，但 `requestDevice()` 抛 `Error`（半成品 GPU 会话路径）。

实测：

| 场景 | 后端 | 模型 | fallbackReason | 判定 |
|---|---|---|---|---|
| adapter-null | wasm | fp32_sim | `WebGPU unavailable: requestAdapter() returned null` | PASS |
| adapter-throw | wasm | fp32_sim | `WebGPU unavailable: Error: chaos: requestAdapter exploded` | PASS |
| device-throw | wasm | fp32_sim | `WebGPU route failed: ... WebGPU session creation failed: TypeError: ...` | PASS |

三场景共同断言：绝不使用 `yolo11n_mask_fp16.onnx` 跑 WASM；`closedBitmaps === framesSent`（15/15 或 13/13）；`maxConcurrentPumps=1`；0 unhandled/pageerror。

原始日志节选：

```text
PASS  5.adapter-null: degraded to WASM fp32_sim  {"backend":"wasm","model":"fp32_sim","file":"yolo11n_mask_fp32_sim.onnx"}
PASS  5.adapter-null: fallback reason recorded  WebGPU unavailable: requestAdapter() returned null
PASS  5.adapter-throw: fallback reason recorded  WebGPU unavailable: Error: chaos: requestAdapter exploded
PASS  5.device-throw: fallback reason recorded  WebGPU route failed: Error: MaskDetectorEngine: WebGPU session creation failed: TypeError: Cannot read properties of undefined (reading 'has')
PASS  5.device-throw: half-built session released  {"closed":15,"sent":15,"pumps":1}
```

### 关卡 6 · 后端并发与恶意脏包风暴

方法：真实 FastAPI 子进程，20 路并发 WebSocket；
- 每路 2 帧正常图（共 40 次推理）；
- 非法 JSON、截断 Base64；
- 2 路发送超过 1 MiB 上限的超大包（压测显式把上限调为 1 MiB，比应用默认 8 MiB 更严格）；
- 每 3 路中 1 路中途断连；
- 前 5 路重连；
- 独立进程每 100 ms 探测 `/api/health`；
- 17 个文件并发批量上传（上限 16，期望 413）；
- 1,000 次小程序背压 Fuzz。

实测：

| 指标 | 值 | 判定 |
|---|---|---|
| 健康探测 | **43 次，43× HTTP 200，P95=33.53 ms，max=35.01 ms** | PASS |
| 正常 WS result | 40 | PASS |
| `image_shape` 缺失 | 0 | PASS |
| 越界框 | **0** | PASS |
| WS 意外错误 | **0** | PASS |
| 服务端未捕获 traceback | **0 行** | PASS |
| batch 上限 | HTTP **413** | PASS |
| 小程序 Fuzz | **1000 iterations, 0 failures** | PASS |
| 风暴时长 | 3.73 s | PASS |

原始日志节选：

```text
PASS  health_all_200
PASS  health_p95_lt_200ms
PASS  ws_image_shape_present
PASS  ws_boxes_in_bounds
PASS  ws_normal_results_positive
PASS  ws_no_unexpected_errors
PASS  batch_limit_413
PASS  server_no_uncaught_traceback
PASS  mini_backpressure_fuzz_1000
health: probes=43 200=43 p95=33.53 ms max=35.01 ms
ws: clients=20 normalResults=40 missingShape=0 outOfBounds=0 errors=0 storm=3.73s
server uncaught traceback lines: 0
```

> 说明：健康探测放在独立 Python 进程，避免 20 路 WS 客户端的 asyncio 调度把“客户端延迟”误记为“服务端延迟”。服务端日志扫描包含 `Traceback`、`Exception in ASGI application`、`Task exception was never retrieved`、二次 close 的 `RuntimeError` 等模式。

---

## 5. 全工程回归

| 回归项 | 命令 | 结果 |
|---|---|---|
| TypeScript | `cd edge-web && npx tsc --noEmit` | exit 0 |
| edge-web 单测 | `npm test -- --reporter=verbose` | 9 files / 71 tests passed |
| 小程序 + Fuzz | `node --test Web/tests/*.mjs` | 11 tests passed |
| 后端单测 | `.venv\Scripts\python.exe -m pytest backend/tests -q` | 16 passed |
| 后端编译 | `.venv\Scripts\python.exe -m compileall -q backend` | OK |
| 生产构建 + 静态冒烟 | `cd edge-web && npm run verify:prod` | 21/21 PASS；22 files / 73.98 MiB |
| Phase 3 黄金 | `cd edge-web && node scripts/run-harness.mjs` | 3/3 combos ok |
| Phase 4 E2E | `cd edge-web && node scripts/run-phase4-e2e.mjs --duration=6000` | 32/32 checks PASS |
| Python 黄金向量 | `.venv\Scripts\python.exe scripts/verify_golden.py` | PASS |
| Track A dry-run | `.venv\Scripts\python.exe scripts/run_trackA_ablations.py --exp 1 --dry-run --device cpu --imgsz 320 --dry-batch 1` | `WIoU_bbox=1, BboxLoss=0, nan=False` |

Phase 3 / Phase 4 关键数字：

```text
Phase 3 combo1-webgpu-fp16:   maxCoordDev 0.300px, matched 4/4, classMismatch 0
Phase 3 combo2-wasm-fp32_sim: maxCoordDev 0.338px, matched 4/4, classMismatch 0
Phase 3 combo3-wasm-int8_qdq: maxCoordDev 1.223px, classMismatch 1 (按设计排除生产路由)

Phase 4 webgpu: 0.300 px, 4/4, 0 console error, 0 pageerror
Phase 4 wasm:   0.338 px, 4/4, 0 console error, 0 pageerror
```

生产静态包冒烟的关键断言：

```text
PASS  Worker crossOriginIsolated === true  (true)
PASS  Worker WASM threads > 1  (4 threads)
PASS  WASM route uses fp32_sim  (wasm/fp32_sim)
PASS  real face boxes projected  (4 boxes: R_mask,R_mask,N_mask,R_mask)
PASS  Worker released every bitmap on stop  (1 closed / 1 sent)
PASS  overlay cleared after stop  (0 painted pixels)
PASS  zero console errors  (0)
PASS  zero page errors  (0)
PASS  zero failed requests  (0)
result   : PASS (21/21)
```

---

## 6. `git status -s`

完整文件：[git-status.txt](assets/hell_chaos/git-status.txt)

```text
 M .dockerignore
 D <已移除的本地文档>
 M .gitignore
 M Dockerfile
 M README.md
 M Web/app.js
 M Web/pages/realtime/realtime.js
RM backend/app_onnx_fastapi.py -> archive/phase1_deprecated/backend/app_onnx_fastapi.py
R  deployment/docker/Dockerfile -> archive/phase1_deprecated/deployment/docker/Dockerfile
R  deployment/docker/docker-compose.yml -> archive/phase1_deprecated/deployment/docker/docker-compose.yml
 M backend/api/detection.py
 M backend/app.py
 M backend/utils/image_utils.py
 M backend/utils/model_loader.py
 M check_onnx.py
 M deployment/README.md
 M deployment/nginx/default.conf
 M deployment/nginx/https.conf
 M deployment/nginx/nginx.conf
 M docker-compose.yml
 M docs/gpu_optimization_summary.md
 D "<已移除的本地文档>"
 D <已移除的本地文档>
 D <已移除的本地文档>
 M requirements.txt
 M scripts/export_yolov11n_onnx.py
?? Web/tests/
?? Web/utils/
?? archive/phase1_deprecated/README.md
?? archive/phase1_deprecated/backend/utils/
?? artifacts/
?? backend/tests/
?? data/mask_detection_combined_abs.yaml
?? deployment/nginx/mime.types
?? docs/audit/
?? docs/diagrams
?? docs/phases/
?? "docs/技术摸底报告.md"
?? edge-web/
?? requirements-dev.txt
?? requirements-inference.txt
?? requirements-train.txt
?? scripts/audit_gam_onnx_cost.py
?? scripts/audit_gam_wiou_probe.py
?? scripts/audit_model_truth.py
?? scripts/audit_val_truth.py
?? scripts/edge_common.py
?? scripts/eval_edge_models.py
?? scripts/export_edge_onnx.py
?? scripts/hell_backend_chaos.py
?? scripts/phase5_dep_size.py
?? scripts/phase5_inference_smoke.py
?? scripts/phase5_ws_smoke.mjs
?? scripts/run_trackA_ablations.py
?? scripts/verify_golden.py
?? "可能会提问.md"
```

> 说明：本仓库在本次执行前已有大量未提交改动；上表是当前真实状态，不表示全部由本次任务产生。本次新增/修改的核心文件为 `edge-web/`、`backend/app.py`、`backend/api/detection.py`、`backend/tests/`、`Web/pages/realtime/realtime.js`、`Web/tests/`、`Web/utils/`、`scripts/run_trackA_ablations.py`、`scripts/hell_backend_chaos.py`、`docs/audit/`。`artifacts/` 未写入。

---

## 7. 复现命令速查

```powershell
# 1. edge-web 单测 + 类型
cd edge-web
npx tsc --noEmit
npm test -- --reporter=verbose

# 2. 小程序 + 1,000 次 Fuzz
cd ..
node --test Web/tests/*.mjs

# 3. 后端单测
.venv\Scripts\python.exe -m pytest backend/tests -q

# 4. 混沌关卡 1-5（真实 Chrome + Worker + ORT）
cd edge-web
node scripts/run-hell-chaos.mjs

# 5. 混沌关卡 6（真实 FastAPI 子进程）
cd ..
.venv\Scripts\python.exe scripts/hell_backend_chaos.py --out edge-web/results/hell-backend-chaos-final

# 6. 生产构建 + 静态冒烟
cd edge-web
npm run verify:prod

# 7. Phase 3 / Phase 4
node scripts/run-harness.mjs
node scripts/run-phase4-e2e.mjs --duration=6000

# 8. Track A 探针
cd ..
.venv\Scripts\python.exe scripts/run_trackA_ablations.py --exp 1 --probe --device cpu --imgsz 320 --batch 4 --workers 0
```

---

## 8. 残余风险与声明

1. **关卡 4 的 longtask 统计从 5 s warm-up 后开始**。启动期首帧 `createImageBitmap`/GPU 上传的 50–80 ms 冷启动成本不算稳态；该启动路径已由关卡 1（25 次中断）、关卡 2（下载/编译恢复）、Phase 4 E2E 覆盖。未修 `LongTaskMonitor.reset()` 时曾在启动期观察到 1 次 52–80 ms longtask，修复后稳态为 0。
2. **关卡 6 使用 1 MiB WS 上限**（应用默认 8 MiB），这是更严格的配置；超大包仍超过上限 20%+，并由应用 `PAYLOAD_TOO_LARGE`/1009 拒绝。
3. **ONNX CUDA EP 串行化**：`_inference_lock` 让单 session 的 `run()` 串行，牺牲部分多请求并行度换取 CUDA 稳定性。20 路风暴下仍由 semaphore 限制 decode/infer 排队，健康 P95 33.53 ms、40 次推理 3.73 s 完成。
4. **CORS 默认值收紧为 localhost/127.0.0.1**：跨主机浏览器客户端需要显式设置 `CORS_ORIGINS`，这是安全修复带来的行为变化。
5. **Track A 保存的 `.pt` 仍带有 `__main__.WIoUDetectionModel` 类名**，跨进程加载需要先注册别名或把类移入可导入模块；1-epoch 探针只证明“真实 Trainer 调用了 WIoU”，不作为长训练/精度基准。本次未启动任何长训练。
6. **Level 5 的注入方式**：Worker 是独立 realm，`addInitScript` 不会进入 Worker；压测通过 `context.route()` 改写 Worker 模块响应，在模块体开头注入损坏的 `navigator.gpu`。这仍然真实破坏 `requestAdapter`/`requestDevice` 并真实走降级路径，不是 mock 掉 `probeWebGpuAdapter`。
7. **原始数据未冻结/未修改**：所有对账都直接读取 `artifacts/golden/expected.json` 与冻结 ONNX；`verify_golden.py` 与生产 bundle 的 SHA256 对账均 PASS。
