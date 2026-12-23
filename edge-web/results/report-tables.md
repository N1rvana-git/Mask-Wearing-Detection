Source: `results\harness-headful-2026-11-23T12-20-59-252Z.json`  (mode=headful, startedAt=2026-11-23T12:20:14.204Z)

### 环境

| 项 | 值 |
| --- | --- |
| URL | `http://127.0.0.1:5273/?autorun=1` |
| Chrome / UA | `Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/157.0.0.0 Safari/537.36` |
| crossOriginIsolated | ✅ `true` |
| hardwareConcurrency | 16 |
| navigator.gpu | ✅ |
| Cache API | ✅ |
| secureContext | ✅ |
| image | 1024×930, sha256 与 expected.json 一致, 99321 B |
| letterbox | scale=0.625, left=0, top=29, pad=114, new=640×581 |

### combo1-webgpu-fp16

| 项 | 值 |
| --- | --- |
| status | **ok** |
| backend 请求 / 实际 | webgpu / webgpu |
| WebGPU adapter | `{"vendor":"nvidia","architecture":"ampere","device":"","description":""}` |
| fallbackReason | — |
| ort.env.wasm | numThreads=4, simd=true, proxy=false, wasmPaths=`/ort/` |
| sessionMs / warmup | 2526.7 / 1965.3 ms (2 轮) |
| model load | source=cache, 19.6 ms, 5336396 B, sha256Verified=true |
| IO | in=`images` [1,3,640,640] → out=`output0` [1,7,8400] |
| Cache cold | source=network, 303.7 ms, transferSize=5336696 B |
| Cache hot | source=cache, 20.67 ms, transferSize=5336696 B |
| 流式进度回调 | 591 次采样，首 {"loaded":32433,"total":5336396}，末 {"loaded":5336396,"total":5336396} |

### combo2-wasm-fp32_sim

| 项 | 值 |
| --- | --- |
| status | **ok** |
| backend 请求 / 实际 | wasm / wasm |
| WebGPU adapter | `{"vendor":"nvidia","architecture":"ampere","device":"","description":""}` |
| fallbackReason | — |
| ort.env.wasm | numThreads=4, simd=true, proxy=false, wasmPaths=`/ort/` |
| sessionMs / warmup | 101.1 / 305.0 ms (1 轮) |
| model load | source=cache, 42.1 ms, 10605716 B, sha256Verified=true |
| IO | in=`images` [1,3,640,640] → out=`output0` [1,7,8400] |
| Cache cold | source=network, 657.8 ms, transferSize=10606016 B |
| Cache hot | source=cache, 26.67 ms, transferSize=10606016 B |
| 流式进度回调 | 1313 次采样，首 {"loaded":32432,"total":10605716}，末 {"loaded":10605716,"total":10605716} |

### combo3-wasm-int8_qdq

| 项 | 值 |
| --- | --- |
| status | **ok** |
| backend 请求 / 实际 | wasm / wasm |
| WebGPU adapter | `{"vendor":"nvidia","architecture":"ampere","device":"","description":""}` |
| fallbackReason | — |
| ort.env.wasm | numThreads=4, simd=true, proxy=false, wasmPaths=`/ort/` |
| sessionMs / warmup | 237.9 / 225.5 ms (1 轮) |
| model load | source=cache, 12.3 ms, 4453237 B, sha256Verified=true |
| IO | in=`images` [1,3,640,640] → out=`output0` [1,7,8400] |
| Cache cold | source=network, 270.2 ms, transferSize=4453537 B |
| Cache hot | source=cache, 8.94 ms, transferSize=4453537 B |
| 流式进度回调 | 484 次采样，首 {"loaded":32433,"total":4453237}，末 {"loaded":4453237,"total":4453237} |

### 张量对齐（预处理）

| 组合 | mean | Δmean | std | Δstd | first10[0..9] | first10 最大绝对差 |
| --- | --- | --- | --- | --- | --- | --- |
| combo1-webgpu-fp16 | 0.46219930 | -0.00105327 | 0.26389555 | 0.00002278 | `0.44705883, 0.44705883, 0.44705883, 0.44705883, 0.44705883, 0.44705883, 0.44705883, 0.44705883, 0.44705883, 0.44705883` | 0.00000000 |
| combo2-wasm-fp32_sim | 0.46219930 | -0.00105327 | 0.26389555 | 0.00002278 | `0.44705883, 0.44705883, 0.44705883, 0.44705883, 0.44705883, 0.44705883, 0.44705883, 0.44705883, 0.44705883, 0.44705883` | 0.00000000 |
| combo3-wasm-int8_qdq | 0.46219930 | -0.00105327 | 0.26389555 | 0.00002278 | `0.44705883, 0.44705883, 0.44705883, 0.44705883, 0.44705883, 0.44705883, 0.44705883, 0.44705883, 0.44705883, 0.44705883` | 0.00000000 |

expected.json: mean=0.46325257, std=0.26387277, first10=`0.44705883, 0.44705883, 0.44705883, 0.44705883, 0.44705883, 0.44705883, 0.44705883, 0.44705883, 0.44705883, 0.44705883`

### 逐框对账

#### combo1-webgpu-fp16 — 汇总

| ref | cand | matched | maxCoordDev (px) | mean IoU | min IoU | maxConfDev | classMismatch | onlyInRef | onlyInCand |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | 4 | 4 | 0.300 | 0.9964 | 0.9942 | 0.033692 | 0 | 0 | 0 |

| # | ref# | cand# | class (ref → TS) | expected bbox | TS bbox | maxΔpx | Δconf | IoU |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | 1 | R_mask | (479.20, 512.80, 892.00, 912.80) | (479.20, 512.80, 892.00, 912.80) | 0.000 | 0.002929 | 1.0000 |
| 2 | 2 | 2 | R_mask | (85.70, 716.25, 292.30, 914.15) | (86.00, 716.00, 292.40, 914.40) | 0.300 | 0.000489 | 0.9956 |
| 3 | 3 | 3 | N_mask | (655.15, 106.80, 802.45, 272.00) | (655.40, 107.10, 802.20, 272.10) | 0.300 | 0.019043 | 0.9942 |
| 4 | 4 | 4 | R_mask | (148.50, 397.10, 238.10, 510.10) | (148.60, 397.20, 238.00, 510.00) | 0.100 | 0.033692 | 0.9960 |

#### combo2-wasm-fp32_sim — 汇总

| ref | cand | matched | maxCoordDev (px) | mean IoU | min IoU | maxConfDev | classMismatch | onlyInRef | onlyInCand |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | 4 | 4 | 0.338 | 0.9977 | 0.9974 | 0.018970 | 0 | 0 | 0 |

| # | ref# | cand# | class (ref → TS) | expected bbox | TS bbox | maxΔpx | Δconf | IoU |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | 1 | R_mask | (479.11, 513.06, 892.14, 912.82) | (478.81, 513.07, 892.14, 913.16) | 0.338 | 0.001648 | 0.9984 |
| 2 | 2 | 2 | R_mask | (85.59, 715.96, 292.34, 913.81) | (85.83, 716.09, 292.47, 913.84) | 0.239 | 0.000221 | 0.9974 |
| 3 | 3 | 3 | N_mask | (654.97, 106.86, 802.31, 272.09) | (655.24, 106.86, 802.25, 272.09) | 0.275 | 0.014951 | 0.9977 |
| 4 | 4 | 4 | R_mask | (148.50, 397.02, 238.18, 509.98) | (148.58, 396.98, 238.10, 509.92) | 0.078 | 0.018970 | 0.9975 |

#### combo3-wasm-int8_qdq — 汇总

| ref | cand | matched | maxCoordDev (px) | mean IoU | min IoU | maxConfDev | classMismatch | onlyInRef | onlyInCand |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | 4 | 4 | 1.223 | 0.9918 | 0.9856 | 0.024023 | 1 | 0 | 0 |

| # | ref# | cand# | class (ref → TS) | expected bbox | TS bbox | maxΔpx | Δconf | IoU |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | 1 | R_mask | (478.60, 512.23, 891.45, 915.53) | (478.56, 512.35, 892.07, 916.43) | 0.896 | 0.003536 | 0.9959 |
| 2 | 2 | 2 | R_mask | (87.97, 705.98, 292.45, 915.86) | (88.15, 707.20, 293.01, 915.88) | 1.223 | 0.000163 | 0.9905 |
| 3 | 3 | 3 | R_mask | (149.01, 396.19, 237.19, 510.62) | (149.22, 396.22, 237.14, 510.83) | 0.212 | 0.001092 | 0.9951 |
| 4 | 4 | 4 | N_mask ≠ R_mask | (654.26, 104.61, 801.92, 272.41) | (654.66, 105.76, 801.41, 272.66) | 1.149 | 0.024023 | 0.9856 |

### 100 帧性能（预处理 / 推理 / 后处理）

| 组合 | backend | frames | preprocess 均值 | preprocess P95 | infer 均值 | infer P95 | postprocess 均值 | postprocess P95 | total 均值 | total P95 | wall (ms) | fps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| combo1-webgpu-fp16 | webgpu | 100 | 8.35 | 11.43 | 31.35 | 47.86 | 0.19 | 0.33 | 39.93 | 57.67 | 4025.8 | 25.0 |
| combo2-wasm-fp32_sim | wasm | 100 | 7.68 | 9.38 | 164.31 | 177.48 | 0.20 | 0.20 | 172.22 | 184.85 | 17257.7 | 5.8 |
| combo3-wasm-int8_qdq | wasm | 100 | 8.11 | 10.06 | 123.63 | 134.65 | 0.18 | 0.24 | 131.94 | 142.91 | 13230.2 | 7.6 |

### 内存（usedJSHeapSize, MiB）

| 组合 | before | frame50 | frame100 | afterDispose | 50→100 增长 | dispose 后回落到 before 的偏差 | GC 强制 | release 校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| combo1-webgpu-fp16 | 15.81 | 32.69 | 15.96 | 15.72 | -17128.8 KiB | -92.2 KiB | ✅ | ✅ |
| combo2-wasm-fp32_sim | 26.37 | 61.67 | 65.25 | 25.94 | +3665.1 KiB | -446.7 KiB | ✅ | ✅ |
| combo3-wasm-int8_qdq | 20.14 | 48.83 | 66.92 | 20.24 | +18530.2 KiB | 101.9 KiB | ✅ | ✅ |

### 阈值敏感性（用捕获的 raw 输出离线重算，不增加推理）

#### combo1-webgpu-fp16

各分类最高原始得分：`{"R_mask":0.85205078125,"W_mask":0.1456298828125,"N_mask":0.56884765625}`

| conf 阈值 | 总框数 | R_mask | W_mask | N_mask | N_mask 框（conf） |
| --- | --- | --- | --- | --- | --- |
| 0.4 | 4 | 3 | 0 | 1 | 0.5688 |
| 0.45 | 4 | 3 | 0 | 1 | 0.5688 |
| 0.5 | 4 | 3 | 0 | 1 | 0.5688 |
| 0.55 | 4 | 3 | 0 | 1 | 0.5688 |
| 0.6 | 2 | 2 | 0 | 0 | **无** |

#### combo2-wasm-fp32_sim

各分类最高原始得分：`{"R_mask":0.853355884552002,"W_mask":0.15344053506851196,"N_mask":0.5762118697166443}`

| conf 阈值 | 总框数 | R_mask | W_mask | N_mask | N_mask 框（conf） |
| --- | --- | --- | --- | --- | --- |
| 0.4 | 4 | 3 | 0 | 1 | 0.5762 |
| 0.45 | 4 | 3 | 0 | 1 | 0.5762 |
| 0.5 | 4 | 3 | 0 | 1 | 0.5762 |
| 0.55 | 3 | 2 | 0 | 1 | 0.5762 |
| 0.6 | 2 | 2 | 0 | 0 | **无** |

#### combo3-wasm-int8_qdq

各分类最高原始得分：`{"R_mask":0.8700506687164307,"W_mask":0.03975537419319153,"N_mask":0.4474443793296814}`

| conf 阈值 | 总框数 | R_mask | W_mask | N_mask | N_mask 框（conf） |
| --- | --- | --- | --- | --- | --- |
| 0.4 | 5 | 5 | 0 | 0 | **无** |
| 0.45 | 5 | 5 | 0 | 0 | **无** |
| 0.5 | 4 | 4 | 0 | 0 | **无** |
| 0.55 | 3 | 3 | 0 | 0 | **无** |
| 0.6 | 3 | 3 | 0 | 0 | **无** |

### 检测结果明细

#### combo1-webgpu-fp16

| # | class | confidence | bbox (x1, y1, x2, y2) |
| --- | --- | --- | --- |
| 1 | R_mask | 0.852051 | (479.20, 512.80, 892.00, 912.80) |
| 2 | R_mask | 0.742188 | (86.00, 716.00, 292.40, 914.40) |
| 3 | N_mask | 0.568848 | (655.40, 107.10, 802.20, 272.10) |
| 4 | R_mask | 0.563965 | (148.60, 397.20, 238.00, 510.00) |

#### combo2-wasm-fp32_sim

| # | class | confidence | bbox (x1, y1, x2, y2) |
| --- | --- | --- | --- |
| 1 | R_mask | 0.853356 | (478.81, 513.07, 892.14, 913.16) |
| 2 | R_mask | 0.740947 | (85.83, 716.09, 292.47, 913.84) |
| 3 | N_mask | 0.576212 | (655.24, 106.86, 802.25, 272.09) |
| 4 | R_mask | 0.544620 | (148.58, 396.98, 238.10, 509.92) |

#### combo3-wasm-int8_qdq

| # | class | confidence | bbox (x1, y1, x2, y2) |
| --- | --- | --- | --- |
| 1 | R_mask | 0.870051 | (478.56, 512.35, 892.07, 916.43) |
| 2 | R_mask | 0.761131 | (88.15, 707.20, 293.01, 915.88) |
| 3 | R_mask | 0.676622 | (149.22, 396.22, 237.14, 510.83) |
| 4 | R_mask | 0.528923 | (654.66, 105.76, 801.41, 272.66) |

