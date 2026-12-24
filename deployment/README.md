# 口罩检测系统 - 生产部署指南

本指南说明双轨生产部署：Nginx 托管浏览器端侧 AI 静态包，并把 `/api/`、`/ws` 反向代理到精简 FastAPI（小程序云端兜底）。

> 旧版 `deployment/docker/` 已归档至 `archive/phase1_deprecated/deployment/docker/`，确认无法构建，请勿使用。

## 📋 前置要求

1. **Docker Desktop**（含 Compose v2），已启动。
2. Node.js ≥ 22.12（构建 `edge-web/dist`）。
3. 至少 4 GB 可用内存；首次构建需拉取 Python 依赖（约 100 MB）。

## 🚀 快速开始

```powershell
# 1. 组装生产静态包（必须；dist/ 不存在时 Nginx 无内容可服务）
cd edge-web
npm ci
npm run build:prod
cd ..

# 2. 构建并启动双服务
docker compose up -d --build

# 3. 访问
#    Web 端侧 AI : http://localhost:8080/index.html
#    健康检查    : http://localhost:8080/api/health
#    后端直连    : http://localhost:5000/api/health
```

端口可用环境变量覆盖：

```powershell
$env:HTTP_PORT='18080'; $env:BACKEND_PORT='5001'
docker compose up -d --build
```

如果默认 PyPI 不可达，可换镜像：

```powershell
$env:PIP_INDEX_URL='https://mirrors.aliyun.com/pypi/simple/'
docker compose build --no-cache backend
```

可选安全与 WebSocket 边界环境变量（全部默认向后兼容）：

- `MASK_API_KEY`（`docker-compose.yml` 已透传，默认空不启用鉴权）：开启后保护 `/api/detect`、`/api/detect_base64`、`/api/batch_detect`、`/api/model/info`（接受 `X-API-Key` 或 `Authorization: Bearer <key>`）与 `/ws`（仅接受 `X-API-Key` 或 `Authorization: Bearer <key>` 请求头；不支持查询参数，以免凭证进入访问日志）；`/`、`/api/health` 与 `OPTIONS` 保持开放。
- `CORS_ORIGINS`（`docker-compose.yml` 已透传，逗号分隔白名单，默认仅本机 `localhost`/`127.0.0.1`）：同时作用于 HTTP CORS 与 WebSocket `Origin` 校验（防 CSWSH；不带 `Origin` 的微信小程序及脚本请求正常放行）。
- `MASK_WS_MAX_CONNECTIONS`（默认 `32`，超限前拒返回 `1013`）与 `MASK_WS_IDLE_TIMEOUT_SECONDS`（默认 `300`，`0` 表示禁用，超时以 `1000` 关闭）：后端进程级环境变量，直接运行 `uvicorn` 时生效；`docker-compose.yml` 默认未透传这两项，容器内如需覆盖默认值，请按需添加至 `docker-compose.yml` 的 `backend.environment`。
- 微信小程序端可在实时检测页点击「配置服务」填写 `ws://` / `wss://` 地址与可选 `apiKey`（自动以 `X-API-Key` 请求头对接 `MASK_API_KEY`）；Windows 环境下也可使用 `.\deployment\scripts\deploy.ps1 -Build` / `-Start` / `-Stop` / `-Clean` 一键管理 `edge-web/dist` 与 Compose 服务。

## 🏗️ 拓扑

```text
浏览器 ──HTTP──▶ Nginx (edge-web)
                  ├─ /            edge-web/dist（COOP/COEP/CORP）
                  ├─ /assets/     hashed JS/CSS，immutable
                  ├─ /ort/        ORT WASM/MJS，30d
                  ├─ /models/     冻结 ONNX，30d
                  ├─ /golden/     sample.jpg + expected.json，no-store
                  ├─ /api/  ────▶ FastAPI :5000（ONNX Runtime，无 torch）
                  └─ /ws    ────▶ FastAPI :5000（WebSocket Upgrade）
微信小程序 ──ws://<host>:5000/ws 或 :8080/ws──▶ 同上
```

## 📁 目录结构

```text
deployment/
├── nginx/
│   ├── nginx.conf      # http 级：MIME include、gzip、upstream、limit_req_zone
│   ├── default.conf    # HTTP 站点：监听 80，include snippets/site-locations.conf
│   ├── https.conf      # TLS 变体（与 default.conf 二选一）
│   ├── snippets/       # 共享安全头 / COI 头 / 站点路由片段（单一数据源）
│   ├── mime.types      # 官方表 + text/javascript mjs + application/octet-stream onnx
│   └── ssl/            # 自签证书样例（生产替换）
├── scripts/            # start-docker.ps1 / deploy.ps1
└── README.md
```

## 🔧 Compose 服务

| 服务 | 镜像 | 端口 | 说明 |
| --- | --- | --- | --- |
| `backend` | `mask-detection-backend:phase5` | `${BACKEND_BIND_HOST:-127.0.0.1}:${BACKEND_PORT:-5000}:5000` | 多阶段 slim 镜像（`python:3.11.11-slim-bookworm`），`--ws-max-size 8388608`，支持 `CORS_ORIGINS` / `MASK_API_KEY` 透传，默认仅绑定回环 |
| `edge-web` | `nginx:1.27.4-alpine` | `${HTTP_PORT:-8080}:80` | 静态包 + 反代；`depends_on: service_healthy` |

卷：

- `./logs:/app/logs`
- `./edge-web/dist:/usr/share/nginx/html:ro`
- `./deployment/nginx/{nginx.conf,default.conf,snippets/,mime.types}`（只读）
- TLS 时追加 `https.conf` 与 `ssl/`

## 🔒 TLS（可选）

```powershell
$env:HTTP_PORT='8080'
# 1) 生成/放置证书到 deployment/nginx/ssl/
# 2) 将 https.conf 挂成 /etc/nginx/conf.d/default.conf（不要和 default.conf 同时挂）
# 3) 发布 443:443
docker compose up -d
```

`https.conf` 已包含：80→443 301、HTTP/2、TLS1.2/1.3、HSTS、以及与 HTTP 站点一致的 COOP/COEP/CORP、MIME、缓存与 WS 代理。

## ✅ 验证

```powershell
# Nginx 语法（无本地 nginx 时用容器）
docker run --rm --add-host backend:127.0.0.1 ^
  -v "%cd%\deployment\nginx\nginx.conf:/etc/nginx/nginx.conf:ro" ^
  -v "%cd%\deployment\nginx\default.conf:/etc/nginx/conf.d/default.conf:ro" ^
  -v "%cd%\deployment\nginx\snippets:/etc/nginx/snippets:ro" ^
  -v "%cd%\deployment\nginx\mime.types:/etc/nginx/mime.types:ro" ^
  nginx:1.27.4-alpine nginx -t

# 编排校验
docker compose config

# 真实浏览器冒烟（需先启动 compose）
cd edge-web
node scripts/run-static-smoke.mjs --base-url=http://127.0.0.1:8080

# WebSocket 端到端（ping/pong + 一帧检测）
cd ..
node scripts/phase5_ws_smoke.mjs --url=ws://127.0.0.1:8080/ws
```

部署验证：`nginx -t` exit 0；静态冒烟 **21/21 PASS**；WS 冒烟 **4/4 PASS**；镜像健康检查 `model_loaded: true`，黄金样本 5 个检测框。

## 🐛 常见问题

1. **端口被占用**：`Bind for 0.0.0.0:8080 failed` → 设置 `HTTP_PORT`。
2. **Nginx 启动后 404**：没有先执行 `edge-web/npm run build:prod`，`dist/` 为空。
3. **模型 404**：确认 `dist/models/` 有两个 ONNX；`bundle-dist.mjs` 失败时不会留下半成品。
4. **WebSocket 502**：backend 未通过健康检查；`docker compose logs backend` 查看模型加载。
5. **镜像构建卡在 pip**：设置可达的 `PIP_INDEX_URL`，或预先配置 Docker 网络代理。

## 📚 相关文档

- [项目 README](../README.md)
