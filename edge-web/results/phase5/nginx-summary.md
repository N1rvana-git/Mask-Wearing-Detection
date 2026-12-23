# Phase 5 · Step 2 — Nginx production config hardening & validation

Environment: Windows 11 / PowerShell 5.1, Docker Desktop 29.7.2 (Linux containers),
`nginx:alpine` = nginx/1.31.10, image `sha256:b50897d5c7b1aa08067c3d90c5e8b3e47ec4e3c91c91446f67820228f7b41e34`.
Captured: 2026-11-24 (see each raw log for timestamps).

## 1. Files changed / created

| File | Status | Purpose |
| --- | --- | --- |
| `deployment/nginx/nginx.conf` | modified | http-level: single `include mime.types`, `types_hash_max_size`, gzip incl. `application/wasm`, single upstream + rate-limit zones, body-size defaults |
| `deployment/nginx/default.conf` | rewritten | HTTP site: static SPA/edge app, COOP/COEP, cache policy, API/WS reverse proxy, health, deny rules |
| `deployment/nginx/https.conf` | rewritten | TLS variant (80→443 redirect + 443 site with the same location set + HSTS) |
| `deployment/nginx/mime.types` | **new** | stock nginx table + `text/javascript mjs` + `application/octet-stream onnx` (wasm already present) |
| `edge-web/results/phase5/*.txt` | **new** | raw command outputs (see list below) |
| `edge-web/results/phase5/run-nginx-*.ps1` | **new** | reproducible smoke/probe scripts |

Nothing under `artifacts/`, `edge-web/dist/`, `docker-compose.yml` or `Dockerfile` was modified.

## 2. Header contract as served (verified by curl)

| Location | COOP / COEP / CORP | Cache-Control | Content-Type |
| --- | --- | --- | --- |
| `~* \.html$` (`/`, `/index.html`, `/harness.html`) | same-origin / require-corp / same-origin | `no-cache` | `text/html` |
| `^~ /assets/` | same-origin / require-corp / same-origin | `public, max-age=31536000, immutable` | `application/javascript`, `text/css` |
| `^~ /ort/` | same-origin / require-corp / same-origin | `public, max-age=2592000` | `text/javascript` (.mjs), `application/wasm` (.wasm) |
| `^~ /models/` | same-origin / require-corp / same-origin | `public, max-age=2592000` | `application/octet-stream` (.onnx) |
| `^~ /golden/` | same-origin / require-corp / same-origin | `no-store` | `application/json`, `image/jpeg` |
| `^~ /api/`, `= /api/detect`, `= /api/batch_detect` | **none** | inherited from backend | inherited |
| `= /ws`, `/ws/` | **none** | inherited | inherited |
| `= /health` | none | – | `text/plain` |

`/` uses `rewrite ^ /index.html last;` (not `try_files /index.html`) so that the
HTML location's isolation/cache headers actually apply; unknown paths 404 instead
of returning `index.html` with status 200.

## 3. Validation matrix

| # | Check | Command (full text inside each log) | Result | Raw log |
| --- | --- | --- | --- | --- |
| 1 | `nginx -t` HTTP site | exact task command (nginx.conf + default.conf + mime.types) | exit 0, "syntax is ok / test is successful" | `nginx-test.txt` |
| 2 | `nginx -t` TLS variant | same + https.conf as conf.d/default.conf + ssl dir | exit 0 | `nginx-test-https.txt` |
| 3 | HTTP header smoke :18080 | `run-nginx-http-smoke.ps1` | **120 assertions, 0 failed** | `nginx-headers.txt` |
| 4 | HTTPS header smoke :18081/:18443 | `run-nginx-https-smoke.ps1` | **62 assertions, 0 failed** | `nginx-headers-https.txt` |
| 5 | HTTP/2 (TLS) | `run-nginx-http2-probe.ps1` (curlimages/curl; Windows curl has no h2) | `HTTP/2 200`, `http_version=2` | `nginx-http2.txt` |
| 6 | MIME table delta vs stock | diff of image `/etc/nginx/mime.types` vs repo file | only mjs/onnx added (+ comment header) | `nginx-mime-types.txt` |
| 7 | Effective config | `docker exec … nginx -T` on the smoke container | single zones/upstream, all locations present | `nginx-effective-config.txt` |
| 8 | Tool versions | docker/nginx/image id | see log | `nginx-version.txt` |

Representative raw headers (full output in `nginx-headers.txt`):

```
### index via / (rewrite -> /index.html)
HTTP/1.1 200 OK
Content-Type: text/html
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
Cross-Origin-Resource-Policy: same-origin
Cache-Control: no-cache

### ORT loader .mjs
HTTP/1.1 200 OK
Content-Type: text/javascript
Cache-Control: public, max-age=2592000

### ORT threaded .wasm
HTTP/1.1 200 OK
Content-Type: application/wasm
Content-Encoding: gzip        (Accept-Encoding: gzip probe, 11,905,541 B -> 3,087,512 B on the wire)
Cache-Control: public, max-age=2592000

### API proxy (backend down -> 502)
HTTP/1.1 502 Bad Gateway
(no Cross-Origin-* headers)
```

WebSocket forwarding probe (`nginx-headers.txt`, section "WebSocket upgrade forwarding probe"):
the request received by a fake backend on `backend:5000` was

```
GET /ws HTTP/1.1
Host: 127.0.0.1
Upgrade: websocket
Connection: upgrade
X-Real-IP: 172.17.0.1
X-Forwarded-For: 172.17.0.1
X-Forwarded-Proto: http
```

## 4. Wiring the root agent must apply in docker-compose.yml (not touched here)

```yaml
  nginx:
    volumes:
      - ./deployment/nginx/nginx.conf:/etc/nginx/nginx.conf:ro
      - ./deployment/nginx/default.conf:/etc/nginx/conf.d/default.conf:ro
      - ./deployment/nginx/mime.types:/etc/nginx/mime.types:ro   # NEW: wasm/mjs/onnx
      - ./edge-web/dist:/usr/share/nginx/html:ro                 # NEW: replaces ./frontend
      - ./artifacts/edge:/usr/share/nginx/html/models:ro         # NEW: /models/
      - ./artifacts/golden:/usr/share/nginx/html/golden:ro       # NEW: /golden/
      - ./deployment/nginx/ssl:/etc/nginx/ssl:ro                 # only needed for https.conf
```

For TLS deployments, mount `https.conf` instead of `default.conf` as
`/etc/nginx/conf.d/default.conf` (never both). `default.conf` is HTTP-only so the
plain-HTTP `nginx -t` does not require cert files.

## 5. Residual risks / notes

1. **compose not yet updated** — with the current file, `/usr/share/nginx/html` still
   points at `./frontend`, `mime.types` is not mounted, and `/models/` + `/golden/`
   404. `edge-web/dist` contains no `models/` or `golden/` directories by design
   (they are read-only mounts of `artifacts/`).
2. **No real backend during smoke** — `/api/*` and `/ws` were verified on
   nginx-generated 502s plus the `nginx -T` dump (those locations contain no
   isolation headers). The 200-response header set should be re-checked in the
   compose E2E run with the FastAPI container up.
3. **WebSocket 101 not completed** — no backend; the probe only proves nginx forwards
   `GET /ws` with `Connection: upgrade`/`Upgrade: websocket` to `backend:5000`.
4. **CSP was extended** with `'wasm-unsafe-eval'` and `worker-src 'self' blob:`; the
   original CSP would block WebAssembly compilation / blob workers. Requires a
   browser E2E re-check (root agent / phase 5 browser workstream).
5. **HTTP/2** — `http2 on;` requires nginx ≥ 1.25.1 (image is 1.31.10). If the image
   is pinned older, use `listen 443 ssl http2;`.
6. **Body-size matrix** — http default lowered 200M → 20M (WS/base64 sane cap);
   `/api/detect` 50M, `/api/batch_detect` 200M, `/ws` 20M. Unknown endpoints under
   `/api/` now inherit 20M.
7. **Rate limiting** — zones defined once in nginx.conf (`api` 10r/s, `upload` 2r/s)
   and `limit_req_status 429` (was default 503). `/api/detect` and `/api/batch_detect`
   are exact-match locations; a trailing slash (`/api/detect/`) falls back to the
   generic `/api/` zone and 20M body cap.
8. **`location /ws/`** forwards the URI unchanged, so `/ws/foo` will 404 at FastAPI
   (only `/ws` exists). Kept for clients that append a path after upgrade.
9. **404/50x pages** — `error_page` directives removed because `edge-web/dist` ships
   neither `404.html` nor `50x.html`; nginx default error pages are used.
10. **HTTPS redirect** uses `$host` (port stripped), correct for the compose 80→443
    mapping; a non-443 TLS port would need `$http_host`.
11. While normalizing UTF-8, two pre-existing result files created by another
    workstream (`build-prod.txt`, `static-smoke-run.txt`) were re-encoded from
    UTF-16LE+BOM to UTF-8 (content unchanged, byte size halved).
