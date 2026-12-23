#!/usr/bin/env python
"""Hell-mode level 6: concurrent FastAPI WebSocket / health / batch abuse.

Starts the real backend in a subprocess, then runs:

  * 20 concurrent WebSocket clients mixing valid frames, truncated base64,
    invalid JSON, oversized payloads and abrupt mid-frame disconnects;
  * a /api/health probe every 100 ms for the whole storm;
  * an oversized multipart batch request;
  * a 1,000-operation mini-program backpressure fuzz run (Node).

Asserts:
  * /api/health returns 200 for 100 % of probes and P95 < 200 ms;
  * every valid /ws result carries image_shape and in-bounds boxes;
  * no uncaught server traceback (the process log is scanned);
  * the mini-program fuzz passes all 1,000 randomized operations.

Run:
    .venv\\Scripts\\python.exe scripts/hell_backend_chaos.py
    .venv\\Scripts\\python.exe scripts/hell_backend_chaos.py --port 5099 --out DIR
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import multiprocessing
import os
import random
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import websockets

ROOT = Path(__file__).resolve().parents[1]
VENV_PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
PYTHON = str(VENV_PYTHON if VENV_PYTHON.exists() else sys.executable)
SAMPLE = ROOT / "artifacts" / "golden_v2" / "sample.jpg"
NODE = "node"

HOST = "127.0.0.1"
DEFAULT_PORT = 5099
WS_CLIENTS = 20
HEALTH_INTERVAL_S = 0.1
# Deliberately configure a 1 MiB cap for the storm: it is stricter than the
# application default (8 MiB) and still sends payloads 20 % over the limit, while
# avoiding an 8 MiB UTF-8 allocation per client that would contaminate the
# health-latency measurement.
MAX_MESSAGE_BYTES = 1 * 1024 * 1024


def log(message: str) -> None:
    stamped = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    print(f"[{stamped}] {message}", flush=True)


def sample_data_url() -> str:
    raw = SAMPLE.read_bytes()
    return "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii")


async def http_get(host: str, port: int, path: str, timeout: float = 5.0) -> tuple[int, bytes, float]:
    started = time.perf_counter()
    reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout=timeout)
    try:
        request = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            "Accept: application/json\r\n"
            "Connection: close\r\n\r\n"
        )
        writer.write(request.encode("ascii"))
        await asyncio.wait_for(writer.drain(), timeout=timeout)
        raw = await asyncio.wait_for(reader.read(), timeout=timeout)
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass
    latency_ms = (time.perf_counter() - started) * 1000.0
    head, _, body = raw.partition(b"\r\n\r\n")
    status = 0
    if head:
        match = re.match(rb"HTTP/\d\.\d\s+(\d+)", head.split(b"\r\n", 1)[0])
        if match:
            status = int(match.group(1))
    return status, body, latency_ms


async def wait_for_backend(port: int, timeout_s: float = 120.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            status, body, _ = await http_get(HOST, port, "/api/health", timeout=3.0)
            if status == 200:
                payload = json.loads(body.decode("utf-8"))
                log(f"backend ready: {json.dumps(payload, ensure_ascii=False)}")
                return
        except Exception:
            pass
        await asyncio.sleep(0.25)
    raise RuntimeError("backend did not become healthy")


def health_probe_process(port: int, out_path: str, stop_event: Any) -> None:
    """Probe the server from a separate process every 100 ms.

    Running the probe in the same asyncio loop as 20 chatty WebSocket clients
    would measure the *client* scheduler under load, not the server. This child
    process opens a fresh HTTP connection per probe and writes one JSON line per
    sample, flushed immediately.
    """
    import requests

    with open(out_path, "w", encoding="utf-8") as handle:
        while not stop_event.is_set():
            started = time.perf_counter()
            try:
                response = requests.get(f"http://{HOST}:{port}/api/health", timeout=5)
                latency = (time.perf_counter() - started) * 1000.0
                try:
                    body = response.json()
                except Exception:
                    body = None
                row = {"status": response.status_code, "latencyMs": latency, "body": body}
            except Exception as exc:  # noqa: BLE001
                row = {"status": 0, "latencyMs": None, "error": repr(exc)}
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            stop_event.wait(HEALTH_INTERVAL_S)


def is_box_in_bounds(box: list[float], width: int, height: int) -> bool:
    if len(box) != 4:
        return False
    x1, y1, x2, y2 = (float(v) for v in box)
    return 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height


async def ws_session(
    index: int,
    port: int,
    data_url: str,
    results: list[dict[str, Any]],
    barrier: asyncio.Event,
) -> None:
    uri = f"ws://{HOST}:{port}/ws"
    record: dict[str, Any] = {
        "client": index,
        "sent": [],
        "normalResults": 0,
        "errors": [],
        "reconnects": 0,
        "outOfBounds": [],
        "missingImageShape": 0,
        "disconnects": 0,
    }
    await barrier.wait()
    try:
        async with websockets.connect(uri, open_timeout=30, max_size=None, close_timeout=5) as ws:
            await ws.send(json.dumps({"type": "ping"}))
            pong = json.loads(await asyncio.wait_for(ws.recv(), timeout=10))
            record["sent"].append("ping")
            if pong.get("type") != "pong":
                record["errors"].append(f"ping->{pong}")

            # Valid frames: 2 per client => 40 concurrent inferences.
            for frame_index in range(2):
                await ws.send(json.dumps({"type": "frame", "payload": data_url}))
                record["sent"].append(f"frame{frame_index}")
                reply = json.loads(await asyncio.wait_for(ws.recv(), timeout=60))
                if reply.get("type") != "result":
                    record["errors"].append(f"frame reply {reply}")
                    continue
                record["normalResults"] += 1
                shape = reply.get("image_shape")
                if not isinstance(shape, list) or len(shape) < 2:
                    record["missingImageShape"] += 1
                    continue
                height, width = int(shape[0]), int(shape[1])
                for detection in reply.get("detections") or []:
                    box = detection.get("bbox")
                    if not isinstance(box, list) or not is_box_in_bounds(box, width, height):
                        record["outOfBounds"].append(box)

            # Malformed JSON.
            await ws.send("this-is-not-json")
            record["sent"].append("invalid-json")
            reply = json.loads(await asyncio.wait_for(ws.recv(), timeout=10))
            if reply.get("error") != "INVALID_JSON":
                record["errors"].append(f"invalid-json reply {reply}")

            # Truncated / non-image Base64.
            await ws.send(json.dumps({"type": "frame", "payload": "data:image/jpeg;base64,AAAA"}))
            record["sent"].append("truncated-base64")
            reply = json.loads(await asyncio.wait_for(ws.recv(), timeout=10))
            if not str(reply.get("error", "")).startswith("INVALID_IMAGE"):
                record["errors"].append(f"truncated reply {reply}")

            # Only two clients send an 8.6 MiB payload; the server limit is 8 MiB.
            if index < 2:
                huge = {"type": "frame", "payload": "A" * (MAX_MESSAGE_BYTES + 250_000)}
                await ws.send(json.dumps(huge))
                record["sent"].append("oversized")
                try:
                    reply = json.loads(await asyncio.wait_for(ws.recv(), timeout=30))
                    if reply.get("error") != "PAYLOAD_TOO_LARGE":
                        record["errors"].append(f"oversized reply {reply}")
                    else:
                        record["oversizedRejected"] = "json"
                except websockets.exceptions.ConnectionClosed as exc:
                    # 1009 = message too big. The server's transport cap and the
                    # application cap are two valid enforcement layers; both
                    # reject the payload before inference.
                    if exc.code == 1009:
                        record["oversizedRejected"] = "close-1009"
                    else:
                        record["errors"].append(f"oversized closed with {exc.code}")
                if record.get("oversizedRejected"):
                    # The server intentionally closes this connection after a
                    # 1009/PAYLOAD_TOO_LARGE. Do not try to keep sending on it.
                    record["disconnects"] += 1
                    return

            # Abrupt mid-frame disconnect: no waiting for a result.
            if index % 3 == 0:
                await ws.send(json.dumps({"type": "frame", "payload": data_url}))
                record["sent"].append("abrupt-frame")
                await ws.close(code=1001, reason="chaos-mid-frame")
                record["disconnects"] += 1

        # Reconnect fuzz for a subset.
        if index < 5:
            async with websockets.connect(uri, open_timeout=15, max_size=None) as ws2:
                await ws2.send(json.dumps({"type": "ping"}))
                reply = json.loads(await asyncio.wait_for(ws2.recv(), timeout=10))
                record["reconnects"] += 1
                if reply.get("type") != "pong":
                    record["errors"].append(f"reconnect ping {reply}")
    except Exception as exc:  # noqa: BLE001
        record["errors"].append(f"exception: {type(exc).__name__}: {exc}")
    finally:
        results.append(record)


def run_backpressure_fuzz(out_dir: Path) -> dict[str, Any]:
    script = ROOT / "Web" / "tests" / "backpressure-fuzz.mjs"
    log(f"running mini-program backpressure fuzz: {script}")
    proc = subprocess.run(
        [NODE, str(script)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
    )
    (out_dir / "mini-backpressure-fuzz.stdout.log").write_text(proc.stdout, encoding="utf-8")
    (out_dir / "mini-backpressure-fuzz.stderr.log").write_text(proc.stderr, encoding="utf-8")
    log(proc.stdout.strip())
    if proc.stderr.strip():
        log(f"[fuzz stderr] {proc.stderr.strip()}")
    try:
        payload = json.loads(proc.stdout)
    except Exception:
        payload = {"passed": False, "parseError": proc.stdout[-2000:]}
    payload["exitCode"] = proc.returncode
    return payload


def oversized_batch_check(port: int, out_dir: Path) -> dict[str, Any]:
    """POST 17 files (limit 16) and require HTTP 413 without loading the model."""
    import requests

    url = f"http://{HOST}:{port}/api/batch_detect"
    files = [("images", (f"f{i}.jpg", b"\xff\xd8\xff\xd9", "image/jpeg")) for i in range(17)]
    try:
        response = requests.post(url, files=files, timeout=30)
        payload = {
            "status": response.status_code,
            "body": response.text[:500],
            "passed": response.status_code == 413,
        }
    except Exception as exc:  # noqa: BLE001
        payload = {"status": 0, "error": repr(exc), "passed": False}
    (out_dir / "oversized-batch.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


async def run_async(port: int, out_dir: Path) -> dict[str, Any]:
    data_url = sample_data_url()
    ws_results: list[dict[str, Any]] = []
    barrier = asyncio.Event()
    ws_tasks = [
        asyncio.create_task(ws_session(i, port, data_url, ws_results, barrier))
        for i in range(WS_CLIENTS)
    ]
    await asyncio.sleep(0.5)
    barrier.set()
    started = time.perf_counter()
    await asyncio.gather(*ws_tasks)
    storm_seconds = time.perf_counter() - started
    await asyncio.sleep(1.0)

    normalized = []
    for row in ws_results:
        if not isinstance(row, dict):
            continue
        record = dict(row)
        if isinstance(record.get("sent"), list):
            record["sent"] = list(record["sent"])
        normalized.append(record)

    total_normal = sum(int(row.get("normalResults", 0)) for row in normalized)
    total_oob = sum(len(row.get("outOfBounds", [])) for row in normalized)
    missing_shape = sum(int(row.get("missingImageShape", 0)) for row in normalized)
    ws_errors = [error for row in normalized for error in row.get("errors", [])]

    return {
        "stormSeconds": storm_seconds,
        "clients": WS_CLIENTS,
        "normalFrameResults": total_normal,
        "missingImageShape": missing_shape,
        "outOfBoundsBoxes": total_oob,
        "wsErrors": ws_errors,
        "wsResults": normalized,
    }


def collect_health(probe_path: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    if probe_path.exists():
        for line in probe_path.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    latencies = [row["latencyMs"] for row in rows if row.get("latencyMs") is not None]
    statuses = [row["status"] for row in rows]
    health_p95 = (
        statistics.quantiles(latencies, n=20)[-1] if len(latencies) >= 20 else max(latencies or [0])
    )
    return {
        "probes": len(rows),
        "status200": statuses.count(200),
        "statusDistribution": {str(code): statuses.count(code) for code in sorted(set(statuses))},
        "p95Ms": health_p95,
        "maxMs": max(latencies or [0]),
        "meanMs": statistics.mean(latencies) if latencies else None,
        "samples": rows[:5] + rows[-5:],
    }


def scan_server_log(log_text: str) -> list[str]:
    patterns = [
        "Traceback (most recent call last)",
        "Exception in ASGI application",
        "Task exception was never retrieved",
        "RuntimeError: Cannot call \"send\" once a close message has been sent",
    ]
    return [line for line in log_text.splitlines() if any(pattern in line for pattern in patterns)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--out", default=None)
    parser.add_argument("--keep-server", action="store_true")
    args = parser.parse_args()

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = Path(args.out) if args.out else ROOT / "edge-web" / "results" / f"hell-backend-chaos-{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    server_stdout = out_dir / "uvicorn.stdout.log"
    server_stderr = out_dir / "uvicorn.stderr.log"
    result_path = out_dir / "backend-chaos.json"

    env = os.environ.copy()
    env.update(
        {
            "MASK_INFERENCE_CONCURRENCY": "3",
            "MASK_WS_MAX_MESSAGE_BYTES": str(MAX_MESSAGE_BYTES),
            "MASK_BATCH_MAX_FILES": "16",
            "MASK_UPLOAD_MAX_BYTES": str(12 * 1024 * 1024),
            "CORS_ORIGINS": "http://127.0.0.1:5000,http://localhost:5000",
            "PYTHONUNBUFFERED": "1",
        }
    )
    log(f"starting backend on {HOST}:{args.port}")
    with server_stdout.open("w", encoding="utf-8") as stdout, server_stderr.open("w", encoding="utf-8") as stderr:
        proc = subprocess.Popen(
            [
                PYTHON,
                "-m",
                "uvicorn",
                "backend.app:app",
                "--host",
                HOST,
                "--port",
                str(args.port),
                "--log-level",
                "info",
            ],
            cwd=str(ROOT),
            env=env,
            stdout=stdout,
            stderr=stderr,
        )
        try:
            asyncio.run(wait_for_backend(args.port))
            probe_path = out_dir / "health-probes.jsonl"
            ctx = multiprocessing.get_context("spawn")
            stop_probe = ctx.Event()
            probe_proc = ctx.Process(
                target=health_probe_process,
                args=(args.port, str(probe_path), stop_probe),
                daemon=True,
            )
            probe_proc.start()
            try:
                async_result = asyncio.run(run_async(args.port, out_dir))
            finally:
                time.sleep(0.4)
                stop_probe.set()
                probe_proc.join(timeout=10)
                if probe_proc.is_alive():
                    probe_proc.terminate()
                    probe_proc.join(timeout=5)
            async_result["health"] = collect_health(probe_path)
            batch_result = oversized_batch_check(args.port, out_dir)
            fuzz_result = run_backpressure_fuzz(out_dir)
        finally:
            if not args.keep_server:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
            stdout.flush()
            stderr.flush()

    stdout_text = server_stdout.read_text(encoding="utf-8", errors="replace")
    stderr_text = server_stderr.read_text(encoding="utf-8", errors="replace")
    log_text = stdout_text + "\n" + stderr_text
    bad_log_lines = scan_server_log(log_text)

    health = async_result["health"]
    checks = {
        "health_all_200": health["status200"] == health["probes"] and health["probes"] > 0,
        "health_p95_lt_200ms": health["p95Ms"] < 200.0,
        "ws_image_shape_present": async_result["missingImageShape"] == 0,
        "ws_boxes_in_bounds": async_result["outOfBoundsBoxes"] == 0,
        "ws_normal_results_positive": async_result["normalFrameResults"] > 0,
        "ws_no_unexpected_errors": len(async_result["wsErrors"]) == 0,
        "batch_limit_413": bool(batch_result.get("passed")),
        "server_no_uncaught_traceback": len(bad_log_lines) == 0,
        "mini_backpressure_fuzz_1000": bool(
            fuzz_result.get("passed") and fuzz_result.get("iterations") == 1000
        ),
    }
    payload = {
        "level": 6,
        "startedAt": datetime.now().isoformat(),
        "port": args.port,
        "storm": async_result,
        "oversizedBatch": batch_result,
        "miniBackpressureFuzz": fuzz_result,
        "serverLogScan": {"badLines": bad_log_lines, "clean": len(bad_log_lines) == 0},
        "checks": checks,
        "passed": all(checks.values()),
        "artifacts": {
            "serverStdout": str(server_stdout),
            "serverStderr": str(server_stderr),
            "result": str(result_path),
        },
    }
    result_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    log("")
    log("===== level 6 checks =====")
    for name, ok in checks.items():
        log(f"  {'PASS' if ok else 'FAIL'}  {name}")
    log(
        f"health: probes={health['probes']} 200={health['status200']} p95={health['p95Ms']:.2f} ms "
        f"max={health['maxMs']:.2f} ms"
    )
    log(
        f"ws: clients={WS_CLIENTS} normalResults={async_result['normalFrameResults']} "
        f"missingShape={async_result['missingImageShape']} outOfBounds={async_result['outOfBoundsBoxes']} "
        f"errors={len(async_result['wsErrors'])} storm={async_result['stormSeconds']:.2f}s"
    )
    log(f"server uncaught traceback lines: {len(bad_log_lines)}")
    log(f"result JSON: {result_path}")
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
