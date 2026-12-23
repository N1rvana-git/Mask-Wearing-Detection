#!/usr/bin/env python3
"""Phase 5 - prove the FastAPI fallback boots and detects with ONNX only.

The script is deliberately standard-library only so it can run inside the
slim inference environment (no pytest/httpx required). It:

  1. checks the target interpreter's optional dependency closure
     (`torch`/`ultralytics` must be absent with `--expect-no-torch`);
  2. starts `uvicorn backend.app:app` on a test port;
  3. waits for `/api/health` with `model_loaded: true`;
  4. reads `/api/model/info` (must be the ONNX path);
  5. posts `artifacts/golden_v2/sample.jpg` to `/api/detect_base64` and asserts a
     real detection result;
  6. stops the server and writes a JSON + text report under
     `edge-web/results/phase5/`.

Usage:
  python scripts/phase5_inference_smoke.py --expect-no-torch
  python scripts/phase5_inference_smoke.py --python .venv-inference/Scripts/python.exe
"""
from __future__ import annotations

import argparse
import base64
import importlib.util
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "edge-web" / "results" / "phase5"
SAMPLE = PROJECT_ROOT / "artifacts" / "golden_v2" / "sample.jpg"


def http_json(url: str, payload: dict | None = None, timeout: float = 10.0) -> dict:
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def wait_for_health(base_url: str, timeout_s: float) -> dict:
    deadline = time.time() + timeout_s
    last_error = "not started"
    while time.time() < deadline:
        try:
            health = http_json(f"{base_url}/api/health", timeout=5)
            if health.get("model_loaded") is True:
                return health
            last_error = f"model_loaded={health.get('model_loaded')}"
        except Exception as exc:  # noqa: BLE001 - server may still be booting
            last_error = str(exc)
        time.sleep(0.5)
    raise TimeoutError(f"backend did not become healthy in {timeout_s}s: {last_error}")


def module_state(python: str, name: str) -> bool:
    code = (
        "import importlib.util, sys; "
        f"print('present' if importlib.util.find_spec({name!r}) is not None else 'absent')"
    )
    result = subprocess.run([python, "-c", code], capture_output=True, text=True, timeout=60)
    return result.stdout.strip() == "present"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--python",
        default=None,
        help="Interpreter to smoke-test; default sys.executable (or the sibling .venv-inference for --expect-no-torch).",
    )
    parser.add_argument("--port", type=int, default=5099)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--expect-no-torch", action="store_true")
    parser.add_argument(
        "--output-dir",
        default=str(RESULTS_DIR),
        help="Where to write the JSON/text/server log (default: edge-web/results/phase5).",
    )
    args = parser.parse_args()

    if args.python is None:
        if args.expect_no_torch:
            # The documented command runs this harness from the training venv;
            # the --expect-no-torch target is the sibling inference-only venv.
            sibling = PROJECT_ROOT / (
                ".venv-inference/Scripts/python.exe" if os.name == "nt" else ".venv-inference/bin/python"
            )
            args.python = str(sibling) if sibling.is_file() else sys.executable
        else:
            args.python = sys.executable

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")
    python = str(Path(args.python).resolve())
    base_url = f"http://127.0.0.1:{args.port}"
    server_log_path = output_dir / f"inference-smoke-server-{stamp}.log"
    checks: list[dict] = []
    details: dict = {}

    def push(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    torch_present = module_state(python, "torch")
    ultralytics_present = module_state(python, "ultralytics")
    ort_present = module_state(python, "onnxruntime")
    details["interpreter"] = {
        "python": python,
        "version": subprocess.run([python, "--version"], capture_output=True, text=True).stdout.strip(),
        "torch": torch_present,
        "ultralytics": ultralytics_present,
        "onnxruntime": ort_present,
    }
    push("ONNX Runtime is importable", ort_present, str(ort_present))
    if args.expect_no_torch:
        push("torch is NOT installed", not torch_present, str(torch_present))
        push("ultralytics is NOT installed", not ultralytics_present, str(ultralytics_present))

    if not SAMPLE.is_file():
        raise SystemExit(f"missing golden sample: {SAMPLE}")

    env = dict(os.environ)
    env["PYTHONPATH"] = str(PROJECT_ROOT)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    log_handle = server_log_path.open("w", encoding="utf-8", errors="replace")
    server = subprocess.Popen(
        [python, "-m", "uvicorn", "backend.app:app", "--host", "127.0.0.1", "--port", str(args.port)],
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
    )

    try:
        health = wait_for_health(base_url, args.timeout)
        details["health"] = health
        push("/api/health model_loaded", health.get("model_loaded") is True, str(health))

        info = http_json(f"{base_url}/api/model/info", timeout=30)
        details["model_info"] = info
        push(
            "/api/model/info reports ONNX runtime",
            str(info.get("model_type", "")).upper() == "ONNX",
            str(info),
        )
        push(
            "model input is the frozen 640x640 tensor",
            info.get("input_shape") in ([1, 3, 640, 640], ["batch", 3, 640, 640]),
            str(info.get("input_shape")),
        )

        payload = base64.b64encode(SAMPLE.read_bytes()).decode("ascii")
        result = http_json(f"{base_url}/api/detect_base64", {"image": payload}, timeout=120)
        details["detect"] = {
            "success": result.get("success"),
            "detection_count": result.get("detection_count"),
            "inference_time": result.get("inference_time"),
            "detections": result.get("detections"),
        }
        push("POST /api/detect_base64 succeeds", result.get("success") is True, str(result.get("success")))
        push(
            "real golden image produced detections",
            int(result.get("detection_count") or 0) >= 1,
            f"{result.get('detection_count')} detections",
        )
        push(
            "detection payload carries boxes + classes",
            all(d.get("bbox") and d.get("class_name") for d in (result.get("detections") or [])),
            f"{len(result.get('detections') or [])} boxes",
        )
    finally:
        server.terminate()
        try:
            server.wait(timeout=20)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait(timeout=10)
        log_handle.close()

    details["server_log"] = str(server_log_path)
    details["server_exit_code"] = server.returncode
    failed = [check for check in checks if not check["ok"]]
    report = {
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "checks": checks,
        "details": details,
        "passed": not failed,
    }
    json_path = output_dir / f"phase5-inference-smoke-{stamp}.json"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = ["=== inference-only backend smoke ==="]
    lines.append(f"python  : {details['interpreter']['version']} ({python})")
    lines.append(
        "modules : torch={torch} ultralytics={ultralytics} onnxruntime={ort}".format(
            torch=torch_present, ultralytics=ultralytics_present, ort=ort_present
        )
    )
    lines.append("")
    for check in checks:
        lines.append(f"{'PASS' if check['ok'] else 'FAIL'}  {check['name']}  ({check['detail']})")
    lines.append("")
    lines.append(f"result  : {'PASS' if not failed else 'FAIL'} ({len(checks) - len(failed)}/{len(checks)})")
    lines.append(f"server  : exit={server.returncode} log={server_log_path}")
    text = "\n".join(lines)
    print(text)
    (output_dir / f"phase5-inference-smoke-{stamp}.txt").write_text(text + "\n", encoding="utf-8")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
