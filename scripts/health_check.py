#!/usr/bin/env python3
"""VisionAssistant Reproducible Local Health Check (Phase L18).

Verifies Python environment, Node.js, ML model files, Tesseract OCR, Ollama local VLM
readiness (`qwen2.5vl:3b`), free disk space (>= 15 GB), safe defaults, and optional live
backend/frontend endpoints. Makes zero modifications to the system or repository.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import socket
import subprocess
import sys
import urllib.error
import urllib.request
from typing import Any

REPO = pathlib.Path(__file__).resolve().parents[1]
MIN_FREE_DISK_GB = 15.0


def _resolve_models_dir() -> pathlib.Path:
    local_dir = REPO / "ml/models"
    if (local_dir / "yolo11n.pt").is_file():
        return local_dir
    sibling = REPO.parent / "Visionassistant-minor/ml/models"
    if (sibling / "yolo11n.pt").is_file():
        return sibling
    return local_dir


def _check_ollama(host: str, expected_model: str) -> dict[str, Any]:
    url = f"{host.rstrip('/')}/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=2.5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = [m.get("name", "") for m in data.get("models", []) if isinstance(m, dict)]
        has_model = any(m == expected_model or m.startswith(expected_model.split(":")[0]) for m in models)
        return {
            "ok": has_model,
            "reachable": True,
            "expected_model": expected_model,
            "installed_models": models,
            "detail": f"Model {expected_model} ready" if has_model else f"Ollama reachable, but {expected_model} not installed",
        }
    except Exception as exc:
        return {
            "ok": False,
            "reachable": False,
            "expected_model": expected_model,
            "installed_models": [],
            "detail": f"Ollama unreachable at {host}: {exc}",
        }


def _check_port(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def _check_http_json(url: str) -> dict[str, Any]:
    try:
        with urllib.request.urlopen(url, timeout=3.0) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            return {"ok": resp.status == 200, "status": resp.status, "body": body}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def run_health_check(
    *,
    backend_host: str = "127.0.0.1",
    backend_port: int = 8000,
    frontend_host: str = "127.0.0.1",
    frontend_port: int = 5500,
    ollama_host: str = "http://127.0.0.1:11434",
    vlm_model: str = "qwen2.5vl:3b",
) -> dict[str, Any]:
    checks: dict[str, dict[str, Any]] = {}

    # 1. Python & key packages
    required_pkgs = ("fastapi", "uvicorn", "PIL", "cv2", "ultralytics", "tesserocr", "langgraph")
    missing_pkgs = []
    for pkg in required_pkgs:
        try:
            __import__(pkg)
        except Exception:
            missing_pkgs.append(pkg)
    checks["python_env"] = {
        "ok": len(missing_pkgs) == 0,
        "python": sys.executable,
        "version": sys.version.split()[0],
        "missing_packages": missing_pkgs,
    }

    # 2. Node.js
    node_path = shutil.which("node")
    node_ver = None
    if node_path:
        try:
            node_ver = subprocess.check_output([node_path, "--version"], text=True, timeout=3).strip()
        except Exception:
            node_ver = None
    checks["node"] = {"ok": bool(node_ver), "path": node_path, "version": node_ver}

    # 3. ML assets & native OCR (tesserocr bundles libtesseract; CLI binary is optional)
    models_dir = _resolve_models_dir()
    yolo_path = pathlib.Path(os.environ.get("YOLO_MODEL_PATH") or (models_dir / "yolo11n.pt"))
    ocr_dir = pathlib.Path(os.environ.get("OCR_MODEL_DIR") or (models_dir / "ocr"))
    tess_bin = shutil.which("tesseract") or ("/opt/homebrew/bin/tesseract" if pathlib.Path("/opt/homebrew/bin/tesseract").is_file() else None)
    try:
        import tesserocr  # type: ignore
        tesserocr_ver = getattr(tesserocr, "__version__", "installed")
        tesserocr_ok = True
    except Exception:
        tesserocr_ver = None
        tesserocr_ok = False
    ocr_files = {lang: (ocr_dir / f"{lang}.traineddata").is_file() for lang in ("eng", "hin", "tam")}
    checks["ml_assets"] = {
        "ok": yolo_path.is_file() and tesserocr_ok and all(ocr_files.values()),
        "yolo_model": str(yolo_path),
        "yolo_present": yolo_path.is_file(),
        "tesserocr": tesserocr_ver,
        "tesseract_cli_optional": tess_bin,
        "ocr_dir": str(ocr_dir),
        "ocr_traineddata": ocr_files,
    }

    # 4. Free storage (>= 15 GB policy)
    usage = shutil.disk_usage(REPO)
    free_gb = round(usage.free / (1024 ** 3), 2)
    checks["storage"] = {
        "ok": free_gb >= MIN_FREE_DISK_GB,
        "free_gb": free_gb,
        "minimum_required_gb": MIN_FREE_DISK_GB,
    }

    # 5. Local Ollama VLM
    checks["ollama_vlm"] = _check_ollama(ollama_host, vlm_model)

    # 6. Safe security defaults check
    currency_enabled = os.environ.get("CURRENCY_ENABLED", "false").lower() == "true"
    cloud_allowed = os.environ.get("AGENT_CLOUD_ALLOWED", "false").lower() == "true"
    loopback_ollama = ollama_host.startswith(("http://127.0.0.1", "http://localhost"))
    checks["safety_defaults"] = {
        "ok": (not currency_enabled) and (not cloud_allowed) and loopback_ollama,
        "currency_enabled": currency_enabled,
        "agent_cloud_allowed": cloud_allowed,
        "loopback_vlm_only": loopback_ollama,
    }

    # 7. Live server status (informational — OK whether stopped or healthy)
    backend_listening = _check_port(backend_host, backend_port)
    frontend_listening = _check_port(frontend_host, frontend_port)
    live_info: dict[str, Any] = {
        "backend_listening": backend_listening,
        "frontend_listening": frontend_listening,
    }
    if backend_listening:
        live_info["health_ready"] = _check_http_json(f"http://{backend_host}:{backend_port}/health/ready")
        live_info["agent_capabilities"] = _check_http_json(
            f"http://{backend_host}:{backend_port}/api/v1/agent/capabilities"
        )
    checks["live_services"] = {
        "ok": True if not backend_listening else bool(live_info["health_ready"].get("ok")),
        **live_info,
    }

    core_ready = all(
        checks[k]["ok"] for k in ("python_env", "node", "ml_assets", "storage", "safety_defaults")
    )
    full_vlm_ready = core_ready and checks["ollama_vlm"]["ok"]
    return {
        "core_ready": core_ready,
        "full_vlm_ready": full_vlm_ready,
        "checks": checks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="VisionAssistant reproducible local health check.")
    parser.add_argument("--json", action="store_true", help="Output JSON report.")
    parser.add_argument("--require-vlm", action="store_true", help="Exit non-zero if local Ollama VLM is unavailable.")
    args = parser.parse_args()

    report = run_health_check(
        backend_host=os.environ.get("BACKEND_HOST", "127.0.0.1"),
        backend_port=int(os.environ.get("BACKEND_PORT", "8000")),
        frontend_host=os.environ.get("FRONTEND_HOST", "127.0.0.1"),
        frontend_port=int(os.environ.get("FRONTEND_PORT", "5500")),
        ollama_host=os.environ.get("VLM_OLLAMA_HOST", "http://127.0.0.1:11434"),
        vlm_model=os.environ.get("VLM_MODEL", "qwen2.5vl:3b"),
    )

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print("=== VisionAssistant Health Check ===")
        for name, item in report["checks"].items():
            badge = "PASS" if item["ok"] else "WARN"
            print(f"  [{badge}] {name}: {json.dumps({k: v for k, v in item.items() if k != 'body'})}")
        print(f"Summary: core_ready={report['core_ready']} | full_vlm_ready={report['full_vlm_ready']}")

    if not report["core_ready"]:
        return 1
    if args.require_vlm and not report["full_vlm_ready"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
