#!/usr/bin/env bash
set -euo pipefail

# VisionAssistant unified local + optional private Tailscale HTTPS launcher.
# Prevents duplicate servers, port conflicts, and orphaned processes via PID tracking.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
RUN_DIR="${REPO_ROOT}/.run"
PID_FILE="${RUN_DIR}/visionassistant.pids"
LOG_DIR="${RUN_DIR}/logs"

# Include macOS Tailscale App CLI and Homebrew in PATH automatically.
export PATH="/Applications/Tailscale.app/Contents/MacOS:/opt/homebrew/bin:/usr/local/bin:${PATH}"

BACKEND_HOST="${VISIONASSISTANT_BACKEND_HOST:-127.0.0.1}"
BACKEND_PORT="${VISIONASSISTANT_BACKEND_PORT:-8000}"
FRONTEND_HOST="${VISIONASSISTANT_FRONTEND_HOST:-127.0.0.1}"
FRONTEND_PORT="${VISIONASSISTANT_FRONTEND_PORT:-5500}"
USE_TAILSCALE="false"
CURRENCY_DEMO_MODE="false"

for arg in "$@"; do
  case "$arg" in
    --tailscale) USE_TAILSCALE="true" ;;
    --currency-demo) CURRENCY_DEMO_MODE="true" ;;
    --help|-h)
      echo "Usage: $0 [--tailscale] [--currency-demo]"
      echo "  Starts FastAPI backend (127.0.0.1:${BACKEND_PORT}) and same-origin PWA proxy (127.0.0.1:${FRONTEND_PORT})."
      echo "  --tailscale      Also expose private Tailnet HTTPS via 'tailscale serve' (requires Tailscale signed in)."
      echo "  --currency-demo  Explicitly opt in to experimental calibrated EfficientNet-B0 currency demo mode (thr=0.90)."
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 2
      ;;
  esac
done

mkdir -p "${RUN_DIR}" "${LOG_DIR}"

# Guard against duplicate managed instances
if [[ -f "${PID_FILE}" ]]; then
  while IFS='=' read -r name pid; do
    if [[ -n "${pid:-}" ]] && kill -0 "${pid}" 2>/dev/null; then
      echo "VisionAssistant appears to be running already (${name} pid ${pid})."
      echo "Run ./scripts/stop_visionassistant.sh first to restart cleanly."
      exit 1
    fi
  done < "${PID_FILE}"
  rm -f "${PID_FILE}"
fi

# Resolve Python interpreter (prefer agent venv if present)
PYTHON_BIN="${VISIONASSISTANT_PYTHON:-}"
if [[ -z "${PYTHON_BIN}" ]]; then
  if [[ -x "${HOME}/.venvs/visionassistant-agent/bin/python" ]]; then
    PYTHON_BIN="${HOME}/.venvs/visionassistant-agent/bin/python"
  elif [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
    PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
  else
    PYTHON_BIN="$(command -v python3)"
  fi
fi

# Check port availability before launching
"${PYTHON_BIN}" - "${BACKEND_HOST}" "${BACKEND_PORT}" "${FRONTEND_HOST}" "${FRONTEND_PORT}" <<'PY'
import socket, sys
for host, port_s in [(sys.argv[1], sys.argv[2]), (sys.argv[3], sys.argv[4])]:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if s.connect_ex((host, int(port_s))) == 0:
            print(f"ERROR: Port {host}:{port_s} is already in use.", file=sys.stderr)
            sys.exit(1)
PY

export AGENT_ENABLED="${AGENT_ENABLED:-true}"
export MODEL_WARMUP="${MODEL_WARMUP:-true}"
export OCR_LANGUAGES="${OCR_LANGUAGES:-en,hi,ta}"
export YOLO_DEVICE="${YOLO_DEVICE:-cpu}"
export VLM_PROVIDER="${VLM_PROVIDER:-auto}"
export AGENT_CLOUD_ALLOWED="${AGENT_CLOUD_ALLOWED:-false}"

if [[ "${CURRENCY_DEMO_MODE}" == "true" ]]; then
  CURRENCY_CKPT="${CURRENCY_MODEL_PATH:-${REPO_ROOT}/ml/models/currency_selected_v3_calibrated.pth}"
  if [[ ! -f "${CURRENCY_CKPT}" ]]; then
    echo "ERROR: Controlled currency demo checkpoint missing: ${CURRENCY_CKPT}" >&2
    exit 1
  fi
  export CURRENCY_ENABLED="true"
  export CURRENCY_MODEL_PATH="${CURRENCY_CKPT}"
  export CURRENCY_DEVICE="${CURRENCY_DEVICE:-mps}"
  export CURRENCY_CONFIDENCE_THRESHOLD="${CURRENCY_CONFIDENCE_THRESHOLD:-0.90}"
  echo "Controlled Experimental Currency Demo Mode ENABLED (model=$(basename "${CURRENCY_MODEL_PATH}"), device=${CURRENCY_DEVICE}, thr=${CURRENCY_CONFIDENCE_THRESHOLD})"
else
  export CURRENCY_ENABLED="${CURRENCY_ENABLED:-false}"
fi

# Automatically authorize active Tailscale HTTPS origin in CORS_ORIGINS so same-origin
# browser POSTs through Tailscale Serve + serve_frontend.py never hit 403 origin_denied.
BASE_CORS="${CORS_ORIGINS:-http://localhost:3000,http://127.0.0.1:3000,http://localhost:5173,http://127.0.0.1:5173,http://localhost:5500,http://127.0.0.1:5500}"
if command -v tailscale >/dev/null 2>&1 && tailscale status >/dev/null 2>&1; then
  TS_ORIGIN="$(tailscale serve status 2>/dev/null | grep -Eo 'https://[A-Za-z0-9._-]+' | head -n 1 || true)"
  if [[ -z "${TS_ORIGIN}" ]]; then
    TS_DNS="$(tailscale status --json 2>/dev/null | "${PYTHON_BIN}" -c 'import json,sys; d=json.load(sys.stdin); print((d.get("Self",{}).get("DNSName") or "").rstrip("."))' 2>/dev/null || true)"
    if [[ -n "${TS_DNS}" ]]; then
      TS_ORIGIN="https://${TS_DNS}"
    fi
  fi
  if [[ -n "${TS_ORIGIN}" && ",${BASE_CORS}," != *",${TS_ORIGIN},"* ]]; then
    BASE_CORS="${BASE_CORS},${TS_ORIGIN}"
  fi
fi
export CORS_ORIGINS="${BASE_CORS}"
echo "Authorized CORS_ORIGINS: ${CORS_ORIGINS}"

echo "Starting VisionAssistant backend on http://${BACKEND_HOST}:${BACKEND_PORT} ..."
(
  cd "${REPO_ROOT}"
  nohup "${PYTHON_BIN}" -m uvicorn backend.app.main:app \
    --host "${BACKEND_HOST}" \
    --port "${BACKEND_PORT}" \
    > "${LOG_DIR}/backend.log" 2>&1 &
  echo "backend=$!" >> "${PID_FILE}"
)

# Wait for backend readiness (model warm-up)
echo "Waiting for /health/ready (YOLO11n + Tesseract OCR + LangGraph warm-up) ..."
if ! "${PYTHON_BIN}" - "http://${BACKEND_HOST}:${BACKEND_PORT}/health/ready" <<'PY'
import json, sys, time, urllib.request
url = sys.argv[1]
for _ in range(120):
    try:
        with urllib.request.urlopen(url, timeout=3) as resp:
            data = json.loads(resp.read().decode())
            if resp.status == 200 and data.get("ready"):
                caps_currency = False
                try:
                    with urllib.request.urlopen(url.replace("/health/ready", "/api/v1/agent/capabilities"), timeout=2) as cr:
                        caps_currency = bool(json.loads(cr.read().decode()).get("currency"))
                except Exception:
                    pass
                print(f"Backend ready (agent_enabled={data.get('agent_enabled')}, detector={data.get('detector_warmed')}, ocr={data.get('ocr_reader_warmed')}, currency_demo={caps_currency}).")
                sys.exit(0)
    except Exception:
        pass
    time.sleep(0.5)
print("ERROR: Backend did not become ready within 60s. Check .run/logs/backend.log", file=sys.stderr)
sys.exit(1)
PY
then
  "${SCRIPT_DIR}/stop_visionassistant.sh" >/dev/null 2>&1 || true
  exit 1
fi

echo "Starting same-origin PWA + API reverse proxy on http://${FRONTEND_HOST}:${FRONTEND_PORT} ..."
(
  cd "${REPO_ROOT}"
  nohup "${PYTHON_BIN}" "${SCRIPT_DIR}/serve_frontend.py" \
    --host "${FRONTEND_HOST}" \
    --port "${FRONTEND_PORT}" \
    --proxy-api "http://${BACKEND_HOST}:${BACKEND_PORT}" \
    > "${LOG_DIR}/frontend.log" 2>&1 &
  echo "frontend=$!" >> "${PID_FILE}"
)

sleep 0.6
# Warm up local Ollama VLM in background so first real-device visual question avoids cold-load stall.
if [[ "${VLM_PROVIDER}" != "disabled" ]]; then
  "${PYTHON_BIN}" - <<'PY' >/dev/null 2>&1 &
import json, urllib.request
try:
    with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=1.0) as r:
        models = [m.get("name", "") for m in json.loads(r.read().decode()).get("models", [])]
    target = next((m for m in models if m.startswith("qwen2.5vl")), None)
    if target:
        req = urllib.request.Request(
            "http://127.0.0.1:11434/api/generate",
            data=json.dumps({"model": target, "prompt": "", "keep_alive": "15m"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        urllib.request.urlopen(req, timeout=20.0).read()
except Exception:
    pass
PY
fi
echo ""
echo "VisionAssistant is running:"
echo "  Local Desktop URL : http://${FRONTEND_HOST}:${FRONTEND_PORT}/"
echo "  Voice Launch URL  : http://${FRONTEND_HOST}:${FRONTEND_PORT}/voice"
echo "  Backend API Direct: http://${BACKEND_HOST}:${BACKEND_PORT}/health/ready"
echo "  Logs              : ${LOG_DIR}/backend.log, ${LOG_DIR}/frontend.log"

if [[ "${USE_TAILSCALE}" == "true" ]]; then
  if command -v tailscale >/dev/null 2>&1; then
    if tailscale status >/dev/null 2>&1; then
      tailscale serve --bg "http://${FRONTEND_HOST}:${FRONTEND_PORT}"
      TS_URL="$(tailscale serve status 2>/dev/null | grep -Eo 'https://[^ ]+' | head -n 1 || true)"
      if [[ -n "${TS_URL}" ]]; then
        echo "  Private Mobile HTTPS : ${TS_URL}"
        echo "  iPhone Shortcut URL  : ${TS_URL}/?launch=voice&source=siri"
      else
        echo "  Tailscale Serve configured. Run 'tailscale serve status' to view your private HTTPS URL."
      fi
    else
      echo "  Tailscale is installed but not signed in. Run 'tailscale up', then re-run with --tailscale."
    fi
  else
    echo "  Tailscale is not installed on this Mac. Install with 'brew install --cask tailscale' (or from Mac App Store),"
    echo "  sign in on both Mac and iPhone 16, enable HTTPS Certificates in Tailscale Admin Console, then run:"
    echo "    tailscale serve --bg http://${FRONTEND_HOST}:${FRONTEND_PORT}"
  fi
fi
