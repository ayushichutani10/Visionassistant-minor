#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="standard"
WARMUP_VLM="false"

usage() {
  cat <<'EOF'
Usage: ./scripts/run_full_app_local.sh [--mode MODE] [--warmup-vlm]

Modes:
  standard     Backend + Frontend with auto local VLM (default, recommended)
  full         Backend + Frontend with local Ollama VLM required & pre-warmed
  lightweight  Backend + Frontend with YOLO + OCR only (VLM disabled for low RAM)
  dev          Same as standard with DEBUG logging enabled
  backend      Backend API server only
  frontend     Frontend static server only

Environment overrides:
  BACKEND_HOST (127.0.0.1)  BACKEND_PORT (8000)
  FRONTEND_HOST (127.0.0.1) FRONTEND_PORT (5500)
  VLM_MODEL (qwen2.5vl:3b)  VLM_OLLAMA_HOST (http://127.0.0.1:11434)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      MODE="${2:-standard}"
      shift 2
      ;;
    --warmup-vlm)
      WARMUP_VLM="true"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "$MODE" in
  standard|full|lightweight|dev|backend|frontend) ;;
  *)
    echo "Invalid mode '$MODE'. Use standard, full, lightweight, dev, backend, or frontend." >&2
    exit 2
    ;;
esac

PYTHON_BIN="${PYTHON_BIN:-$HOME/.venvs/visionassistant-agent/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
fi
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Error: Could not find Python environment at ~/.venvs/visionassistant-agent or .venv." >&2
  exit 1
fi

BACKEND_HOST="${BACKEND_HOST:-127.0.0.1}"
BACKEND_PORT="${BACKEND_PORT:-8000}"
FRONTEND_HOST="${FRONTEND_HOST:-127.0.0.1}"
FRONTEND_PORT="${FRONTEND_PORT:-5500}"

# Resolve local model assets (supports both primary repo and sibling integration worktree).
DEFAULT_MODELS_DIR="$ROOT_DIR/ml/models"
if [[ ! -f "$DEFAULT_MODELS_DIR/yolo11n.pt" && -f "$ROOT_DIR/../Visionassistant-minor/ml/models/yolo11n.pt" ]]; then
  DEFAULT_MODELS_DIR="$(cd "$ROOT_DIR/../Visionassistant-minor/ml/models" && pwd)"
fi

export PYTHON_DOTENV_DISABLED=1
export PYTHONDONTWRITEBYTECODE=1
export LANGSMITH_TRACING=false
export LANGCHAIN_TRACING_V2=false
export MODEL_WARMUP="${MODEL_WARMUP:-true}"
export AGENT_ENABLED="${AGENT_ENABLED:-true}"
export AGENT_PLANNER_PROVIDER="${AGENT_PLANNER_PROVIDER:-deterministic}"
export AGENT_CLOUD_ALLOWED=false
export CURRENCY_ENABLED=false
export VLM_MODEL="${VLM_MODEL:-qwen2.5vl:3b}"
export VLM_OLLAMA_HOST="${VLM_OLLAMA_HOST:-http://127.0.0.1:11434}"
export YOLO_MODEL_PATH="${YOLO_MODEL_PATH:-$DEFAULT_MODELS_DIR/yolo11n.pt}"
export OCR_MODEL_DIR="${OCR_MODEL_DIR:-$DEFAULT_MODELS_DIR/ocr}"
export CORS_ORIGINS="${CORS_ORIGINS:-http://${FRONTEND_HOST}:${FRONTEND_PORT},http://localhost:${FRONTEND_PORT},http://localhost:5173,http://localhost:3000}"

if [[ "$MODE" == "lightweight" ]]; then
  export VLM_PROVIDER="disabled"
elif [[ "$MODE" == "full" ]]; then
  export VLM_PROVIDER="ollama"
  WARMUP_VLM="true"
else
  export VLM_PROVIDER="${VLM_PROVIDER:-auto}"
fi

UVICORN_LOG_LEVEL="info"
if [[ "$MODE" == "dev" ]]; then
  UVICORN_LOG_LEVEL="debug"
fi

START_BACKEND="true"
START_FRONTEND="true"
[[ "$MODE" == "backend" ]] && START_FRONTEND="false"
[[ "$MODE" == "frontend" ]] && START_BACKEND="false"

# Preflight 1: Verify local ML models when starting backend
if [[ "$START_BACKEND" == "true" ]]; then
  if [[ ! -f "$YOLO_MODEL_PATH" ]]; then
    echo "Error: YOLO weights not found at $YOLO_MODEL_PATH" >&2
    exit 1
  fi
  for lang_file in eng.traineddata hin.traineddata tam.traineddata; do
    if [[ ! -f "$OCR_MODEL_DIR/$lang_file" ]]; then
      echo "Warning: Missing OCR language data $OCR_MODEL_DIR/$lang_file" >&2
    fi
  done
fi

# Preflight 2: Verify required ports are free
"$PYTHON_BIN" -B -c "
import socket, sys
checks = []
if '$START_BACKEND' == 'true':
    checks.append(('$BACKEND_HOST', $BACKEND_PORT, 'backend'))
if '$START_FRONTEND' == 'true':
    checks.append(('$FRONTEND_HOST', $FRONTEND_PORT, 'frontend'))
for host, port, label in checks:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if s.connect_ex((host, port)) == 0:
            print(f'Error: {label} port {host}:{port} is already in use. Stop the existing process or override BACKEND_PORT / FRONTEND_PORT.', file=sys.stderr)
            sys.exit(1)
"

# Optional VLM warm-up so the first user visual question avoids cold-load latency
if [[ "$START_BACKEND" == "true" && "$WARMUP_VLM" == "true" && "$VLM_PROVIDER" != "disabled" ]]; then
  echo "Pre-warming local VLM (${VLM_MODEL}) at ${VLM_OLLAMA_HOST}..."
  if ! curl -sf -m 45 "${VLM_OLLAMA_HOST}/api/generate" -d "{\"model\":\"${VLM_MODEL}\",\"keep_alive\":\"10m\"}" >/dev/null; then
    echo "Warning: Could not pre-warm ${VLM_MODEL} at ${VLM_OLLAMA_HOST}. Start Ollama with 'ollama serve' or use --mode lightweight." >&2
  fi
fi

BACKEND_PID=""
FRONTEND_PID=""

cleanup() {
  echo ""
  echo "Shutting down VisionAssistant local servers..."
  if [[ -n "$FRONTEND_PID" ]] && kill -0 "$FRONTEND_PID" 2>/dev/null; then
    kill "$FRONTEND_PID" 2>/dev/null || true
    wait "$FRONTEND_PID" 2>/dev/null || true
  fi
  if [[ -n "$BACKEND_PID" ]] && kill -0 "$BACKEND_PID" 2>/dev/null; then
    kill "$BACKEND_PID" 2>/dev/null || true
    wait "$BACKEND_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

cd "$ROOT_DIR"

if [[ "$START_BACKEND" == "true" ]]; then
  echo "Starting VisionAssistant backend (${MODE}) on http://${BACKEND_HOST}:${BACKEND_PORT}..."
  "$PYTHON_BIN" -B -m uvicorn backend.app.main:app \
    --host "$BACKEND_HOST" \
    --port "$BACKEND_PORT" \
    --workers 1 \
    --log-level "$UVICORN_LOG_LEVEL" \
    --no-access-log &
  BACKEND_PID=$!
fi

if [[ "$START_FRONTEND" == "true" ]]; then
  echo "Starting VisionAssistant frontend (${MODE}) on http://${FRONTEND_HOST}:${FRONTEND_PORT}..."
  "$PYTHON_BIN" -B "$ROOT_DIR/scripts/serve_frontend.py" \
    --host "$FRONTEND_HOST" \
    --port "$FRONTEND_PORT" \
    --directory "$ROOT_DIR/frontend" &
  FRONTEND_PID=$!
fi

# Preflight 3: Wait for started services to report healthy
"$PYTHON_BIN" -B -c "
import time, urllib.request, sys
deadline = time.monotonic() + 45.0
need_b = '$START_BACKEND' == 'true'
need_f = '$START_FRONTEND' == 'true'
while time.monotonic() < deadline:
    try:
        ok_b = True
        ok_f = True
        if need_b:
            with urllib.request.urlopen('http://${BACKEND_HOST}:${BACKEND_PORT}/health/ready', timeout=2) as r1:
                ok_b = (r1.status == 200)
        if need_f:
            with urllib.request.urlopen('http://${FRONTEND_HOST}:${FRONTEND_PORT}/index.html', timeout=2) as r2:
                ok_f = (r2.status == 200)
        if ok_b and ok_f:
            print('Health check PASSED.')
            sys.exit(0)
    except Exception:
        time.sleep(0.3)
print('Warning: Services did not report ready within 45s; check server output above.', file=sys.stderr)
"

echo ""
echo "================================================================"
echo "VisionAssistant Local Companion Ready (mode=${MODE})"
[[ "$START_FRONTEND" == "true" ]] && echo "  Frontend UI : http://${FRONTEND_HOST}:${FRONTEND_PORT}"
[[ "$START_FRONTEND" == "true" ]] && echo "  Voice First : http://${FRONTEND_HOST}:${FRONTEND_PORT}/?launch=voice"
[[ "$START_BACKEND" == "true" ]]  && echo "  Backend API : http://${BACKEND_HOST}:${BACKEND_PORT}"
[[ "$START_BACKEND" == "true" ]]  && echo "  Readiness   : http://${BACKEND_HOST}:${BACKEND_PORT}/health/ready"
echo "  Local VLM   : provider=${VLM_PROVIDER} model=${VLM_MODEL} (host=${VLM_OLLAMA_HOST})"
echo "  Privacy     : Local-only inference (AGENT_CLOUD_ALLOWED=false, CURRENCY_ENABLED=false)"
echo "  Press Ctrl+C to stop cleanly."
echo "================================================================"
echo ""

if [[ -n "$BACKEND_PID" && -n "$FRONTEND_PID" ]]; then
  wait "$BACKEND_PID" "$FRONTEND_PID"
elif [[ -n "$BACKEND_PID" ]]; then
  wait "$BACKEND_PID"
elif [[ -n "$FRONTEND_PID" ]]; then
  wait "$FRONTEND_PID"
fi
