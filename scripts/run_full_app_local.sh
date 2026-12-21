#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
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
export VLM_PROVIDER="${VLM_PROVIDER:-auto}"
export VLM_MODEL="${VLM_MODEL:-qwen2.5vl:3b}"
export VLM_OLLAMA_HOST="${VLM_OLLAMA_HOST:-http://127.0.0.1:11434}"
export YOLO_MODEL_PATH="${YOLO_MODEL_PATH:-$DEFAULT_MODELS_DIR/yolo11n.pt}"
export OCR_MODEL_DIR="${OCR_MODEL_DIR:-$DEFAULT_MODELS_DIR/ocr}"
export CORS_ORIGINS="${CORS_ORIGINS:-http://${FRONTEND_HOST}:${FRONTEND_PORT},http://localhost:${FRONTEND_PORT},http://localhost:5173,http://localhost:3000}"

# Preflight 1: Verify local ML models exist
if [[ ! -f "$YOLO_MODEL_PATH" ]]; then
  echo "Error: YOLO weights not found at $YOLO_MODEL_PATH" >&2
  exit 1
fi
for lang_file in eng.traineddata hin.traineddata tam.traineddata; do
  if [[ ! -f "$OCR_MODEL_DIR/$lang_file" ]]; then
    echo "Warning: Missing OCR language data $OCR_MODEL_DIR/$lang_file" >&2
  fi
done

# Preflight 2: Verify ports are free
"$PYTHON_BIN" -B -c "
import socket, sys
for host, port, label in [('$BACKEND_HOST', $BACKEND_PORT, 'backend'), ('$FRONTEND_HOST', $FRONTEND_PORT, 'frontend')]:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if s.connect_ex((host, port)) == 0:
            print(f'Error: {label} port {host}:{port} is already in use. Stop the existing process or override BACKEND_PORT / FRONTEND_PORT.', file=sys.stderr)
            sys.exit(1)
"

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

echo "Starting VisionAssistant backend on http://${BACKEND_HOST}:${BACKEND_PORT} (MODEL_WARMUP=${MODEL_WARMUP}, AGENT_ENABLED=${AGENT_ENABLED})..."
"$PYTHON_BIN" -B -m uvicorn backend.app.main:app \
  --host "$BACKEND_HOST" \
  --port "$BACKEND_PORT" \
  --workers 1 \
  --no-access-log &
BACKEND_PID=$!

echo "Starting VisionAssistant frontend on http://${FRONTEND_HOST}:${FRONTEND_PORT}..."
"$PYTHON_BIN" -B "$ROOT_DIR/scripts/serve_frontend.py" \
  --host "$FRONTEND_HOST" \
  --port "$FRONTEND_PORT" \
  --directory "$ROOT_DIR/frontend" &
FRONTEND_PID=$!

# Preflight 3: Wait for backend readiness and frontend health
"$PYTHON_BIN" -B -c "
import time, urllib.request, urllib.error, sys
deadline = time.monotonic() + 45.0
while time.monotonic() < deadline:
    try:
        with urllib.request.urlopen('http://${BACKEND_HOST}:${BACKEND_PORT}/health/ready', timeout=2) as r1, \
             urllib.request.urlopen('http://${FRONTEND_HOST}:${FRONTEND_PORT}/index.html', timeout=2) as r2:
            if r1.status == 200 and r2.status == 200:
                print('Health check PASSED: backend ready and frontend serving.')
                sys.exit(0)
    except Exception:
        time.sleep(0.3)
print('Warning: Backend did not report ready within 45s; check server output above.', file=sys.stderr)
"

echo ""
echo "================================================================"
echo "VisionAssistant Local Companion Ready"
echo "  Frontend UI : http://${FRONTEND_HOST}:${FRONTEND_PORT}"
echo "  Voice First : http://${FRONTEND_HOST}:${FRONTEND_PORT}/?launch=voice"
echo "  Backend API : http://${BACKEND_HOST}:${BACKEND_PORT}"
echo "  Readiness   : http://${BACKEND_HOST}:${BACKEND_PORT}/health/ready"
echo "  Local VLM   : provider=${VLM_PROVIDER} model=${VLM_MODEL} (host=${VLM_OLLAMA_HOST})"
echo "  Press Ctrl+C to stop both servers cleanly."
echo "================================================================"
echo ""

wait "$BACKEND_PID" "$FRONTEND_PID"
