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
export YOLO_MODEL_PATH="${YOLO_MODEL_PATH:-$DEFAULT_MODELS_DIR/yolo11n.pt}"
export OCR_MODEL_DIR="${OCR_MODEL_DIR:-$DEFAULT_MODELS_DIR/ocr}"
export CORS_ORIGINS="${CORS_ORIGINS:-http://${FRONTEND_HOST}:${FRONTEND_PORT},http://localhost:${FRONTEND_PORT},http://localhost:5173,http://localhost:3000}"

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

echo ""
echo "================================================================"
echo "VisionAssistant Local Demo Ready"
echo "  Frontend UI : http://${FRONTEND_HOST}:${FRONTEND_PORT}"
echo "  Backend API : http://${BACKEND_HOST}:${BACKEND_PORT}"
echo "  Readiness   : http://${BACKEND_HOST}:${BACKEND_PORT}/health/ready"
echo "  Press Ctrl+C to stop both servers cleanly."
echo "================================================================"
echo ""

wait "$BACKEND_PID" "$FRONTEND_PID"
