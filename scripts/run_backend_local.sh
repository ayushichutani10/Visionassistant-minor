#!/usr/bin/env bash
# Reproducible local single-process startup script for VisionAssistant backend.
# Defaults bind strictly to loopback (127.0.0.1), enable model warm-up and the
# deterministic local LangGraph agent, and keep currency & cloud planning disabled.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${VISION_PYTHON:-$HOME/.venvs/visionassistant-agent/bin/python}"
HOST="${VISION_HOST:-127.0.0.1}"
PORT="${VISION_PORT:-8000}"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Error: Python interpreter not found at $PYTHON_BIN" >&2
  echo "Set VISION_PYTHON or create the agent environment per docs/DEPLOYMENT_LOCAL.md." >&2
  exit 1
fi

export MODEL_WARMUP="${MODEL_WARMUP:-true}"
export AGENT_ENABLED="${AGENT_ENABLED:-true}"
export AGENT_PLANNER_PROVIDER="${AGENT_PLANNER_PROVIDER:-deterministic}"
export AGENT_CLOUD_ALLOWED="${AGENT_CLOUD_ALLOWED:-false}"
export AGENT_PRIVACY_APPROVED="${AGENT_PRIVACY_APPROVED:-false}"
export CURRENCY_ENABLED="${CURRENCY_ENABLED:-false}"
export LANGSMITH_TRACING="${LANGSMITH_TRACING:-false}"
export LANGCHAIN_TRACING_V2="${LANGCHAIN_TRACING_V2:-false}"
export YOLO_OFFLINE="${YOLO_OFFLINE:-true}"
export CORS_ORIGINS="${CORS_ORIGINS:-http://localhost:5173,http://127.0.0.1:5500,http://localhost:3000}"

exec "$PYTHON_BIN" -m uvicorn backend.app.main:app \
  --host "$HOST" \
  --port "$PORT" \
  --workers 1 \
  --no-access-log
