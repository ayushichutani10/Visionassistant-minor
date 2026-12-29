#!/usr/bin/env bash
set -euo pipefail

# Cleanly stops VisionAssistant backend and frontend proxy managed by start_visionassistant.sh.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PID_FILE="${REPO_ROOT}/.run/visionassistant.pids"
RESET_TAILSCALE="false"

for arg in "$@"; do
  case "$arg" in
    --tailscale) RESET_TAILSCALE="true" ;;
    --help|-h)
      echo "Usage: $0 [--tailscale]"
      echo "  Stops VisionAssistant backend and frontend proxy processes."
      echo "  --tailscale  Also run 'tailscale serve reset' if Tailscale is installed."
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 2
      ;;
  esac
done

if [[ ! -f "${PID_FILE}" ]]; then
  echo "No managed VisionAssistant PID file found (${PID_FILE})."
else
  while IFS='=' read -r name pid; do
    if [[ -n "${pid:-}" ]] && kill -0 "${pid}" 2>/dev/null; then
      echo "Stopping ${name} (pid ${pid}) ..."
      kill -TERM "${pid}" 2>/dev/null || true
      for _ in $(seq 1 20); do
        if ! kill -0 "${pid}" 2>/dev/null; then
          break
        fi
        sleep 0.25
      done
      if kill -0 "${pid}" 2>/dev/null; then
        kill -KILL "${pid}" 2>/dev/null || true
      fi
    fi
  done < "${PID_FILE}"
  rm -f "${PID_FILE}"
  echo "VisionAssistant stopped cleanly."
fi

if [[ "${RESET_TAILSCALE}" == "true" ]] && command -v tailscale >/dev/null 2>&1; then
  tailscale serve reset 2>/dev/null || true
  echo "Tailscale Serve mapping reset."
fi
