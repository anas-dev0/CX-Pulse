#!/usr/bin/env bash
# Start CX Pulse (API + built web app on one port).
#   scripts/start.sh            real data, port 8050
#   scripts/start.sh 8060 demo  synthetic demo data
set -euo pipefail
cd "$(dirname "$0")/.."
PORT="${1:-8050}"
PY="${PYTHON:-$HOME/.venvs/odc-hackathon/bin/python}"
if [ "${2:-}" = "demo" ]; then
  export CXP_DEMO=1
  [ -d cache/demo/base ] || "$PY" scripts/make_demo.py
else
  [ -d cache/base ] || "$PY" scripts/prepare_base.py
fi
if [ -f config/agent.env ]; then set -a; . config/agent.env; set +a; fi
[ -d frontend/dist ] || (cd frontend && npm ci && npm run build)
cd backend
exec "$PY" -m uvicorn app:app --host "${HOST:-127.0.0.1}" --port "$PORT"
