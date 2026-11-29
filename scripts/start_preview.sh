#!/bin/bash
# Visual Atlas — Local preview server
# Starts the API + serves derivatives for local development

set -e

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_DIR"

PORT="${PORT:-8000}"
DERIVATIVES_PORT="${DERIVATIVES_PORT:-8001}"

echo "=== Visual Atlas — Local Preview ==="
echo "API: http://localhost:$PORT"
echo "Derivatives: http://localhost:$DERIVATIVES_PORT"
echo ""

# Start derivative file server
cd "$PROJECT_DIR/derivatives"
python3 -m http.server $DERIVATIVES_PORT &
DERIV_PID=$!
cd "$PROJECT_DIR"

# Start API
.venv/bin/python -m uvicorn api.server:app --host 0.0.0.0 --port $PORT &
API_PID=$!

# Cleanup on exit
trap "kill $DERIV_PID $API_PID 2>/dev/null; echo 'Stopped'" EXIT

# Wait
wait
