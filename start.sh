#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")"

if [ ! -x ".venv/bin/python" ]; then
  echo "[FAIL] .venv is missing. Create it and install requirements-full.txt first."
  exit 1
fi

echo "Starting Garbage Classification Assistant at http://127.0.0.1:4175/"
exec .venv/bin/python final_server.py --port 4175
