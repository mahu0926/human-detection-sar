#!/usr/bin/env bash
# Start the demo (opens http://127.0.0.1:8000).  Extra flags go to run.py:
#   ./run.sh --strict          fail if any checkpoint is missing (use for the real demo)
#   ./run.sh --device cpu      force CPU if MPS/CUDA misbehaves
#   ./run.sh --no-browser --host 0.0.0.0 --port 8000
cd "$(dirname "$0")"
if [[ ! -d .venv ]]; then
  echo "No .venv found - run ./setup.sh first." >&2
  exit 1
fi
# shellcheck disable=SC1091
source .venv/bin/activate
exec python run.py "$@"
