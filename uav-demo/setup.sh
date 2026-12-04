#!/usr/bin/env bash
# One-time setup:  ./setup.sh            full install (torch + yolov5) for real inference
#                  ./setup.sh --lite     UI-only preview, synthetic output, no torch
# Optional env:    PYTHON=python3.11     interpreter to use
#                  YOLOV5_REF=<commit>   yolov5 commit/tag to check out (default: latest master)
set -euo pipefail
cd "$(dirname "$0")"

LITE=0
[[ "${1:-}" == "--lite" ]] && LITE=1
PY="${PYTHON:-python3}"

command -v "$PY" >/dev/null || { echo "!! $PY not found. Install Python 3.10-3.12 (e.g. 'brew install python@3.11')."; exit 1; }
"$PY" - <<'EOF' || { echo "!! Python 3.9+ required (3.10-3.12 recommended)."; exit 1; }
import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)
EOF

echo ">> creating virtualenv (.venv) with $("$PY" --version)"
"$PY" -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --quiet --upgrade pip

echo ">> installing web-app requirements"
pip install -r requirements.txt

if [[ $LITE -eq 0 ]]; then
  if [[ ! -f third_party/yolov5/models/yolo.py ]]; then
    command -v git >/dev/null || { echo "!! git not found; install it, or copy your yolov5 checkout to third_party/yolov5"; exit 1; }
    echo ">> cloning yolov5 into third_party/yolov5"
    if [[ -n "${YOLOV5_REF:-}" ]]; then
      git clone https://github.com/ultralytics/yolov5 third_party/yolov5
      git -C third_party/yolov5 checkout "$YOLOV5_REF"
    else
      git clone --depth 1 https://github.com/ultralytics/yolov5 third_party/yolov5
    fi
  else
    echo ">> using existing third_party/yolov5"
  fi
  echo ">> installing yolov5 requirements (includes torch + torchvision; this can take a few minutes)"
  pip install -r third_party/yolov5/requirements.txt

  echo ">> installing open_clip_torch (Gate B, the CLIP semantic gate)"
  pip install --quiet "open_clip_torch>=2.24" || echo "!! open_clip_torch failed to install: the Gate B button will report an error; Gate A and every other panel are unaffected"

  python - <<'EOF'
import torch
dev = "cuda" if torch.cuda.is_available() else ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
print(f">> torch {torch.__version__}; inference device will be: {dev}")
EOF
fi

mkdir -p ckp
echo
echo "Done.  Next:"
echo "  1. copy your .pt files into ./ckp  (names: see ckp/README.txt)"
echo "  2. ./run.sh            # missing checkpoints show as SYNTHETIC"
echo "     ./run.sh --strict   # real demo: refuse to start unless every checkpoint is present"
