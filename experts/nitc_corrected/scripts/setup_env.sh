#!/usr/bin/env bash
# Create the Python environment for the NITC YOLOv5 expert.
#
# Usage:   bash scripts/setup_env.sh
# Options (environment variables):
#   PYTHON=python3.11      Python interpreter used to create the venv (default: python3)
#   TORCH_CUDA=cu128       PyTorch CUDA wheel channel: cu128 (driver >= 570, default) or cu130 (driver >= 580)
#   TORCH_VERSION=2.11.0   torch version (torchvision is matched automatically for known versions)
#   VENV_DIR=...           where to create the venv (default: <package>/.venv, ~6 GB once installed)
#   TMP_DIR=...            temporary directory for pip unpacking (default: system /tmp)
#   PIP_NO_CACHE_DIR=0     keep pip's download cache (default here: disabled, saves ~3 GB in ~/.cache/pip)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
export PIP_NO_CACHE_DIR="${PIP_NO_CACHE_DIR:-1}"

PYTHON="${PYTHON:-python3}"
TORCH_CUDA="${TORCH_CUDA:-cu128}"
TORCH_VERSION="${TORCH_VERSION:-2.11.0}"
case "$TORCH_VERSION" in
    2.11.0) TV_VERSION=0.26.0 ;;
    2.12.1) TV_VERSION=0.27.1 ;;
    2.13.0) TV_VERSION=0.28.0 ;;
    2.14.1) TV_VERSION=0.29.1 ;;
    *) TV_VERSION="${TORCHVISION_VERSION:?Set TORCHVISION_VERSION for torch $TORCH_VERSION}" ;;
esac

echo "== Package root: $PKG_ROOT"
command -v "$PYTHON" >/dev/null || { echo "ERROR: $PYTHON not found" >&2; exit 1; }
"$PYTHON" - <<'EOF'
import sys
v = sys.version_info
print(f"== Python {v.major}.{v.minor}.{v.micro}")
if not ((3, 10) <= (v.major, v.minor) <= (3, 13)):
    sys.exit("ERROR: use Python 3.10-3.13 (set PYTHON=python3.x). torch CUDA wheels may be unavailable otherwise.")
EOF

if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
else
    echo "WARNING: nvidia-smi not found; the NVIDIA driver may not be installed."
fi

if [[ ! -d "$VENV_DIR" ]]; then
    echo "== Creating venv at $VENV_DIR"
    if ! "$PYTHON" -m venv "$VENV_DIR"; then
        echo "ERROR: venv creation failed. On Ubuntu install it with: sudo apt install python3-venv" >&2
        exit 1
    fi
fi
activate_venv
python -m pip install --upgrade pip wheel

echo "== Installing torch==$TORCH_VERSION torchvision==$TV_VERSION from the $TORCH_CUDA index"
python -m pip install "torch==$TORCH_VERSION" "torchvision==$TV_VERSION" \
    --index-url "https://download.pytorch.org/whl/$TORCH_CUDA"

echo "== Installing YOLOv5 dependencies"
python -m pip install -r "$PKG_ROOT/requirements.txt"

# Make sure the requirements step did not swap the CUDA torch for a CPU/PyPI build.
python - <<EOF
import torch, torchvision
print("torch", torch.__version__, "| torchvision", torchvision.__version__, "| CUDA build", torch.version.cuda)
assert torch.version.cuda is not None, "CPU-only torch was installed; re-run with the CUDA index"
EOF

if ! python -c "import cv2" 2>/dev/null; then
    echo "WARNING: 'import cv2' failed. On a headless Ubuntu server install: sudo apt install libgl1 libglib2.0-0"
fi

mkdir -p "$RUNS_DIR" "$LOG_DIR"
python -m pip freeze > "$PKG_ROOT/env_lock.txt"
echo "== Done. Exact installed versions recorded in env_lock.txt"
echo "   Next: bash scripts/verify_setup.sh"
