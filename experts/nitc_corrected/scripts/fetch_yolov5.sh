#!/usr/bin/env bash
# Put YOLOv5 @ 794e40d9c2a3e4fe3c0014db6b6924ec0160d498 (the exact commit all team experts were trained with)
# at experts/nitc_corrected/yolov5, where the scripts expect it.
# Preferred: copy the identical, already-committed copy at <repo>/weights/nitc_expert_export/yolov5 (no network).
# Fallback: git clone ultralytics/yolov5 and check out the pinned commit.
set -euo pipefail
PKG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$PKG_ROOT/yolov5"
COMMIT=794e40d9c2a3e4fe3c0014db6b6924ec0160d498
SRC="$PKG_ROOT/../../weights/nitc_expert_export/yolov5"
[[ -e "$DEST" ]] && { echo "$DEST already exists"; exit 0; }
if [[ -f "$SRC/train.py" ]]; then
    cp -r "$SRC" "$DEST"; echo "copied $SRC -> $DEST"
else
    git clone https://github.com/ultralytics/yolov5.git "$DEST"
    git -C "$DEST" checkout "$COMMIT"
fi
