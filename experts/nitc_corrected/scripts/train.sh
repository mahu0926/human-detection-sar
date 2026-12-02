#!/usr/bin/env bash
# Full fine-tuning of the NITC Human expert (scene-disjoint split) from the VisDrone-only YOLOv5s checkpoint.
#
# Usage:   bash scripts/train.sh            # launches inside a detached tmux session "nitc_train"
#          NO_TMUX=1 bash scripts/train.sh  # run in the current terminal
#          RESUME=1 bash scripts/train.sh   # resume runs/train/$NAME/weights/last.pt after an interruption
#
# Overridable settings (environment variables) and defaults:
#   BATCH=32  WORKERS=4  EPOCHS=400  PATIENCE=50  IMGSZ=640  DEVICE=0  NAME=nitc_expert_scene
#   CACHE=ram   ('ram' caches 640px-resized images; ~1.5 GB of RAM for NITC. 'none' to disable.
#               'disk' writes ~1.3 GB of .npy files next to the images inside datasets/, so avoid it when space is tight.)
#   RUNS_DIR=<pkg>/runs   TMP_DIR=   put checkpoints/logs and temporary files on another disk (see _common.sh)
# Raise WORKERS to 8 if nvidia-smi shows low GPU utilization and CPU cores are available.
# Lower BATCH (e.g. 16) only if you hit CUDA out-of-memory.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

SESSION="${SESSION:-nitc_train}"
maybe_relaunch_in_tmux "$SESSION" "$PKG_ROOT/scripts/train.sh" "$@"

BATCH="${BATCH:-32}"
WORKERS="${WORKERS:-4}"
EPOCHS="${EPOCHS:-400}"
PATIENCE="${PATIENCE:-50}"
IMGSZ="${IMGSZ:-640}"
DEVICE="${DEVICE:-0}"
NAME="${NAME:-nitc_expert_scene}"
CACHE="${CACHE:-ram}"
RESUME="${RESUME:-0}"

activate_venv
mkdir -p "$LOG_DIR" "$RUNS_DIR/train"
LOG="$LOG_DIR/train_${NAME}_$(date +%Y%m%d_%H%M%S).log"
cd "$YOLO_DIR"

if [[ "$RESUME" == "1" ]]; then
    LAST="$RUNS_DIR/train/$NAME/weights/last.pt"
    [[ -f "$LAST" ]] || { echo "ERROR: no checkpoint to resume at $LAST" >&2; exit 1; }
    CMD=(python train.py --resume "$LAST")
else
    if [[ -d "$RUNS_DIR/train/$NAME" ]]; then
        echo "ERROR: $RUNS_DIR/train/$NAME already exists. Use RESUME=1 to continue it, or NAME=<new name>." >&2
        exit 1
    fi
    CACHE_ARGS=()
    [[ "$CACHE" != "none" ]] && CACHE_ARGS=(--cache "$CACHE")
    # No --cfg: the architecture (YOLOv5s, nc=1) and anchors come from the checkpoint itself,
    # so every tensor (including the 1-class Detect head) transfers. AutoAnchor still runs as usual.
    CMD=(python train.py
        --weights "$WEIGHTS"
        --data "$DATA_YAML"
        --hyp "$HYP"
        --imgsz "$IMGSZ"
        --batch-size "$BATCH"
        --epochs "$EPOCHS"
        --patience "$PATIENCE"
        --cos-lr
        --seed 0
        --workers "$WORKERS"
        --device "$DEVICE"
        --optimizer SGD
        "${CACHE_ARGS[@]}"
        --project "$RUNS_DIR/train"
        --name "$NAME"
        "$@")
fi

{
    echo "== $(date)  host=$(hostname)"
    echo "== ${CMD[*]}"
    nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total --format=csv,noheader || true
} | tee "$LOG"
"${CMD[@]}" 2>&1 | tee -a "$LOG"
status="${PIPESTATUS[0]}"
echo "== exit status $status   log: $LOG   run dir: $RUNS_DIR/train/$NAME" | tee -a "$LOG"
exit "$status"
