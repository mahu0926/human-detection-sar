#!/usr/bin/env bash
# Evaluate a trained checkpoint on the held-out NITC test split.
#
# Usage:   bash scripts/evaluate.sh                       # best.pt of runs/train/nitc_expert_scene
#          bash scripts/evaluate.sh path/to/weights.pt    # any checkpoint
#          bash scripts/evaluate.sh weights/visdrone_best.pt   # zero-shot VisDrone baseline
# Options: NAME=<train run name>  TASK=test|val  DATA_YAML=<other dataset yaml>
#          BATCH=32  IMGSZ=640  DEVICE=0
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

NAME="${NAME:-nitc_expert_scene}"
TASK="${TASK:-test}"
BATCH="${BATCH:-32}"
IMGSZ="${IMGSZ:-640}"
DEVICE="${DEVICE:-0}"
EVAL_WEIGHTS="${1:-$RUNS_DIR/train/$NAME/weights/best.pt}"
# Resolve relative paths against the caller's cwd before we cd into yolov5/.
EVAL_WEIGHTS="$(realpath "$EVAL_WEIGHTS")"
DATA_YAML="$(realpath "$DATA_YAML")"
[[ -f "$EVAL_WEIGHTS" ]] || { echo "ERROR: weights not found: $EVAL_WEIGHTS" >&2; exit 1; }

activate_venv
mkdir -p "$LOG_DIR"
TAG="$(basename "$(dirname "$(dirname "$EVAL_WEIGHTS")")")_$(basename "$EVAL_WEIGHTS" .pt)_$(basename "$DATA_YAML" .yaml)_$TASK"
LOG="$LOG_DIR/eval_${TAG}_$(date +%Y%m%d_%H%M%S).log"
cd "$YOLO_DIR"

{
    echo "== $(date)  weights=$EVAL_WEIGHTS  data=$DATA_YAML  task=$TASK"
    python val.py --weights "$EVAL_WEIGHTS" --data "$DATA_YAML" --task "$TASK" \
        --imgsz "$IMGSZ" --batch-size "$BATCH" --device "$DEVICE" \
        --conf-thres 0.001 --iou-thres 0.6 --verbose \
        --project "$RUNS_DIR/eval" --name "$TAG" --exist-ok
    echo "== results in $RUNS_DIR/eval/$TAG"
    echo "   NOTE: scene-disjoint split -- test is one held-out location (L1_rooftop_hose); see README limitations."
} 2>&1 | tee "$LOG"
exit "${PIPESTATUS[0]}"
