#!/usr/bin/env bash
# Short end-to-end test: 2 training epochs with the real settings, then a test-split evaluation
# of the resulting weights. Confirms data loading, checkpoint transfer, GPU memory at BATCH,
# checkpoint saving and val.py before committing to the 400-epoch run.
#
# Usage:   bash scripts/smoke_test.sh        (runs in the foreground; ~2-5 min on an RTX 5090)
#          BATCH=16 WORKERS=8 bash scripts/smoke_test.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

BATCH="${BATCH:-32}"
WORKERS="${WORKERS:-4}"
IMGSZ="${IMGSZ:-640}"
DEVICE="${DEVICE:-0}"
CACHE="${CACHE:-none}"   # no caching by default so the smoke test also measures raw data-loading speed
NAME=smoke_test

activate_venv
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/smoke_test_$(date +%Y%m%d_%H%M%S).log"
cd "$YOLO_DIR"
rm -rf "$RUNS_DIR/smoke/$NAME" "$RUNS_DIR/smoke/${NAME}_test"

CACHE_ARGS=()
[[ "$CACHE" != "none" ]] && CACHE_ARGS=(--cache "$CACHE")

{
    echo "== $(date)  smoke test: 2 epochs, batch $BATCH, workers $WORKERS"
    python train.py --weights "$WEIGHTS" --data "$DATA_YAML" --hyp "$HYP" \
        --imgsz "$IMGSZ" --batch-size "$BATCH" --epochs 2 --cos-lr --seed 0 \
        --workers "$WORKERS" --device "$DEVICE" "${CACHE_ARGS[@]}" \
        --project "$RUNS_DIR/smoke" --name "$NAME" --exist-ok

    W="$RUNS_DIR/smoke/$NAME/weights"
    for f in best.pt last.pt; do
        [[ -f "$W/$f" ]] || { echo "[FAIL] $W/$f was not written"; exit 1; }
    done
    echo "[PASS] checkpoints written to $W"

    python val.py --weights "$W/best.pt" --data "$DATA_YAML" --task test --imgsz "$IMGSZ" \
        --batch-size "$BATCH" --device "$DEVICE" --workers "$WORKERS" \
        --project "$RUNS_DIR/smoke" --name "${NAME}_test" --exist-ok
    echo "[PASS] smoke test finished. Results: $RUNS_DIR/smoke/$NAME/results.csv"
    echo "       Check 'Transferred N/N items' near the top of this log: N/N must match."
} 2>&1 | tee "$LOG"
exit "${PIPESTATUS[0]}"
