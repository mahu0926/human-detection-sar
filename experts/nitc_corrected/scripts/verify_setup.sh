#!/usr/bin/env bash
# Verify GPU/CUDA, dataset integrity and checkpoint loading before training.
#
# Usage:   bash scripts/verify_setup.sh [--checksums]
#   --checksums   also verify every packaged file against MANIFEST.sha256 (~1.3 GB read)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
activate_venv
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/verify_$(date +%Y%m%d_%H%M%S).log"

{
    echo "== $(date)  host=$(hostname)  package=$PKG_ROOT"
    if command -v nvidia-smi >/dev/null 2>&1; then nvidia-smi; else echo "WARNING: nvidia-smi not found"; fi
    echo "== CPU cores: $(nproc)   RAM: $(free -g | awk '/Mem:/{print $2" GiB total, "$7" GiB available"}')"
    echo "== Free disk at package: $(df -h "$PKG_ROOT" | awk 'NR==2{print $4}')"
    echo "== Free disk at RUNS_DIR ($RUNS_DIR): $(df -h "$RUNS_DIR" 2>/dev/null | awk 'NR==2{print $4}')  (training needs ~2 GB)"
    [[ -n "$TMP_DIR" ]] && echo "== TMPDIR: $TMPDIR"

    if [[ "${1:-}" == "--checksums" ]]; then
        echo "== Verifying MANIFEST.sha256 (this reads the whole dataset)"
        (cd "$PKG_ROOT" && sha256sum --quiet -c MANIFEST.sha256) && echo "[PASS] checksums" || { echo "[FAIL] checksums"; exit 1; }
    fi

    python "$PKG_ROOT/scripts/verify_setup.py" --pkg-root "$PKG_ROOT" --data "$DATA_YAML" \
        --weights "$WEIGHTS" --commit "$YOLOV5_COMMIT"
} 2>&1 | tee "$LOG"
exit "${PIPESTATUS[0]}"
