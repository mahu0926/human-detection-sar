# Shared helpers sourced by the other scripts. Not meant to be run directly.
# Resolves the package root from this file's location, so scripts work from any cwd.

PKG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
YOLO_DIR="$PKG_ROOT/yolov5"
VENV_DIR="${VENV_DIR:-$PKG_ROOT/.venv}"
DATA_YAML="${DATA_YAML:-$PKG_ROOT/configs/nitc_scene.yaml}"
WEIGHTS="${WEIGHTS:-$PKG_ROOT/weights/visdrone_best.pt}"
HYP="${HYP:-$YOLO_DIR/data/hyps/hyp.scratch-high.yaml}"
# Storage: point RUNS_DIR (checkpoints, logs, eval outputs) and/or TMP_DIR (temporary files)
# at another disk, e.g. RUNS_DIR=/data/nitc_runs TMP_DIR=/data/tmp bash scripts/train.sh
RUNS_DIR="${RUNS_DIR:-$PKG_ROOT/runs}"
TMP_DIR="${TMP_DIR:-}"
# Scripts cd into yolov5/, so make user-supplied relative paths absolute against the caller's cwd.
VENV_DIR="$(realpath -m "$VENV_DIR")"
DATA_YAML="$(realpath -m "$DATA_YAML")"
WEIGHTS="$(realpath -m "$WEIGHTS")"
HYP="$(realpath -m "$HYP")"
RUNS_DIR="$(realpath -m "$RUNS_DIR")"
LOG_DIR="$RUNS_DIR/logs"
YOLOV5_COMMIT="794e40d9c2a3e4fe3c0014db6b6924ec0160d498"

if [[ -n "$TMP_DIR" ]]; then
    TMP_DIR="$(realpath -m "$TMP_DIR")"
    mkdir -p "$TMP_DIR"
    export TMPDIR="$TMP_DIR"
fi
export PYTHONUNBUFFERED=1
# Keep YOLOv5 / Ultralytics settings files (and the plotting font download) inside the package.
export YOLOV5_CONFIG_DIR="${YOLOV5_CONFIG_DIR:-$PKG_ROOT/.config/Ultralytics}"
export YOLO_CONFIG_DIR="${YOLO_CONFIG_DIR:-$PKG_ROOT/.config/Ultralytics}"

activate_venv() {
    if [[ ! -f "$VENV_DIR/bin/activate" ]]; then
        echo "ERROR: virtual environment not found at $VENV_DIR. Run scripts/setup_env.sh first." >&2
        exit 1
    fi
    # shellcheck disable=SC1091
    source "$VENV_DIR/bin/activate"
}

# Re-launch the calling script inside a detached tmux session so it survives SSH
# disconnection. No-op if already inside tmux, if NO_TMUX=1, or if tmux is missing.
maybe_relaunch_in_tmux() {
    local session="$1"; shift
    if [[ -n "${TMUX:-}" || "${NO_TMUX:-0}" == "1" ]]; then
        return 0
    fi
    if ! command -v tmux >/dev/null 2>&1; then
        echo "WARNING: tmux not found; running in the foreground. Install tmux (sudo apt install tmux)"
        echo "         or run under nohup to survive SSH disconnection."
        return 0
    fi
    if tmux has-session -t "$session" 2>/dev/null; then
        echo "ERROR: tmux session '$session' already exists. Attach with: tmux attach -t $session" >&2
        echo "       (or kill it with: tmux kill-session -t $session)" >&2
        exit 1
    fi
    local cmd
    cmd="$(printf '%q ' "$@")"
    # Forward the overridable settings into the tmux session.
    local envs=""
    for v in BATCH WORKERS EPOCHS PATIENCE DEVICE IMGSZ NAME CACHE RESUME DATA_YAML WEIGHTS HYP RUNS_DIR TMP_DIR VENV_DIR; do
        if [[ -n "${!v:-}" ]]; then envs+="$v=$(printf '%q' "${!v}") "; fi
    done
    tmux new-session -d -s "$session" "cd $(printf '%q' "$PKG_ROOT") && env NO_TMUX=1 $envs bash $cmd; echo; echo '[finished] press Enter to close'; read -r"
    echo "Started in detached tmux session '$session'."
    echo "  Attach:  tmux attach -t $session     (detach again with Ctrl-b d)"
    echo "  Logs:    $LOG_DIR/"
    exit 0
}
