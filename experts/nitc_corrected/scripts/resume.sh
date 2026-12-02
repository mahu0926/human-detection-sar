#!/usr/bin/env bash
# Resume an interrupted training run from runs/train/$NAME/weights/last.pt (epoch, optimizer, LR schedule).
#
# Usage:   bash scripts/resume.sh                    # resumes NAME=nitc_expert_scene in tmux session "nitc_train"
#          NAME=<run name> bash scripts/resume.sh
#          RUNS_DIR=/data/nitc_runs bash scripts/resume.sh   # must match the RUNS_DIR used for training
set -euo pipefail
RESUME=1 exec bash "$(dirname "${BASH_SOURCE[0]}")/train.sh" "$@"
