"""Modal launcher for the NITC expert (scene-disjoint split).

Same YOLOv5 commit, same checkpoint, same hyperparameters and commands as scripts/train.sh and
scripts/evaluate.sh; only the machine differs. Code and weights are baked into the image; the dataset
and all run outputs live on a Modal Volume so they persist between runs.

One-time setup (from the package root, on your own machine):
    pip install modal && modal setup
    modal volume create nitc-expert-corrected
    modal volume put nitc-expert-corrected datasets/nitc_scene /datasets/nitc_scene

Run:
    modal run modal_app.py::verify                      # GPU, dataset, checkpoint checks (~1 min)
    modal run modal_app.py::smoke                       # 2 epochs + test eval
    modal run --detach modal_app.py::train              # full run; --detach keeps it going if you close the terminal
    modal run --detach modal_app.py::train --resume     # continue an interrupted run from last.pt
    modal run modal_app.py::evaluate                    # best.pt on the test split
    modal run modal_app.py::evaluate --weights /pkg/weights/visdrone_best.pt   # zero-shot baseline
    modal volume get nitc-expert-corrected /runs ./modal_runs                  # download results

GPU type: set MODAL_GPU before `modal run` (default "A100-40GB"; e.g. MODAL_GPU=H100 or L40S).
"""
import os
import subprocess
from pathlib import Path

import modal

PKG = Path(__file__).resolve().parent
GPU = os.environ.get("MODAL_GPU", "A100-40GB")
VOL_NAME = "nitc-expert-corrected"
YOLO = "/pkg/yolov5"
HYP = f"{YOLO}/data/hyps/hyp.scratch-high.yaml"
WEIGHTS = "/pkg/weights/visdrone_best.pt"
DATA_ROOT = "/vol/datasets/nitc_scene"
RUNS = "/vol/runs"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install("torch==2.11.0", "torchvision==0.26.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install_from_requirements(str(PKG / "requirements.txt"))
    .env({"YOLOv5_AUTOINSTALL": "False", "PYTHONUNBUFFERED": "1",
          "YOLOV5_CONFIG_DIR": "/vol/.config/Ultralytics", "YOLO_CONFIG_DIR": "/vol/.config/Ultralytics"})
    .add_local_dir(PKG, "/pkg", ignore=["datasets", "runs", ".venv", "*.zip", "**/__pycache__", "modal_runs"])
)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
app = modal.App("nitc-expert-corrected", image=image)
COMMON = dict(gpu=GPU, volumes={"/vol": vol}, timeout=24 * 3600, cpu=8, memory=32768)


def _data_yaml() -> str:
    """Same content as configs/nitc_scene.yaml, but pointing at the dataset on the Volume."""
    if not Path(DATA_ROOT, "images", "train").is_dir():
        raise SystemExit(f"dataset not found at {DATA_ROOT}; run: modal volume put {VOL_NAME} "
                         "datasets/nitc_scene /datasets/nitc_scene")
    p = Path("/tmp/nitc_scene_modal.yaml")
    p.write_text(f"path: {DATA_ROOT}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                 "nc: 1\nnames:\n  0: person\n")
    return str(p)


def _run(cmd):
    print("==", " ".join(map(str, cmd)), flush=True)
    try:
        subprocess.run(list(map(str, cmd)), cwd=YOLO, check=True)
    finally:
        vol.commit()  # persist checkpoints/logs even if the command fails


@app.function(**COMMON)
def verify():
    _run(["python", "/pkg/scripts/verify_setup.py", "--pkg-root", "/pkg", "--data", _data_yaml(),
          "--weights", WEIGHTS, "--commit", "794e40d9c2a3e4fe3c0014db6b6924ec0160d498"])


def _train_cmd(name, epochs, batch, workers, project, cache):
    cmd = ["python", "train.py", "--weights", WEIGHTS, "--data", _data_yaml(), "--hyp", HYP,
           "--imgsz", 640, "--batch-size", batch, "--epochs", epochs, "--patience", 50, "--cos-lr",
           "--seed", 0, "--workers", workers, "--device", 0, "--optimizer", "SGD",
           "--project", project, "--name", name]
    return cmd + (["--cache", cache] if cache != "none" else [])


@app.function(**COMMON)
def smoke(batch: int = 32, workers: int = 4):
    _run(_train_cmd("smoke_test", 2, batch, workers, f"{RUNS}/smoke", "none") + ["--exist-ok"])
    _run(["python", "val.py", "--weights", f"{RUNS}/smoke/smoke_test/weights/best.pt", "--data", _data_yaml(),
          "--task", "test", "--imgsz", 640, "--batch-size", batch, "--device", 0,
          "--project", f"{RUNS}/smoke", "--name", "smoke_test_eval", "--exist-ok"])


@app.function(**COMMON)
def train(name: str = "nitc_expert_scene", epochs: int = 400, batch: int = 32, workers: int = 4,
          cache: str = "ram", resume: bool = False):
    if resume:
        _run(["python", "train.py", "--resume", f"{RUNS}/train/{name}/weights/last.pt"])
        return
    if Path(RUNS, "train", name).exists():
        raise SystemExit(f"{RUNS}/train/{name} exists; use --resume or --name <new>")
    _run(_train_cmd(name, epochs, batch, workers, f"{RUNS}/train", cache))


@app.function(**COMMON)
def evaluate(weights: str = "", name: str = "nitc_expert_scene", task: str = "test", batch: int = 32):
    w = weights or f"{RUNS}/train/{name}/weights/best.pt"
    tag = f"{Path(w).parent.parent.name}_{Path(w).stem}_nitc_scene_{task}"
    _run(["python", "val.py", "--weights", w, "--data", _data_yaml(), "--task", task, "--imgsz", 640,
          "--batch-size", batch, "--device", 0, "--conf-thres", 0.001, "--iou-thres", 0.6, "--verbose",
          "--project", f"{RUNS}/eval", "--name", tag, "--exist-ok"])
