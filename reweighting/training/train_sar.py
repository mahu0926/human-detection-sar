#!/usr/bin/env python3
"""Launch *official* YOLOv5 train.py for two SAR person-detection experiments.

This does not replace the YOLOv5 repository's train.py. It validates a prepared
Heridal/SeaDronesSee/NTIC dataset, writes EC2-portable data YAMLs and invokes
that original train.py using the same hyperparameters as the user's baseline.

Examples (from /home/ubuntu/yolov5):
    python train_sar.py --experiment heridal_sea --dry-run
    python train_sar.py --experiment heridal_sea
    python train_sar.py --experiment heridal_sea_ntic
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

SOURCES = {
    "heridal_sea": ("heridal", "seadronessee"),
    "heridal_sea_ntic": ("heridal", "seadronessee", "ntic"),
}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def iter_images(folder: Path):
    return (p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def inspect_source(root: Path, source: str) -> None:
    print(f"\nDataset: {source}", flush=True)
    for split in ("train", "val", "test"):
        img_dir = root / "images" / source / split
        lbl_dir = root / "labels" / source / split
        if not img_dir.is_dir():
            raise FileNotFoundError(f"Images directory missing: {img_dir}")
        if not lbl_dir.is_dir():
            raise FileNotFoundError(f"Labels directory missing: {lbl_dir}")
        images = list(iter_images(img_dir))
        if not images:
            raise ValueError(f"No images in {img_dir}")
        missing_labels = 0
        annotations = 0
        for image in images:
            label_path = lbl_dir / image.relative_to(img_dir).with_suffix(".txt")
            if not label_path.is_file():
                missing_labels += 1
                continue
            for line_no, line in enumerate(label_path.read_text(encoding="utf-8-sig").splitlines(), start=1):
                if not line.strip():
                    continue
                parts = line.strip().split()
                if len(parts) != 5:
                    raise ValueError(f"Expected YOLO 'class x y w h' in {label_path}:{line_no}")
                try:
                    cls = int(parts[0])
                    xywh = list(map(float, parts[1:]))
                except ValueError as exc:
                    raise ValueError(f"Invalid numeric label in {label_path}:{line_no}") from exc
                if cls != 0:
                    raise ValueError(f"Class {cls} in {label_path}:{line_no}; expected ONLY class 0=person")
                if not all(0 <= x <= 1 for x in xywh) or xywh[2] <= 0 or xywh[3] <= 0:
                    raise ValueError(f"Out-of-range/nonpositive YOLO box in {label_path}:{line_no}: {xywh}")
                annotations += 1
        print(f"  {split:5}: {len(images):6} images; {annotations:6} person boxes; "
              f"{missing_labels} images without TXT labels", flush=True)
        if missing_labels:
            print("  WARNING: unlabeled images are treated as background by YOLOv5. "
                  "Confirm they are true negatives, not missing annotations.", flush=True)


def write_yaml(root: Path, name: str) -> Path:
    sources = SOURCES[name]
    config_dir = root / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / f"{name}.yaml"
    # A quoted absolute 'path' makes this config work with any YOLOv5 working directory.
    lines = [f"path: {json.dumps(str(root))}"]
    for split in ("train", "val", "test"):
        lines.append(f"{split}:")
        lines.extend(f"  - images/{source}/{split}" for source in sources)
    lines += ["nc: 1", "names: [person]", ""]
    config_path.write_text("\n".join(lines), encoding="utf-8")
    return config_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True, choices=SOURCES)
    parser.add_argument("--dataset-root", type=Path, default=Path("/home/ubuntu/datasets/sar_person"))
    parser.add_argument("--weights", type=Path, default=None,
                        help="Default: <YOLOv5 repo>/runs/train/stage1_visdrone/weights/best.pt")
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--img", type=int, default=640)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cache", choices=["none", "ram", "disk"], default="none")
    parser.add_argument("--dry-run", action="store_true", help="validate paths and print command, do not train")
    args = parser.parse_args()

    root = args.dataset_root.expanduser().resolve()
    repo = args.repo.expanduser().resolve()
    weights = (args.weights.expanduser().resolve() if args.weights is not None else
               repo / "runs" / "train" / "stage1_visdrone" / "weights" / "best.pt")
    official_train_py = repo / "train.py"
    hyp = repo / "data" / "hyps" / "hyp.scratch-high.yaml"
    for file in (official_train_py, hyp, weights):
        if not file.is_file():
            raise FileNotFoundError(f"Required file not found: {file}")
    if not root.is_dir():
        raise FileNotFoundError(f"Missing dataset root: {root}")
    for source in SOURCES[args.experiment]:
        inspect_source(root, source)

    config_path = write_yaml(root, args.experiment)
    name = f"stage2_{args.experiment}"
    cmd = [
        sys.executable, str(official_train_py),
        "--weights", str(weights),
        "--data", str(config_path),
        "--hyp", str(hyp),
        "--img", str(args.img),
        "--batch", str(args.batch),
        "--epochs", str(args.epochs),
        "--patience", str(args.patience),
        "--cos-lr",
        "--workers", str(args.workers),
        "--seed", str(args.seed),
        "--name", name,
    ]
    if args.cache != "none":
        cmd.extend(["--cache", args.cache])
    print(f"\nDataset YAML: {config_path}")
    print("Official YOLOv5 training command:\n" + shlex.join(cmd), flush=True)
    if args.dry_run:
        print("\nDRY RUN: validation complete; no training started.")
        return

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is missing: activate the EC2 pytorch environment.") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Fix the NVIDIA GPU/PyTorch environment first.")
    print(f"\nTraining on {torch.cuda.get_device_name(0)}", flush=True)
    subprocess.run(cmd, cwd=repo, check=True)


if __name__ == "__main__":
    main()
