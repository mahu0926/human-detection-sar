#!/usr/bin/env python3
"""Domain-balanced YOLOv5 fine-tuning, without modifying the official train.py.

Install this file NEXT TO train.py inside the YOLOv5 repository.

Example:
  python train_domain_balanced.py \
    --weights runs/train/stage1_visdrone/weights/best.pt \
    --data /home/ubuntu/datasets/sar_person/configs/heridal_sea_ntic.yaml \
    --hyp data/hyps/hyp.scratch-high.yaml \
    --img 640 --batch 32 --epochs 400 --patience 50 \
    --cos-lr --workers 4 --seed 0 --device 0 \
    --domain-alpha 0.5 --name stage2_heridal_sea_ntic_alpha05

Mechanism:
  In the stock single-GPU YOLOv5 train.py, --image-weights makes the train
  dataloader use the regular DataLoader and updates dataset.indices once per
  epoch via labels_to_image_weights(). We intercept that ONE scoring function
  and replace its class-based scores with per-domain scores:

      weight(image i) = N_domain(i) ** (-alpha)

  alpha=0   uses ORIGINAL stock YOLOv5 sampling, no patch.
  alpha=0.5 partially balances domain exposure.
  alpha=1   gives equal expected exposure to each dataset domain.

Sampling draws are WITH replacement each epoch. There are no duplicated image
files, no new labels, and no changes to training/validation/test membership.
The contents of the original train.py are never edited.

Supported on single-GPU YOLOv5 implementations with image_weights hook in
train.py (used by official YOLOv5). Not intended for torchrun / DDP.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import os
import sys

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".dng", ".mpo", ".pfm"}
KNOWN_DOMAINS = {"heridal", "seadronessee", "ntic"}


def domain_for_image(path: str | Path) -> str:
    """Parse .../images/<domain>/<split>/img.jpg, failing rather than silently guessing."""
    pieces = Path(path).parts
    # Use the LAST /images/ component, so that parent directories can also be named images.
    image_positions = [i for i, component in enumerate(pieces[:-1]) if component == "images"]
    if not image_positions:
        raise ValueError(f"Missing '/images/<domain>/' in image path: {path}")
    index = image_positions[-1]
    if index + 2 >= len(pieces):
        raise ValueError(f"Expected /images/<domain>/<split>/... in {path}")
    domain = pieces[index + 1].lower()
    if domain not in KNOWN_DOMAINS:
        raise ValueError(
            f"Unrecognized domain '{domain}' in {path}. Expected one of {sorted(KNOWN_DOMAINS)}. "
            "Rename the folder or adjust KNOWN_DOMAINS after verifying the labels."
        )
    if pieces[index + 2] != "train":
        raise ValueError(f"Training includes a non-train image (data leakage?): {path}")
    return domain


def calculate_weights(paths, alpha: float):
    if not 0 <= alpha <= 1:
        raise ValueError("--domain-alpha must be between 0 and 1")
    domains = [domain_for_image(p) for p in paths]
    counts = Counter(domains)
    if len(counts) < 2:
        raise ValueError("Domain weighting requires at least two training datasets")
    weights = [counts[d] ** (-alpha) for d in domains]
    mass = {d: counts[d] ** (1 - alpha) for d in sorted(counts)}
    total = sum(mass.values())
    probabilities = {d: v / total for d, v in mass.items()}
    return weights, counts, probabilities


def expand_training_images(data_yaml: Path):
    """Preview input splits without requiring torch/YOLOv5. No label manipulation."""
    import yaml

    config = yaml.safe_load(data_yaml.read_text())
    root = Path(config.get("path", data_yaml.parent)).expanduser()
    if not root.is_absolute():
        root = (data_yaml.parent / root).resolve()
    entries = config["train"]
    if isinstance(entries, str):
        entries = [entries]
    if not isinstance(entries, list):
        raise ValueError("train must be a folder, TXT image list, or list of these")
    paths = []
    for entry in entries:
        p = Path(entry)
        if not p.is_absolute():
            p = root / p
        if p.is_dir():
            paths.extend(q.resolve() for q in p.rglob("*") if q.is_file() and q.suffix.lower() in IMAGE_EXTS)
        elif p.is_file() and p.suffix.lower() == ".txt":
            for line in p.read_text().splitlines():
                line = line.strip()
                if not line:
                    continue
                q = Path(line)
                if line.startswith("./"):
                    q = p.parent / line[2:]
                elif not q.is_absolute():
                    # YOLOv5 interprets non-./ entries as supplied; this is a helpful fallback.
                    q = root / q
                paths.append(q.resolve())
        else:
            raise FileNotFoundError(f"Missing training directory or TXT: {p}")
    # As of standard YOLOv5, labels cache is indexed by image path; duplicates
    # would silently collapse. Preview the unique files actually available.
    unique = list(dict.fromkeys(paths))
    if len(unique) != len(paths):
        print(f"NOTE: {len(paths) - len(unique)} repeated paths ignored for preview; YOLOv5's cache deduplicates them.")
    if not unique:
        raise ValueError(f"No training images found under {data_yaml}")
    missing = [str(p) for p in unique if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} image files missing; first: {missing[0]}")
    return unique


def print_summary(counts: Counter, probabilities: dict, alpha: float):
    print(f"\nDomain-balanced sampling: alpha={alpha:g}")
    print("Source             Images      Expected samples/epoch   Expected share")
    total = sum(counts.values())
    for domain, count in sorted(counts.items()):
        frac = probabilities[domain]
        print(f"{domain:<17} {count:>7,}           {round(frac * total):>7,}             {frac * 100:>6.2f}%")
    print(f"Total train images: {total:,}; " + (f"one epoch draws {total:,} samples with replacement." if alpha > 0 else "alpha=0 uses the original YOLOv5 sampling without replacement."))
    print("Validation and test splits are NOT reweighted.\n")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    extra_parser = argparse.ArgumentParser(add_help=False)
    extra_parser.add_argument("--domain-alpha", type=float, default=0.5)
    extra_parser.add_argument("--dry-run", action="store_true", help="only inspect dataset and sampling shares")
    extra, yolo_args = extra_parser.parse_known_args(argv)
    if not 0 <= extra.domain_alpha <= 1:
        raise SystemExit("--domain-alpha must be between 0 and 1")
    if "--image-weights" in yolo_args:
        raise SystemExit("Do not add --image-weights: this wrapper controls it for domain balancing.")
    if "--resume" in yolo_args:
        raise SystemExit("Resume is not supported by this wrapper; begin from your VisDrone stage-1 weights.")
    if int(os.environ.get("LOCAL_RANK", "-1")) != -1:
        raise SystemExit("This wrapper supports a single GPU, not multi-GPU distributed training.")
    if "--data" not in yolo_args:
        raise SystemExit("Please supply --data /absolute/path/to/heridal_sea[_ntic].yaml")
    index = yolo_args.index("--data")
    if index + 1 >= len(yolo_args):
        raise SystemExit("--data must be followed by a YAML path")
    data_yaml = Path(yolo_args[index + 1]).expanduser().resolve()
    if not data_yaml.is_file():
        raise SystemExit(f"Cannot find --data YAML: {data_yaml}")
    if extra.dry_run:
        _, counts, probs = calculate_weights(expand_training_images(data_yaml), extra.domain_alpha)
        print_summary(counts, probs, extra.domain_alpha)
        print("Dry run only. No training started; original train.py has not been modified.")
        return

    # The file MUST be next to YOLOv5's original train.py for imports to work.
    own_dir = Path(__file__).resolve().parent
    if not (own_dir / "train.py").is_file():
        raise SystemExit("Copy train_domain_balanced.py into the YOLOv5 root, next to train.py")

    import train as yolo_train

    old_argv = sys.argv
    try:
        sys.argv = [str(own_dir / "train.py"), *yolo_args]
        opt = yolo_train.parse_opt()
    finally:
        sys.argv = old_argv

    # Reject accidental DDP or unsupported rectangular sampling combination.
    if extra.domain_alpha > 0 and opt.rect:
        raise SystemExit("Do not combine domain balancing and --rect (rectangular training).")

    if extra.domain_alpha == 0:
        print("alpha=0: invoking the untouched standard YOLOv5 training path.")
        return yolo_train.main(opt)

    # Stock YOLOv5's --image-weights path already updates dataset.indices ONCE
    # per epoch. Here, intercept the per-image weight computation to use domains,
    # not class frequency. Importantly, no changes to YOLOv5 source files.
    orig_create_dataloader = yolo_train.create_dataloader
    original_image_weights_fn = yolo_train.labels_to_image_weights
    domain_state = {}

    def create_dataloader_domain_balanced(*args, **kwargs):
        loader, dataset = orig_create_dataloader(*args, **kwargs)
        if kwargs.get("augment", False):
            weights, counts, probabilities = calculate_weights(dataset.im_files, extra.domain_alpha)
            if len(weights) != dataset.n:
                raise RuntimeError("Domain sample weight length does not match loaded images")
            domain_state["weights"] = weights
            print_summary(counts, probabilities, extra.domain_alpha)
        return loader, dataset

    def domain_image_weights(labels, nc=1, class_weights=None):
        if "weights" not in domain_state:
            raise RuntimeError("Training dataset has not been loaded for domain weighting")
        weights = domain_state["weights"]
        if len(weights) != len(labels):
            raise RuntimeError("Dataset labels/weights length mismatch")
        return weights

    # Needed because YOLOv5 creates a regular DataLoader for opt.image_weights
    # (instead of its InfiniteDataLoader), allowing fresh draws each epoch.
    opt.image_weights = True
    yolo_train.create_dataloader = create_dataloader_domain_balanced
    yolo_train.labels_to_image_weights = domain_image_weights
    try:
        return yolo_train.main(opt)
    finally:
        yolo_train.create_dataloader = orig_create_dataloader
        yolo_train.labels_to_image_weights = original_image_weights_fn


if __name__ == "__main__":
    main()
