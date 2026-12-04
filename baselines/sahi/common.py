

from __future__ import annotations

import os

# The YOLOv5 checkpoints are full pickles; must be set before torch loads them.
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

from pathlib import Path

from moe.data import project_root
from moe.utils import load_config
import sys
import huggingface_hub.errors
sys.modules.setdefault("huggingface_hub.utils._errors", huggingface_hub.errors)


def load_sahi_config(path: str | None = None) -> dict:
    return load_config(path)["sahi"]


def resolve(path: str | Path) -> Path:
    """Config paths are relative to the repo root; absolute paths pass through."""
    path = Path(path).expanduser()
    return path if path.is_absolute() else (project_root() / path).resolve()


def existing(path: str | Path) -> Path:
    path = resolve(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Check the sahi block in config.yaml.")
    return path


def load_boxes(label_path, W: int, H: int) -> list[tuple]:
    """YOLO txt -> list of (cls, x1, y1, x2, y2) in pixels. Missing file = no boxes."""
    boxes = []
    if not os.path.exists(label_path):
        return boxes
    with open(label_path) as f:
        for line in f:
            if not line.strip():
                continue
            cls, cx, cy, w, h = map(float, line.split())
            cx, w = cx * W, w * W
            cy, h = cy * H, h * H
            boxes.append((int(cls), cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
    return boxes


def load_gt(label_path, W: int, H: int) -> dict:
    """Ground truth in torchmetrics format."""
    import torch

    rows = load_boxes(label_path, W, H)
    return {
        "boxes": torch.tensor([r[1:] for r in rows], dtype=torch.float32) if rows else torch.zeros((0, 4)),
        "labels": torch.tensor([r[0] for r in rows], dtype=torch.long),
    }


def test_images(config: dict, test_list: str | None = None) -> list[Path]:
    """Images in ``<dataset>/test/images``, or the paths listed in ``test_list``.

    A list file has one image path per line, relative to the list file itself;
    blank lines and ``#`` comments are skipped. Labels are still found by
    ``label_path_for`` (``images/`` -> ``labels/``).
    """
    if test_list:
        list_path = existing(test_list)
        paths = []
        for line in list_path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                path = Path(line)
                paths.append(path if path.is_absolute() else list_path.parent / path)
        missing = [p for p in paths if not p.exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} images in {list_path} not found, e.g. {missing[0]}")
        if not paths:
            raise FileNotFoundError(f"No images listed in {list_path}")
        return paths
    img_dir = existing(config["dataset"]) / "test" / "images"
    paths = sorted(img_dir.glob("*.jpg"))
    if not paths:
        raise FileNotFoundError(f"No .jpg images in {img_dir}")
    return paths


def label_path_for(img_path: Path) -> Path:
    """Swap the last ``images`` folder of the path as given (symlinks not followed) for ``labels``.

    Works for both layouts: ``<split>/images/<name>`` (Heridal, sds) and
    ``images/<split>/<name>`` (sds_team, nitc_team).
    """
    img_path = Path(img_path)
    parts = list(img_path.parts[:-1])
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            return Path(*parts) / (img_path.stem + ".txt")
    return img_path.parent.parent / "labels" / (img_path.stem + ".txt")


def load_model(weights, conf: float, device: str, image_size: int | None = None):
    from sahi import AutoDetectionModel

    kwargs = {} if image_size is None else {"image_size": image_size}
    return AutoDetectionModel.from_pretrained(
        model_type="yolov5",
        model_path=str(existing(weights)),
        confidence_threshold=conf,
        device=device,
        **kwargs,
    )


def sliced_prediction(image, model, size: int, overlap: float):
    from sahi.predict import get_sliced_prediction

    return get_sliced_prediction(
        str(image),
        model,
        slice_height=size,
        slice_width=size,
        overlap_height_ratio=overlap,
        overlap_width_ratio=overlap,
    )
