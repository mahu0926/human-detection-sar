"""Real inference: YOLOv5 detectors and the MobileNetV3 terrain gate.

torch / yolov5 are imported lazily so the UI-only (synthetic) mode runs with
just the base requirements.
"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import numpy as np

from .imaging import Prepared, letterbox_array

log = logging.getLogger("demo.detectors")

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def pick_device(requested: str = "auto") -> str:
    # Must be set before torch is first imported/used so unsupported MPS ops
    # fall back to CPU instead of crashing.
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    import torch

    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def add_yolov5_to_path(yolov5_dir: Path) -> None:
    """YOLOv5 checkpoints are pickles that reference `models.yolo.DetectionModel`
    etc., so the yolov5 source tree has to be importable to load them."""
    if not (yolov5_dir / "models" / "yolo.py").exists():
        raise FileNotFoundError(
            f"yolov5 source not found at {yolov5_dir}. Run ./setup.sh (it clones it), "
            "or point YOLOV5_DIR at the yolov5 checkout you trained with."
        )
    p = str(yolov5_dir)
    if p not in sys.path:
        sys.path.insert(0, p)


def install_pickle_shims() -> None:
    """Let this Python load checkpoints that were saved under a newer Python.

    A checkpoint saved under Python 3.13 stores any pathlib.Path it contains
    (e.g. in the training `opt`) as `pathlib._local.PosixPath`, because 3.13
    turned `pathlib` into a package.  Python <= 3.12 cannot import that name
    ("No module named 'pathlib._local'; 'pathlib' is not a package"), so alias
    it to the plain `pathlib` module, which has the same classes.
    """
    import pathlib

    if "pathlib._local" not in sys.modules and not hasattr(pathlib, "_local"):
        sys.modules["pathlib._local"] = pathlib


def _sync(device: str) -> None:
    import torch

    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


# ---------------------------------------------------------------------------
# YOLOv5 person detector
# ---------------------------------------------------------------------------
class YoloDetector:
    synthetic = False

    def __init__(self, path: Path, device: str, half: bool, img_size: int, nms_iou: float, yolov5_dir: Path,
                 max_det: int = 300):
        import torch

        add_yolov5_to_path(yolov5_dir)
        self.path = path
        self.img_size = img_size
        self.nms_iou = nms_iou
        self.max_det = max_det
        self.device = device
        self.half = half and device == "cuda"

        # Same steps as yolov5.models.experimental.attempt_load, but with an
        # explicit weights_only=False (needed on torch >= 2.6).
        install_pickle_shims()
        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
        model = ckpt["ema"] if ckpt.get("ema") is not None else ckpt["model"]
        model = model.float()
        if not hasattr(model, "stride"):
            model.stride = torch.tensor([32.0])
        model = model.fuse().eval() if hasattr(model, "fuse") else model.eval()
        for m in model.modules():
            name = type(m).__name__
            if name in ("Detect", "Segment"):
                m.inplace = True
                if not isinstance(m.anchor_grid, list):  # checkpoints from very old yolov5
                    delattr(m, "anchor_grid")
                    setattr(m, "anchor_grid", [torch.zeros(1)] * m.nl)
            elif name == "Upsample" and not hasattr(m, "recompute_scale_factor"):
                m.recompute_scale_factor = None
        self.model = model
        self.stride = int(max(getattr(model, "stride", torch.tensor([32.0])).max().item(), 32))
        self.nc = int(getattr(model, "nc", 1))
        self._to(device)
        self._warmup()

    def _to(self, device: str) -> None:
        self.device = device
        self.model.to(device)
        if self.half and device == "cuda":
            self.model.half()

    def _forward(self, x):
        out = self.model(x)
        return out[0] if isinstance(out, (tuple, list)) else out

    def _warmup(self) -> None:
        import torch

        with torch.no_grad():
            x = torch.zeros(1, 3, self.img_size, self.img_size, device=self.device)
            x = x.half() if self.half else x
            try:
                self._forward(x)
            except Exception as e:  # noqa: BLE001
                if self.device == "cpu":
                    raise
                log.warning("%s: forward failed on %s (%s); falling back to CPU", self.path.name, self.device, e)
                self.half = False
                self._to("cpu")
                self._forward(torch.zeros(1, 3, self.img_size, self.img_size))
        _sync(self.device)

    def detect(self, prep: Prepared, conf_floor: float, nms_iou: float | None = None, max_det: int | None = None) -> np.ndarray:
        """Return (N,5) [x1,y1,x2,y2,score] in original-image pixels."""
        import torch
        from utils.general import non_max_suppression  # yolov5's own NMS (same as val.py)

        lb, r, (pad_x, pad_y) = prep.letterbox(self.img_size, self.stride)
        x = torch.from_numpy(lb).permute(2, 0, 1).unsqueeze(0).to(self.device)
        x = (x.half() if self.half else x.float()) / 255.0

        with torch.no_grad():
            pred = self._forward(x)
            det = non_max_suppression(pred.float().cpu(), conf_floor, nms_iou or self.nms_iou,
                                      max_det=max_det or self.max_det)[0]

        if det.shape[0] == 0:
            return np.zeros((0, 5), dtype=np.float32)
        d = det.numpy()
        boxes = d[:, :4].copy()
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_x) / r
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_y) / r
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, prep.width)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, prep.height)
        return np.concatenate([boxes, d[:, 4:5]], axis=1).astype(np.float32)


    def detect_arrays(self, arrays: list[np.ndarray], conf_floor: float, batch: int = 16,
                      nms_iou: float | None = None, max_det: int | None = None) -> list[np.ndarray]:
        """Detect on many RGB arrays (e.g. SAHI tiles) with batched forward passes.

        Each array is letterboxed like a normal image, so a 640x640 tile passes through
        unscaled.  Returns one (N,5) [x1,y1,x2,y2,score] array per input, in that array's pixels.
        """
        import torch
        from utils.general import non_max_suppression

        out: list[np.ndarray] = [np.zeros((0, 5), dtype=np.float32)] * len(arrays)
        groups: dict[tuple, list] = {}
        for i, a in enumerate(arrays):
            lb, r, pad = letterbox_array(a, self.img_size, self.stride)
            groups.setdefault(lb.shape, []).append((i, lb, r, pad, a.shape[1], a.shape[0]))
        for items in groups.values():
            for k in range(0, len(items), batch):
                chunk = items[k:k + batch]
                x = torch.from_numpy(np.stack([c[1] for c in chunk])).permute(0, 3, 1, 2).to(self.device)
                x = (x.half() if self.half else x.float()) / 255.0
                with torch.no_grad():
                    dets = non_max_suppression(self._forward(x).float().cpu(), conf_floor, nms_iou or self.nms_iou,
                                               max_det=max_det or self.max_det)
                for (i, _, r, (px, py), w, h), det in zip(chunk, dets):
                    if det.shape[0] == 0:
                        continue
                    d = det.numpy()
                    boxes = d[:, :4].copy()
                    boxes[:, [0, 2]] = ((boxes[:, [0, 2]] - px) / r).clip(0, w)
                    boxes[:, [1, 3]] = ((boxes[:, [1, 3]] - py) / r).clip(0, h)
                    out[i] = np.concatenate([boxes, d[:, 4:5]], axis=1).astype(np.float32)
        return out


# ---------------------------------------------------------------------------
# Terrain gate: ImageNet-pretrained MobileNetV3-Large, 3-class head
# ---------------------------------------------------------------------------
class TerrainGate:
    synthetic = False

    def __init__(self, path: Path, classes: list[str], device: str):
        import torch
        import torch.nn as nn
        from torchvision import transforms as T
        from torchvision.models import mobilenet_v3_large

        self.classes = classes
        self.device = device
        self.path = path

        install_pickle_shims()
        obj = torch.load(str(path), map_location="cpu", weights_only=False)
        model = self._build(obj, len(classes), torch, nn, mobilenet_v3_large)
        self.model = model.to(device).eval()

        # Report: 224x224 center crop of the image resized to short side 256;
        # no letterbox padding (it would reveal the dataset, not the terrain).
        self.tf = T.Compose([
            T.Resize(256),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
        with torch.no_grad():
            self.model(torch.zeros(1, 3, 224, 224, device=device))

    @staticmethod
    def _build(obj, n_classes, torch, nn, mobilenet_v3_large):
        if isinstance(obj, nn.Module):  # whole model was pickled
            return obj.float()
        sd = obj
        if isinstance(obj, dict):
            for k in ("model_state_dict", "state_dict", "model", "net", "gate", "ema"):
                if k in obj and obj[k] is not None:
                    sd = obj[k]
                    break
        if isinstance(sd, nn.Module):
            return sd.float()

        model = mobilenet_v3_large(weights=None)
        # 5.48M -> 4.21M params (report) == classifier[3]: Linear(1280, n_classes)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, n_classes)

        errors = []
        for prefix in ("", "module.", "model.", "backbone.", "net."):
            cand = {(k[len(prefix):] if prefix and k.startswith(prefix) else k): v for k, v in sd.items()}
            try:
                model.load_state_dict(cand, strict=True)
                return model.float()
            except RuntimeError as e:
                errors.append(str(e).splitlines()[0])
        raise RuntimeError(
            "gate checkpoint does not match torchvision mobilenet_v3_large with a "
            f"{n_classes}-class classifier[3]. First keys: {list(sd)[:4]}. Error: {errors[0]}"
        )

    def predict(self, prep: Prepared) -> np.ndarray:
        import torch

        x = self.tf(prep.img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(x)
            probs = torch.softmax(logits.float(), dim=1)[0].cpu().numpy()
        return probs
