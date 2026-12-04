"""Real inference: YOLOv5 detectors and the two terrain gates (A: MobileNetV3, B: CLIP).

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
from .semantic import ZERO_SHOT_SCALE, GateBState, decide, state_from_checkpoint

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
# Gate A: ImageNet-pretrained MobileNetV3-Large, 3-class head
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

        # unchanged from v14: the whole image, then Resize(256) + CenterCrop(224).  (Gate B, below, uses the repo's
        # 320 px / JPEG q95 copy `prep.gate_image`; the repo applies that copy to Gate A as well - not adopted here.)
        x = self.tf(prep.img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(x)
            probs = torch.softmax(logits.float(), dim=1)[0].cpu().numpy()
        return probs

    def infer(self, prep: Prepared) -> dict:
        """Same shape of answer as Gate B; Gate A has no "unsure" flag of its own (the registry applies the
        report's max-probability < threshold rule)."""
        return {"probs": self.predict(prep), "unsure": None}


# ---------------------------------------------------------------------------
# Gate B: frozen CLIP ViT-B/32 image encoder + trained linear probe + zero-shot text prompts (team repo: --gate semantic)
# ---------------------------------------------------------------------------
class SemanticGate:
    synthetic = False

    def __init__(self, path: Path, classes: list[str], device: str, scale: float = ZERO_SHOT_SCALE,
                 clip_weights: Path | None = None):
        import torch

        self.device = device
        self.path = path
        self.scale = scale
        install_pickle_shims()
        try:                       # the file holds tensors and plain numbers only: refuse to run code from it if we can
            ckpt = torch.load(str(path), map_location="cpu", weights_only=True)
        except Exception:          # noqa: BLE001  (e.g. a newer file that also stores numpy arrays)
            ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
        self.state: GateBState = state_from_checkpoint(ckpt)
        if self.state.class_names != list(classes):
            raise ValueError(f"Gate B was trained on classes {self.state.class_names} but models.yaml gate.classes is "
                             f"{list(classes)}: the order must match")

        try:
            import open_clip
        except ImportError as e:
            raise RuntimeError("Gate B needs the open_clip package: run  pip install open_clip_torch  "
                               "(then restart the demo)") from e
        # Same call as the repo's load_clip() (open_clip's own ViT-B-32 definition, whatever activation it uses): the
        # probe and the text embeddings stored in the checkpoint were made with exactly that build.
        pretrained = str(clip_weights) if clip_weights is not None else self.state.clip_pretrained
        if clip_weights is not None and not Path(clip_weights).is_file():  # a local copy instead of the one-off download
            raise FileNotFoundError(f"gate_b.clip_weights: file not found: {clip_weights}")
        try:
            model, _train_tf, preprocess = open_clip.create_model_and_transforms(self.state.clip_model, pretrained=pretrained)
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(
                f"could not load CLIP {self.state.clip_model} ({self.state.clip_pretrained}): {type(e).__name__}: {e}. "
                "The first run downloads the weights (~350 MB) from the Hugging Face hub, so it needs internet; "
                "afterwards they are cached. Offline: download the OpenAI ViT-B/32 weights file once "
                "(open_clip_model.safetensors or open_clip_pytorch_model.bin) and set gate_b.clip_weights in models.yaml.") from e
        self.model = model.to(device).eval()
        self.preprocess = preprocess
        self.text_cos, self.warning = self._check_text_embeddings(ckpt.get("prompts"), open_clip)

    def _check_text_embeddings(self, prompts, open_clip) -> tuple[float | None, str | None]:
        """Fingerprint of the CLIP build: re-embed the checkpoint's own text prompts and compare them with the
        text_w it stores.  Same weights + same open_clip definition -> cosine 1.0000; a different build (e.g. QuickGELU
        vs GELU, another weights file) gives ~0.97, which would quietly degrade the routing, so say so."""
        import torch
        import torch.nn.functional as F

        if not prompts:
            return None, None
        try:
            tok = open_clip.get_tokenizer(self.state.clip_model)
            rows = []
            with torch.no_grad():
                for name in self.state.class_names:
                    e = F.normalize(self.model.encode_text(tok(list(prompts[name])).to(self.device)).float(), dim=-1).mean(0)
                    rows.append(F.normalize(e, dim=-1).cpu().numpy())
            mine = np.stack(rows)
            ref = self.state.text_w / np.linalg.norm(self.state.text_w, axis=1, keepdims=True)
            cos = float((mine * ref).sum(1).min())
        except Exception as e:  # noqa: BLE001  (a missing tokenizer must not take Gate B down)
            log.warning("Gate B: could not run the CLIP self-check: %s", e)
            return None, None
        if cos < 0.995:
            msg = (f"CLIP self-check: the text embeddings in {self.path.name} differ from this CLIP build "
                   f"(cosine {cos:.3f}, expected 1.000), so Gate B's routing may not match the team's. "
                   "Use the same open_clip release as the repo's environment, or the same weights file.")
            log.warning("Gate B: %s", msg)
            return cos, msg
        return cos, None

    def infer(self, prep: Prepared) -> dict:
        import torch
        import torch.nn.functional as F

        x = self.preprocess(prep.gate_image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            feats = F.normalize(self.model.encode_image(x).float(), dim=-1)[0].cpu().numpy()
        return decide(feats, self.state, self.scale)
