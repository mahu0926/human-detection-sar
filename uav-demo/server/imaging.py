"""Image decoding + the shared pre-processing every model reuses."""
from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageOps

# Aerial frames can be large (Heridal is 4000x3000); allow them but not bombs.
Image.MAX_IMAGE_PIXELS = 200_000_000


@dataclass
class Prepared:
    """A decoded upload plus cached derived data (letterbox, synthetic scene)."""

    img: Image.Image            # RGB, EXIF-rotated
    sha: str
    name: str
    _arr: np.ndarray | None = field(default=None, repr=False)
    _lb: dict = field(default_factory=dict, repr=False)
    _scene: dict | None = field(default=None, repr=False)
    _gate_img: Image.Image | None = field(default=None, repr=False)

    @property
    def gate_image(self) -> Image.Image:
        """The small copy Gate B (CLIP) looks at (see `prepare_gate_image`), made once per upload."""
        if self._gate_img is None:
            self._gate_img = prepare_gate_image(self.img)
        return self._gate_img

    @property
    def width(self) -> int:
        return self.img.width

    @property
    def height(self) -> int:
        return self.img.height

    @property
    def array(self) -> np.ndarray:
        if self._arr is None:
            self._arr = np.asarray(self.img)
        return self._arr

    def letterbox(self, size: int, stride: int = 32):
        """Letterboxed copy of the whole image (cached).  See `letterbox_array`."""
        key = (size, stride)
        if key not in self._lb:
            self._lb[key] = letterbox_array(self.array, size, stride)
        return self._lb[key]


def letterbox_array(arr: np.ndarray, size: int, stride: int = 32):
    """Resize the long side to `size`, pad to a stride multiple.

    Mirrors YOLOv5's val.py/detect.py: INTER_AREA when shrinking, INTER_LINEAR when enlarging,
    grey (114) padding, centred.  Returns (HxWx3 uint8 RGB, ratio, (pad_x, pad_y)).
    """
    import cv2  # imported lazily: only needed for real inference

    h0, w0 = arr.shape[:2]
    r = size / max(h0, w0)
    new_w, new_h = max(1, int(round(w0 * r))), max(1, int(round(h0 * r)))
    interp = cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR
    im = cv2.resize(arr, (new_w, new_h), interpolation=interp) if (new_w, new_h) != (w0, h0) else arr
    dw, dh = (-new_w) % stride, (-new_h) % stride  # minimal padding -> stride multiple
    left, right = dw // 2, dw - dw // 2
    top, bottom = dh // 2, dh - dh // 2
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return np.ascontiguousarray(im), r, (left, top)


# ---------------------------------------------------------------------------
# What the terrain gates see.  The team repo (moe/cache.py `prepare_gate_image`) trains and routes on a
# 320 px-short-side Lanczos copy that went through one JPEG round trip (quality 95), so the demo does the
# same before Gate B's own transform (CLIP's 224 crop); Gate A is unchanged and sees the whole image.
# ---------------------------------------------------------------------------
GATE_SIDE = 320
GATE_JPEG_QUALITY = 95


def prepare_gate_image(image: Image.Image, side: int = GATE_SIDE, quality: int = GATE_JPEG_QUALITY) -> Image.Image:
    w, h = image.size
    scale = side / float(min(w, h))
    size = (max(side, round(w * scale)), max(side, round(h * scale)))
    small = image.convert("RGB").resize(size, Image.LANCZOS, reducing_gap=3.0)
    buf = io.BytesIO()
    small.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def decode_image(data: bytes, name: str = "image") -> Prepared:
    try:
        img = Image.open(io.BytesIO(data))
        img = ImageOps.exif_transpose(img)  # browsers honour EXIF rotation; so must we
        img = img.convert("RGB")
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"Could not decode image: {e}") from e
    return Prepared(img=img, sha=hashlib.sha256(data).hexdigest(), name=name)


# ---------------------------------------------------------------------------
# NMS (numpy; used to merge the two experts in top-2 mode, and by the
# synthetic path).  Greedy, IoU-based - same semantics as torchvision.ops.nms.
# ---------------------------------------------------------------------------
def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> np.ndarray:
    """Return indices kept, sorted by descending score."""
    if len(boxes) == 0:
        return np.zeros((0,), dtype=int)
    order = scores.argsort()[::-1]
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    keep: list[int] = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[iou <= iou_thr]
    return np.asarray(keep, dtype=int)
