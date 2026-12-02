"""Fixed-threshold TP/FP/FN counts and FP example images for eval_sahi.py --counts.

Separate from the torchmetrics mAP: here a detection counts only if its score is
>= COUNT_CONF, and it is a TP if it matches an unmatched GT box with IoU >= COUNT_IOU.
Detections are matched greedily in descending score order, one GT per detection.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

COUNT_CONF = 0.25
COUNT_IOU = 0.5
PERSON = 0

GT_COLOR, TP_COLOR, FP_COLOR = (0, 200, 0), (0, 90, 255), (255, 0, 0)


@dataclass
class ImageCounts:
    gt: np.ndarray                      # (G, 4) xyxy
    dets: np.ndarray                    # (D, 4) xyxy, score >= COUNT_CONF
    is_tp: np.ndarray                   # (D,) bool

    @property
    def tp(self) -> int:
        return int(self.is_tp.sum())

    @property
    def fp(self) -> int:
        return int((~self.is_tp).sum())

    @property
    def fn(self) -> int:
        return len(self.gt) - self.tp


@dataclass
class Totals:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    dets: int = 0
    images: int = 0
    per_image: list = field(default_factory=list)

    def add(self, c: ImageCounts) -> None:
        self.tp += c.tp
        self.fp += c.fp
        self.fn += c.fn
        self.dets += len(c.dets)
        self.images += 1
        self.per_image.append(c)

    def line(self, name: str) -> str:
        p = self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0
        r = self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0
        return (f"{name:<10} TP {self.tp:>6}  FP {self.fp:>6}  FN {self.fn:>6}  "
                f"P {p:.3f}  R {r:.3f}  dets/img {self.dets / max(self.images, 1):.2f}")


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def count_image(result, gt_rows: list[tuple]) -> ImageCounts:
    """result: a SAHI PredictionResult. gt_rows: (cls, x1, y1, x2, y2) from common.load_boxes."""
    preds = [p for p in result.object_prediction_list
             if p.category.id == PERSON and p.score.value >= COUNT_CONF]
    preds.sort(key=lambda p: -p.score.value)
    dets = np.array([p.bbox.to_xyxy() for p in preds], dtype=np.float32).reshape(-1, 4)
    gt = np.array([r[1:] for r in gt_rows if r[0] == PERSON], dtype=np.float32).reshape(-1, 4)

    ious = iou_matrix(dets, gt)
    taken = np.zeros(len(gt), bool)
    is_tp = np.zeros(len(dets), bool)
    for i in range(len(dets)):
        if not len(gt):
            break
        cand = np.where(taken, -1.0, ious[i])
        j = int(cand.argmax())
        if cand[j] >= COUNT_IOU:
            taken[j] = True
            is_tp[i] = True
    return ImageCounts(gt, dets, is_tp)


def _font(size: int):
    from PIL import ImageFont

    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def _panel(img, c: ImageCounts, title: str, width: int):
    from PIL import ImageDraw

    scale = width / img.width
    im = img.convert("RGB").resize((width, round(img.height * scale)))
    d = ImageDraw.Draw(im)
    for box in c.gt:
        d.rectangle([v * scale for v in box], outline=GT_COLOR, width=4)
    for box, tp in zip(c.dets, c.is_tp):
        d.rectangle([v * scale for v in box], outline=TP_COLOR if tp else FP_COLOR, width=2)
    text = f"{title}   TP {c.tp}  FP {c.fp}  FN {c.fn}"
    font = _font(28)
    d.rectangle([0, 0, width, 40], fill=(0, 0, 0))
    d.text((10, 6), text, fill=(255, 255, 255), font=font)
    return im


def save_fp_examples(paths: list[Path], plain: Totals, sliced: Totals, out_dir: Path,
                     n: int = 10, width: int = 1600) -> list[tuple[Path, int]]:
    """Side by side (no-slice | SAHI) for the n images where SAHI adds the most FPs."""
    from PIL import Image

    extra = [(s.fp - p.fp, s.fp, i) for i, (p, s) in enumerate(zip(plain.per_image, sliced.per_image))]
    extra.sort(key=lambda t: (-t[0], -t[1], t[2]))
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("[0-9][0-9]_extraFP*.jpg"):  # earlier runs' examples, so sets never mix
        old.unlink()
    saved = []
    for rank, (delta, _, i) in enumerate(extra[:n], 1):
        img = Image.open(paths[i])
        left = _panel(img, plain.per_image[i], "no-slice", width)
        right = _panel(img, sliced.per_image[i], "SAHI", width)
        canvas = Image.new("RGB", (left.width + right.width + 10, max(left.height, right.height)), (255, 255, 255))
        canvas.paste(left, (0, 0))
        canvas.paste(right, (left.width + 10, 0))
        dst = out_dir / f"{rank:02d}_extraFP{delta:+d}_{paths[i].stem}.jpg"
        canvas.save(dst, quality=90)
        saved.append((dst, delta))
    return saved
