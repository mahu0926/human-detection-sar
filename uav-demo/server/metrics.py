"""Per-image detection metrics and YOLO label parsing (numpy only).

Matching is COCO-style: detections are visited from highest to lowest score and
each takes the best still-unmatched ground-truth box whose IoU reaches the
threshold.  Because of that, the matches of the high-scoring detections do not
depend on the low-scoring ones, so TP/FP at any confidence threshold can be read
off one matching pass (the browser relies on this for its live slider).

AP (default, method="coco"): the COCO definition - precision envelope sampled at 101
recall levels, counting only recall levels the detections actually reached.  A
perfect detector scores 1.0 and "found 1 of 2 people, no false alarms" scores ~0.5.

method="yolov5" reproduces YOLOv5's val.py `compute_ap`, which additionally
interpolates a straight ramp from the last reached recall down to 0 at recall 1.0.
On a whole test set that changes AP slightly, but on a single image with a handful
of people it is generous (1 of 2 found -> 0.75, a perfect detector -> 0.995), so the
demo uses the COCO definition.  Neither equals the report's dataset-level mAP.
"""
from __future__ import annotations

import numpy as np

IOU_THRESHOLDS = np.round(np.arange(0.5, 0.951, 0.05), 2)   # 0.50, 0.55 ... 0.95
NEAR_IOU = 0.1     # an unmatched detection overlapping a person by at least this much is "near a person"


def parse_yolo_labels(text: str, width: int, height: int, class_ids: set[int] | None = None) -> np.ndarray:
    """YOLO label text (`class cx cy w h [conf]`, normalised) -> (N,4) xyxy pixels."""
    boxes = []
    for line in text.splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        try:
            cls = int(float(p[0]))
            cx, cy, w, h = (float(v) for v in p[1:5])
        except ValueError:
            continue
        if class_ids is not None and cls not in class_ids:
            continue
        boxes.append([(cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height])
    return np.asarray(boxes, dtype=float).reshape(-1, 4)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0]); iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2]); iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.maximum(union, 1e-12)      # guard only a zero union; do not bias the ratio


def match_greedy(boxes: np.ndarray, gt: np.ndarray, iou_thr: float = 0.5) -> np.ndarray:
    """`boxes` must be sorted by score, highest first.

    Returns an int array: index of the ground-truth box each detection claimed, or -1
    (false positive).  Each ground-truth box is claimed at most once.
    """
    out = np.full(len(boxes), -1, dtype=int)
    if len(boxes) == 0 or len(gt) == 0:
        return out
    ious = iou_matrix(np.asarray(boxes, dtype=float), np.asarray(gt, dtype=float))
    taken = np.zeros(len(gt), dtype=bool)
    for i in range(len(boxes)):
        cand = np.where(~taken, ious[i], -1.0)
        j = int(cand.argmax())
        if cand[j] >= iou_thr:
            taken[j] = True
            out[i] = j
    return out


def compute_ap(recall: np.ndarray, precision: np.ndarray, method: str = "coco") -> float:
    """Average precision from a recall/precision curve (both in descending-score order)."""
    if method == "yolov5":
        mrec = np.concatenate(([0.0], recall, [1.0]))
        mpre = np.concatenate(([1.0], precision, [0.0]))
        mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
        x = np.linspace(0, 1, 101)
        y = np.interp(x, mrec, mpre)
        return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2))
    if method != "coco":
        raise ValueError(f"unknown AP method {method!r}")
    env = np.maximum.accumulate(precision[::-1])[::-1]          # best precision at recall >= r
    r = np.linspace(0, 1, 101)
    idx = np.searchsorted(recall, r - 1e-12, side="left")      # first point whose recall reaches r
    p = np.where(idx < len(recall), env[np.minimum(idx, len(recall) - 1)], 0.0)
    return float(p.mean())


def average_precision(tp: np.ndarray, n_gt: int, method: str = "coco") -> float | None:
    """`tp`: bool per detection, in descending-score order.  None if there is no ground truth."""
    if n_gt == 0:
        return None
    if len(tp) == 0:
        return 0.0
    tp = np.asarray(tp, dtype=bool)
    tpc = np.cumsum(tp)
    fpc = np.cumsum(~tp)
    return compute_ap(tpc / n_gt, tpc / (tpc + fpc), method)


def evaluate(boxes: np.ndarray, gt: np.ndarray, method: str = "coco") -> dict:
    """AP@0.5, AP@0.5:0.95, the IoU-0.5 match of every detection, and why each miss is a miss.

    `boxes`: (N,4) xyxy sorted by score descending.  `gt`: (M,4) xyxy.
    AP values are None when there is no ground truth (undefined, not zero).

    `fp_kind` (None for a correct detection), following TIDE's error taxonomy:
      "dup" - overlaps a person by IoU >= 0.5 but that person was already claimed by a better box
      "loc" - overlaps a person by NEAR_IOU <= IoU < 0.5: right place, box too far off
      "bg"  - overlaps nobody: nothing there
    A "loc" box costs twice: one false alarm now and one missed person.
    """
    n_gt = len(gt)
    if n_gt == 0:
        return {"ap50": None, "ap5095": None, "gt_idx": np.full(len(boxes), -1, dtype=int),
                "fp_kind": ["bg"] * len(boxes)}
    aps, idx50 = [], None
    for t in IOU_THRESHOLDS:
        idx = match_greedy(boxes, gt, float(t))
        if idx50 is None:
            idx50 = idx
        aps.append(average_precision(idx >= 0, n_gt, method))
    best = iou_matrix(np.asarray(boxes, dtype=float), np.asarray(gt, dtype=float)).max(axis=1) if len(boxes) else []
    kinds = [None if idx50[i] >= 0 else ("dup" if best[i] >= 0.5 else "loc" if best[i] >= NEAR_IOU else "bg")
             for i in range(len(boxes))]
    return {"ap50": float(aps[0]), "ap5095": float(np.mean(aps)), "gt_idx": idx50, "fp_kind": kinds}
