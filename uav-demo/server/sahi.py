"""Tiled inference in the style of SAHI (Slicing Aided Hyper Inference), numpy only.

A re-implementation of the parts of the SAHI library the report's ablation uses:

* `slice_bboxes`  - SAHI's `get_slice_bboxes`: overlapping windows that never leave the image
  (640x640 with 20% overlap gives the report's "roughly 48 tiles" on a 4000x3000 Heridal frame);
* `postprocess`   - SAHI's default `GREEDYNMM` (greedy non-maximum *merging*, IOS >= 0.5), or plain NMS;
* `predict`       - run a detector on every tile, shift the boxes back to full-image coordinates, merge.

SAHI's other option (`perform_standard_pred`, an extra whole-image pass) is `standard_pred`.
The defaults reproduce how the team repo runs SAHI (baselines/sahi/eval_sahi.py + config.yaml, branch
submission/sahi-baseline).  That code calls `get_sliced_prediction(image, model, slice_height=640,
slice_width=640, overlap_*_ratio=0.2)` and nothing else, on a model loaded with confidence_threshold=0.001
and image_size=640, so SAHI's own defaults decide the rest:

* `perform_standard_pred=True`  -> one extra whole-image pass is added to the tiles' detections;
* the model's NMS is the yolov5 package default: IoU 0.45, at most 1000 boxes per image;
* the merge: SAHI's default is GREEDYNMM/IOS, BUT every sahi release since at least 0.11.14 switches to
  plain NMS/IOU when the model's confidence threshold is below 0.1 (and `force_postprocess_type` is not
  set).  0.001 < 0.1, so the repo's runs were merged with NMS (IoU >= 0.5), not with GREEDYNMM.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .imaging import Prepared


@dataclass
class SahiSettings:
    slice_size: int = 640
    overlap: float = 0.2
    standard_pred: bool = True        # SAHI's perform_standard_pred default (the repo does not override it)
    postprocess: str = "nms"          # "nms" | "greedynmm"   (auto-switched to NMS/IOU by SAHI at conf < 0.1)
    match_metric: str = "iou"         # "iou" | "ios"
    match_threshold: float = 0.5
    tile_nms_iou: float = 0.45        # yolov5 package AutoShape default, used inside SAHI's model wrapper
    tile_max_det: int = 1000          # ditto
    max_candidates: int = 6000        # safety cap before merging (keeps the highest scores)
    max_det: int = 1000


def slice_bboxes(height: int, width: int, slice_h: int = 640, slice_w: int = 640,
                 overlap_h: float = 0.2, overlap_w: float = 0.2) -> list[list[int]]:
    """SAHI's tiling rule.  Returns [x1, y1, x2, y2] windows; the last row/column is shifted
    back so every window stays inside the image and keeps the full slice size."""
    out: list[list[int]] = []
    y_max = y_min = 0
    y_overlap, x_overlap = int(overlap_h * slice_h), int(overlap_w * slice_w)
    while y_max < height:
        x_min = x_max = 0
        y_max = y_min + slice_h
        while x_max < width:
            x_max = x_min + slice_w
            if y_max > height or x_max > width:
                xmax, ymax = min(width, x_max), min(height, y_max)
                out.append([max(0, xmax - slice_w), max(0, ymax - slice_h), xmax, ymax])
            else:
                out.append([x_min, y_min, x_max, y_max])
            x_min = x_max - x_overlap
        y_min = y_max - y_overlap
    return out


def _overlap(box: np.ndarray, others: np.ndarray, metric: str) -> np.ndarray:
    ix1 = np.maximum(box[0], others[:, 0]); iy1 = np.maximum(box[1], others[:, 1])
    ix2 = np.minimum(box[2], others[:, 2]); iy2 = np.minimum(box[3], others[:, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    a = max((box[2] - box[0]) * (box[3] - box[1]), 0.0)
    b = np.clip((others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1]), 0, None)
    denom = np.minimum(a, b) if metric == "ios" else (a + b - inter)
    return inter / np.maximum(denom, 1e-12)


def postprocess(boxes: np.ndarray, scores: np.ndarray, mode: str = "greedynmm",
                metric: str = "ios", threshold: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Combine the tiles' detections.

    "nms":       keep the best box of each overlapping group, drop the rest.
    "greedynmm": like SAHI's GREEDYNMM - the best box *absorbs* the boxes that overlap it
                 (IOS >= threshold): the result is the union box with the highest score.  Two
                 tiles that both see the same person therefore give one person, but the box can
                 grow when the two views disagree.
    """
    if len(boxes) == 0:
        return boxes.reshape(0, 4), scores
    order = np.argsort(-scores, kind="stable")
    boxes, scores = boxes[order].astype(float), scores[order].astype(float)
    alive = np.ones(len(boxes), dtype=bool)
    out_b, out_s = [], []
    for i in range(len(boxes)):
        if not alive[i]:
            continue
        alive[i] = False
        cur = boxes[i].copy()
        score = scores[i]
        rest = np.where(alive)[0]
        if len(rest):
            hit = rest[_overlap(boxes[i], boxes[rest], metric) >= threshold]
            alive[hit] = False
            if mode == "greedynmm":
                for j in hit:                                    # merge in descending-score order, as SAHI does
                    if _overlap(cur, boxes[j:j + 1], metric)[0] >= threshold:
                        cur = np.array([min(cur[0], boxes[j, 0]), min(cur[1], boxes[j, 1]),
                                        max(cur[2], boxes[j, 2]), max(cur[3], boxes[j, 3])])
                        score = max(score, scores[j])
        out_b.append(cur)
        out_s.append(score)
    return np.asarray(out_b), np.asarray(out_s)


def predict(detector, prep: Prepared, conf_floor: float, s: SahiSettings) -> tuple[np.ndarray, list[list[int]]]:
    """Tiled detection.  `detector` needs `detect_arrays(list_of_rgb_arrays, conf_floor)` (and `detect`
    when `standard_pred`).  Returns ((N,5) [x1,y1,x2,y2,score] in image pixels, the tile windows)."""
    tiles = slice_bboxes(prep.height, prep.width, s.slice_size, s.slice_size, s.overlap, s.overlap)
    arr = prep.array
    kw = {"nms_iou": s.tile_nms_iou, "max_det": s.tile_max_det}
    per_tile = detector.detect_arrays([arr[y1:y2, x1:x2] for x1, y1, x2, y2 in tiles], conf_floor, **kw)
    parts = []
    for (x1, y1, _, _), d in zip(tiles, per_tile):
        if len(d):
            d = d.copy()
            d[:, [0, 2]] += x1
            d[:, [1, 3]] += y1
            parts.append(d)
    if s.standard_pred and len(tiles) > 1:        # SAHI only adds the whole-image pass when it actually sliced
        full = detector.detect(prep, conf_floor, **kw)
        if len(full):
            parts.append(full)
    if not parts:
        return np.zeros((0, 5), dtype=np.float32), tiles
    cat = np.concatenate(parts, 0)
    if len(cat) > s.max_candidates:
        cat = cat[np.argsort(-cat[:, 4])[: s.max_candidates]]
    boxes, scores = postprocess(cat[:, :4], cat[:, 4], s.postprocess, s.match_metric, s.match_threshold)
    out = np.concatenate([boxes, scores[:, None]], 1).astype(np.float32)
    out = out[np.argsort(-out[:, 4], kind="stable")][: s.max_det]
    out[:, [0, 2]] = out[:, [0, 2]].clip(0, prep.width)
    out[:, [1, 3]] = out[:, [1, 3]].clip(0, prep.height)
    return out, tiles
