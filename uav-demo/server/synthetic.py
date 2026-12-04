"""Synthetic stand-ins used when a checkpoint file is not present.

Purpose: let the UI be developed / rehearsed before the real weights exist.
Every result produced here is flagged ``synthetic=True`` and the UI shows it
loudly - these are NOT predictions of any trained model.

The fake output is deterministic per image (seeded by the file hash) and
"coherent" across models: one hidden set of people per image, and each fake
model finds a subset of them with a probability taken from its reported
mAP@50 for the (heuristically guessed) terrain.
"""
from __future__ import annotations

import zlib

import numpy as np

from .imaging import Prepared

TERRAINS = ("maritime", "urban", "vegetation")


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


def heuristic_terrain_probs(prep: Prepared, classes: list[str]) -> np.ndarray:
    """Crude colour/texture guess -> pseudo gate probabilities (synthetic only)."""
    t = np.asarray(prep.img.resize((96, 96)), dtype=np.float32) / 255.0
    r, g, b = (float(t[..., i].mean()) for i in range(3))
    lum = t.mean(axis=2)
    smooth = float(np.abs(np.diff(lum, axis=0)).mean() + np.abs(np.diff(lum, axis=1)).mean())
    sat = float((t.max(axis=2) - t.min(axis=2)).mean())
    score = {
        "maritime": (0.05 - smooth) * 55 + (b - r) * 5 + 0.3 + (sat - 0.15) * 8,
        "urban": (smooth - 0.04) * 40 + (0.25 - sat) * 6 + (0.15 - sat) * 8,
        "vegetation": (g - max(r, b)) * 28 + (smooth - 0.03) * 25 + 0.2,
    }
    logits = np.array([score.get(c, 0.0) for c in classes], dtype=np.float64)
    return _softmax(logits * 1.6)


def scene(prep: Prepared, terrain: str) -> np.ndarray:
    """Hidden 'true people' (xyxy, px) for this image - shared by all fake models."""
    if prep._scene is None:
        rng = np.random.default_rng(int(prep.sha[:16], 16))
        n = {"vegetation": 9, "maritime": 5, "urban": 8}.get(terrain, 7) + int(rng.integers(0, 6))
        base = {"vegetation": 0.012, "maritime": 0.013, "urban": 0.032}.get(terrain, 0.02) * max(prep.width, prep.height)
        w = base * rng.uniform(0.7, 1.4, n)
        h = w * rng.uniform(1.0, 1.7, n)
        x = rng.uniform(0.03, 0.97, n) * (prep.width - w)
        y = rng.uniform(0.03, 0.97, n) * (prep.height - h)
        prep._scene = {"terrain": terrain, "boxes": np.stack([x, y, x + w, y + h], 1)}
    return prep._scene["boxes"]


class SyntheticYolo:
    synthetic = True

    def __init__(self, model_id: str, map50: dict[str, float], classes: list[str]):
        self.model_id = model_id
        self.map50 = map50
        self.classes = classes

    def detect(self, prep: Prepared, conf_floor: float, terrain: str | None = None) -> np.ndarray:
        """Return (N,5) [x1,y1,x2,y2,score] in original-image pixels."""
        if terrain is None:
            terrain = self.classes[int(np.argmax(heuristic_terrain_probs(prep, self.classes)))]
        truth = scene(prep, terrain)
        q = float(self.map50.get(terrain, 0.5))
        seed = int(prep.sha[16:32], 16) ^ zlib.crc32(self.model_id.encode())  # stable across runs
        rng = np.random.default_rng(seed)

        found = rng.random(len(truth)) < (0.08 + 0.92 * q)
        boxes = truth[found].copy()
        jit = (boxes[:, 2:3] - boxes[:, 0:1]) * 0.08 * rng.normal(size=(len(boxes), 4))
        boxes = boxes + jit
        mean = 0.30 + 0.55 * q
        scores = np.clip(rng.normal(mean, 0.14, len(boxes)), 0.06, 0.99)

        # a few low-confidence false positives
        n_fp = int(rng.poisson(1.0 + 3.0 * (1 - q)))
        if n_fp:
            w = np.median(truth[:, 2] - truth[:, 0]) * rng.uniform(0.8, 1.3, n_fp)
            h = w * rng.uniform(1.0, 1.6, n_fp)
            x = rng.uniform(0, 1, n_fp) * (prep.width - w)
            y = rng.uniform(0, 1, n_fp) * (prep.height - h)
            fp = np.stack([x, y, x + w, y + h], 1)
            boxes = np.vstack([boxes, fp])
            scores = np.concatenate([scores, np.clip(rng.normal(0.18, 0.08, n_fp), 0.05, 0.45)])

        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, prep.width)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, prep.height)
        out = np.concatenate([boxes, scores[:, None]], 1).astype(np.float32)
        return out[out[:, 4] >= conf_floor]


class SyntheticGate:
    synthetic = True

    def __init__(self, classes: list[str]):
        self.classes = classes

    def predict(self, prep: Prepared) -> np.ndarray:
        return heuristic_terrain_probs(prep, self.classes)

    def infer(self, prep: Prepared) -> dict:
        return {"probs": self.predict(prep), "unsure": None}


class SyntheticSemanticGate:
    """Stand-in for Gate B: the same colour/texture guess, perturbed per image, so the two gates can disagree
    like real ones do.  Two fake votes are blended exactly as the real gate blends them."""

    synthetic = True

    def __init__(self, classes: list[str], alpha: float = 0.5, tau: float = 0.6):
        self.classes, self.alpha, self.tau = classes, alpha, tau

    def infer(self, prep: Prepared) -> dict:
        base = np.log(heuristic_terrain_probs(prep, self.classes) + 1e-9)
        rng = np.random.default_rng(int(prep.sha[32:48], 16))
        probe = _softmax(base * 1.1 + rng.normal(0, 0.9, len(self.classes)))
        zero = _softmax(base * 0.6 + rng.normal(0, 0.9, len(self.classes)))
        blend = self.alpha * probe + (1 - self.alpha) * zero
        disagree = bool(probe.argmax() != zero.argmax())
        low = bool(blend.max() < self.tau)
        return {"probs": blend, "probe": probe, "zeroshot": zero, "unsure": disagree or low,
                "disagree": disagree, "low_confidence": low, "tau": self.tau, "alpha": self.alpha}
