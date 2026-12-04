"""Train the semantic terrain gate (frozen CLIP + linear head). Leaves gate_best.pt untouched.

Usage:
    python train_semantic_gate.py                 # extract features once, fit, save weights/semantic_gate.pt
    python train_semantic_gate.py --aug-views 2   # extra augmented views of train images (zoom, blur, JPEG)

Features come from the 320px gate cache, exactly the images the old gate sees. They are
cached in gate_cache/semantic/ (git-ignored), so refitting takes seconds.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from moe.data import CLASS_NAMES, project_root
from moe.gate_data import RandomDownUp, RandomJPEG
from moe.semantic_gate import (
    SemanticGateState,
    abstain_mask,
    blend_probs,
    encode_tensor,
    load_clip,
    save_gate,
    text_weights,
)
from moe.utils import load_config, pick_device, set_seed

DATASET_CLASS = {"seadronessee": 0, "ntic": 1, "visdrone": 1, "heridal": 2}


def enumerate_cache(root: Path) -> list[dict]:
    """Every cached image with its dataset, class and split (same split as the old gate)."""
    rows = []
    base = root / "gate_cache"
    for dataset in ("seadronessee", "ntic", "heridal"):
        for split in ("train", "val", "test"):
            folder = base / "sar_person" / "images" / dataset / split
            for path in sorted(folder.glob("*.jpg")):
                rows.append({"path": str(path), "dataset": dataset, "split": split})
    for path in sorted((base / "extra_urban").rglob("*.jpg")):
        rows.append({"path": str(path), "dataset": "visdrone", "split": "train"})
    for row in rows:
        row["label"] = DATASET_CLASS[row["dataset"]]
    return rows


class FeatureDataset(Dataset):
    def __init__(self, rows: list[dict], transform):
        self.rows, self.transform = rows, transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        with Image.open(self.rows[index]["path"]) as image:
            return self.transform(image.convert("RGB"))


def augment_transform(preprocess):
    normalize = preprocess.transforms[-1]
    return T.Compose(
        [
            RandomDownUp(p=0.4),
            RandomJPEG(p=0.4),
            T.RandomResizedCrop(224, scale=(0.15, 1.0), ratio=(0.75, 1.333)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.25, hue=0.03),
            T.ToTensor(),
            normalize,
        ]
    )


def extract(model, rows, transform, device, workers: int, batch_size: int = 128, label: str = "") -> np.ndarray:
    loader = DataLoader(FeatureDataset(rows, transform), batch_size=batch_size, num_workers=workers)
    out, started = [], time.time()
    for step, batch in enumerate(loader):
        out.append(encode_tensor(model, batch, device).numpy())
        done = min((step + 1) * batch_size, len(rows))
        if step % 20 == 0 or done == len(rows):
            rate = done / max(time.time() - started, 1e-6)
            print(f"  {label} {done}/{len(rows)}  {rate:.0f} img/s", flush=True)
    return np.concatenate(out)


def macro_f1(y, pred) -> float:
    return float(f1_score(y, pred, average="macro"))


def fit_head(x, y, c: float) -> LogisticRegression:
    clf = LogisticRegression(C=c, max_iter=2000, class_weight="balanced")
    clf.fit(x, y)
    return clf


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--device", default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--aug-views", type=int, default=0)
    parser.add_argument("--features-dir", default="gate_cache/semantic")
    parser.add_argument("--output", default="weights/semantic_gate.pt")
    parser.add_argument("--alpha", type=float, default=0.5, help="weight of the trained probe vs zero-shot")
    parser.add_argument("--tau", type=float, default=0.6, help="abstain below this blended confidence")
    parser.add_argument("--c", type=float, default=None, help="fix the regularisation instead of searching")
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(int(config.get("seed", 0)))
    root = project_root()
    device = pick_device(args.device)
    feats_dir = root / args.features_dir
    feats_dir.mkdir(parents=True, exist_ok=True)

    rows = enumerate_cache(root)
    print(f"{len(rows)} cached images")
    model, preprocess, tokenizer = load_clip(device)

    clean_file = feats_dir / "clean.npz"
    if clean_file.is_file() and not args.rebuild:
        data = np.load(clean_file, allow_pickle=True)
        clean = data["feats"]
        assert [str(p) for p in data["paths"]] == [r["path"] for r in rows], "cache changed; use --rebuild"
    else:
        print("Extracting clean features")
        clean = extract(model, rows, preprocess, device, args.workers, label="clean")
        np.savez(clean_file, feats=clean, paths=np.array([r["path"] for r in rows]))

    aug_feats, aug_rows_idx = [], []
    train_idx = [i for i, r in enumerate(rows) if r["split"] == "train"]
    for view in range(args.aug_views):
        file = feats_dir / f"aug{view}.npz"
        if file.is_file() and not args.rebuild:
            aug_feats.append(np.load(file)["feats"])
        else:
            print(f"Extracting augmented view {view}")
            feats = extract(model, [rows[i] for i in train_idx], augment_transform(preprocess), device, args.workers, label=f"aug{view}")
            np.savez(file, feats=feats)
            aug_feats.append(feats)
        aug_rows_idx.append(train_idx)

    labels = np.array([r["label"] for r in rows])
    split = np.array([r["split"] for r in rows])
    dataset = np.array([r["dataset"] for r in rows])
    text_w = text_weights(model, tokenizer, device, CLASS_NAMES).numpy()

    def train_arrays(exclude_dataset: str | None = None):
        keep = (split == "train") & (dataset != exclude_dataset if exclude_dataset else True)
        x, y = [clean[keep]], [labels[keep]]
        for feats in aug_feats:
            mask = keep[train_idx]
            x.append(feats[mask])
            y.append(labels[np.array(train_idx)[mask]])
        return np.concatenate(x), np.concatenate(y)

    # Zero-shot needs no training: report it first.
    zs = blend_probs(clean, np.zeros((3, clean.shape[1])), np.zeros(3), text_w, alpha=0.0)["zeroshot"]
    print("\nZero-shot CLIP (no training)")
    for name in ("val", "test"):
        m = split == name
        print(f"  {name:<5} accuracy {np.mean(zs[m].argmax(1) == labels[m]):.4f}  macro-F1 {macro_f1(labels[m], zs[m].argmax(1)):.4f}")
    for ds in ("seadronessee", "ntic", "visdrone", "heridal"):
        m = (dataset == ds) & (split != "train" if ds != "visdrone" else split == "train")
        print(f"  {ds:<13} accuracy {np.mean(zs[m].argmax(1) == labels[m]):.4f}  (n={m.sum()})")

    # Pick the head regularisation: in-distribution val F1 plus a held-out-dataset check
    # (train without NITC, test on NITC; train without VisDrone, test on VisDrone).
    grid = [args.c] if args.c else [0.3, 1.0, 3.0, 10.0, 30.0]
    best, best_score = None, -1.0
    print("\nLinear probe: regularisation search")
    for c in grid:
        x, y = train_arrays()
        clf = fit_head(x, y, c)
        val = split == "val"
        f1 = macro_f1(labels[val], clf.predict(clean[val]))
        lodo = []
        for held in ("ntic", "visdrone"):
            x2, y2 = train_arrays(exclude_dataset=held)
            clf2 = fit_head(x2, y2, c)
            m = dataset == held
            lodo.append(float(np.mean(clf2.predict(clean[m]) == labels[m])))
        score = 0.5 * f1 + 0.5 * float(np.mean(lodo))
        print(f"  C={c:<5} val macro-F1 {f1:.4f}  held-out NITC {lodo[0]:.4f}  held-out VisDrone {lodo[1]:.4f}  score {score:.4f}")
        if score > best_score:
            best, best_score = (c, clf), score
    c, clf = best
    print(f"Chosen C={c}")

    head_w, head_b = clf.coef_.astype(np.float32), clf.intercept_.astype(np.float32)
    state = SemanticGateState(head_w, head_b, text_w, args.alpha, args.tau, list(CLASS_NAMES))
    probs = blend_probs(clean, head_w, head_b, text_w, args.alpha)
    print(f"\nIn-distribution (alpha={args.alpha}, tau={args.tau})")
    for name in ("val", "test"):
        m = split == name
        ab = abstain_mask(probs["probe"][m], probs["zeroshot"][m], probs["blend"][m], args.tau)
        for kind in ("probe", "zeroshot", "blend"):
            print(f"  {name:<5} {kind:<9} accuracy {np.mean(probs[kind][m].argmax(1) == labels[m]):.4f}")
        print(f"  {name:<5} abstain rate {ab.mean():.4f}")

    save_gate(root / args.output, state, extra={"C": c, "aug_views": args.aug_views})
    print(f"\nSaved {args.output}")
    (feats_dir / "train_summary.json").write_text(json.dumps({"C": c, "alpha": args.alpha, "tau": args.tau, "aug_views": args.aug_views}))


if __name__ == "__main__":
    main()
