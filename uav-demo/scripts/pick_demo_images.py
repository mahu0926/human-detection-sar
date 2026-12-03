#!/usr/bin/env python3
"""Pick demo images by running the demo's real models on a dataset's TEST split.

Each image is scored against its YOLO ground-truth labels (TP/FP/FN -> F1 per
model at the demo's confidence threshold) and the images that best illustrate
a story are copied out:

  --story all-good      every model does the basic job well   (e.g. Heridal)
  --story ours-better   baseline weak, our three models strong (e.g. NITC, SeaDronesSee)

Use TEST-split images only.  Training/validation images flatter the models.

Easiest: point it at the same YOLOv5 dataset .yaml you passed to val.py; it then
uses exactly that test split (and finds labels the way YOLOv5 does).

    python scripts/pick_demo_images.py --story all-good    --data <...>/configs/heridal.yaml       --terrain vegetation --out demo_images/heridal
    python scripts/pick_demo_images.py --story ours-better --data <...>/configs/ntic.yaml          --terrain urban      --out demo_images/urban
    python scripts/pick_demo_images.py --story ours-better --data <...>/configs/seadronessee.yaml  --terrain maritime   --out demo_images/marine

Or give an image folder directly with --images DIR.

Labels: YOLO .txt files (class cx cy w h, normalised), found like YOLOv5 does
(the last `/images/` in the image path becomes `/labels/`), or in --labels DIR.

Leak check: if other models (teammates') were trained on different splits, pass
their train/val folders, lists or yaml files with --exclude so no image the
other models trained on can be picked.
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from server.metrics import iou_matrix, match_greedy, parse_yolo_labels  # noqa: E402  (shared with the demo UI)

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# --------------------------------------------------------------------------
# scoring (pure functions - covered by tests/test_matching.py)
# --------------------------------------------------------------------------
def read_gt(label_path: Path, width: int, height: int, class_ids: set[int] | None = None) -> np.ndarray:
    """YOLO label file -> (N,4) xyxy boxes in pixels (missing file = no people)."""
    text = label_path.read_text() if label_path.exists() else ""
    return parse_yolo_labels(text, width, height, class_ids)


def count_gt(label_path: Path, class_ids: set[int] | None = None) -> int:
    if not label_path.exists():
        return 0
    n = 0
    for line in label_path.read_text().splitlines():
        p = line.split()
        if len(p) >= 5 and (class_ids is None or int(float(p[0])) in class_ids):
            n += 1
    return n


# --------------------------------------------------------------------------
# dataset helpers
# --------------------------------------------------------------------------
def list_images(entry: Path) -> list[Path]:
    """A dataset entry -> image files. Folder (recursive), .txt list of paths, or one image."""
    if entry.is_dir():
        return sorted(p for p in entry.rglob("*") if p.suffix.lower() in IMG_EXT)
    if entry.suffix.lower() == ".txt" and entry.is_file():
        out = []
        for line in entry.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            p = Path(line.replace("./", str(entry.parent) + os.sep, 1) if line.startswith("./") else line)
            if p.suffix.lower() in IMG_EXT:
                out.append(p)
        return out
    if entry.suffix.lower() in IMG_EXT and entry.is_file():
        return [entry]
    return []


def yaml_split_entries(yaml_path: Path, split: str) -> list[Path]:
    """Resolve `split` (train/val/test) of a YOLOv5 dataset yaml to a list of paths."""
    import yaml

    data = yaml.safe_load(yaml_path.read_text()) or {}
    if split not in data or not data[split]:
        raise KeyError(f"'{split}' is not defined in {yaml_path}")
    root = Path(data.get("path") or yaml_path.parent)
    if not root.is_absolute():
        root = (yaml_path.parent / root).resolve()
    vals = data[split] if isinstance(data[split], (list, tuple)) else [data[split]]
    return [Path(v) if Path(v).is_absolute() else (root / v).resolve() for v in vals]


def label_path_for(img: Path, labels_dir: Path | None = None) -> Path:
    """Where the YOLO label for `img` lives."""
    if labels_dir is not None:
        return labels_dir / (img.stem + ".txt")
    sa, sb = f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}"
    s = str(img)
    if sa in s:                                   # YOLOv5 rule: last /images/ -> /labels/
        return Path(sb.join(s.rsplit(sa, 1))).with_suffix(".txt")
    sibling = img.parent.parent / "labels" / (img.stem + ".txt")
    return sibling if sibling.exists() else img.with_suffix(".txt")


def stems_to_exclude(paths: list[Path]) -> set[str]:
    """File-name stems of everything the OTHER models may have trained on.

    Accepts folders (any files), image-list .txt files, or YOLOv5 dataset .yaml
    files (their train and val entries).  Matching is by file name.
    """
    stems: set[str] = set()
    for p in paths:
        if p.suffix.lower() in (".yaml", ".yml"):
            for split in ("train", "val"):
                try:
                    entries = yaml_split_entries(p, split)
                except KeyError:
                    continue
                for e in entries:
                    stems.update(i.stem for i in list_images(e))
        elif p.is_dir():
            stems.update(f.stem for f in p.rglob("*") if f.is_file())
        else:
            stems.update(i.stem for i in list_images(p))
    return stems


def match(dets: list[dict], gt: np.ndarray, conf: float, iou_thr: float = 0.5) -> tuple[int, int, int]:
    """Same matching rule as the demo's per-image table (server/metrics.py) -> (TP, FP, FN)."""
    kept = sorted((d for d in dets if d["score"] >= conf), key=lambda d: -d["score"])
    if not kept:
        return 0, 0, len(gt)
    idx = match_greedy(np.array([d["box"] for d in kept], dtype=float), gt, iou_thr)
    tp = int((idx >= 0).sum())
    return tp, len(kept) - tp, len(gt) - tp


def f1_score(tp: int, fp: int, fn: int) -> float:
    d = 2 * tp + fp + fn
    return 1.0 if d == 0 else 2 * tp / d


# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, help="YOLOv5 dataset .yaml (the one used for val.py); uses its --split")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"],
                    help="split to read from --data (default test; keep it test for the demo)")
    ap.add_argument("--images", type=Path, help="alternative to --data: a folder of TEST-split images")
    ap.add_argument("--labels", type=Path, help="folder of YOLO .txt labels (default: YOLOv5's images->labels rule)")
    ap.add_argument("--exclude", type=Path, nargs="*", default=[],
                    help="train/val folders, image lists or dataset .yaml of OTHER models; matching names are never picked")
    ap.add_argument("--story", required=True, choices=["all-good", "ours-better"])
    ap.add_argument("--terrain", choices=["maritime", "urban", "vegetation"],
                    help="expected terrain: only images the MoE gate routes correctly are eligible")
    ap.add_argument("--out", type=Path, required=True, help="folder to copy the picked images into")
    ap.add_argument("--top", type=int, default=5, help="how many images to copy (default 5)")
    ap.add_argument("--conf", type=float, default=0.25, help="confidence threshold used for scoring (UI default)")
    ap.add_argument("--iou", type=float, default=0.5, help="match IoU (report: 0.5)")
    ap.add_argument("--min-gt", type=int, default=3, help="skip images with fewer people (default 3)")
    ap.add_argument("--max-gt", type=int, default=25, help="skip crowded images with more people (default 25)")
    ap.add_argument("--min-f1", type=float, default=0.7, help="F1 a model must reach to count as 'doing well'")
    ap.add_argument("--margin", type=float, default=0.3, help="ours-better: required F1 gap over the baseline")
    ap.add_argument("--class-ids", type=int, nargs="*", help="only these label classes count as people (default: all)")
    ap.add_argument("--sample", type=int, help="score a random subset of this many images (faster)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckp-dir", help="look for checkpoint file names here instead of ckp/")
    ap.add_argument("--allow-synthetic", action="store_true",
                    help="TESTING ONLY: score synthetic output when checkpoints are missing (meaningless as results)")
    a = ap.parse_args()
    if bool(a.data) == bool(a.images):
        ap.error("give exactly one of --data (recommended) or --images")
    if a.data and a.split != "test":
        print(f"!! WARNING: using the '{a.split}' split - fine for experiments, not for demo images.")

    if a.ckp_dir:
        os.environ["CKP_DIR"] = a.ckp_dir
    if not a.allow_synthetic:
        os.environ["ALLOW_SYNTHETIC"] = "0"   # missing checkpoint -> hard stop, never fake numbers

    from server.config import load_config
    from server.imaging import decode_image
    from server.registry import Registry

    cfg = load_config()
    reg = Registry(cfg)
    bad = [s for s in reg.slots.values() if s.status == "error"]
    if bad:
        sys.exit("checkpoint(s) failed to load: " + ", ".join(f"{s.key} ({s.message})" for s in bad))
    if any(s.status == "synthetic" for s in reg.slots.values()):
        print("\n!! SYNTHETIC checkpoints in use - the scores below are NOT results of your models.\n")

    ids = [m.id for m in cfg.models]
    if "baseline" not in ids:
        sys.exit("models.yaml has no model with id 'baseline'")
    ours = [i for i in ids if i != "baseline"]
    class_ids = set(a.class_ids) if a.class_ids else None

    # -- collect images + labels
    try:
        entries = yaml_split_entries(a.data, a.split) if a.data else [a.images]
    except (OSError, KeyError) as e:
        sys.exit(str(e))
    files = sorted({p for e in entries for p in list_images(e)})
    if not files:
        sys.exit(f"no images found in {', '.join(map(str, entries))}")
    source = a.data or a.images
    print(f"{len(files)} images in the {a.split if a.data else 'given'} split ({source})")

    if a.exclude:
        banned = stems_to_exclude(a.exclude)
        overlap = [p for p in files if p.stem in banned]
        files = [p for p in files if p.stem not in banned]
        print(f"--exclude: removed {len(overlap)} image(s) whose file name appears in the other models' data "
              f"({len(banned)} names checked)")
        if not files:
            sys.exit("nothing left after --exclude")

    labels_of = {p: label_path_for(p, a.labels) for p in files}
    n_with_labels = sum(1 for p in files if labels_of[p].exists())
    if n_with_labels == 0:
        sys.exit(f"no label files found (looked at e.g. {labels_of[files[0]]}); pass --labels DIR")
    cand = []
    for p in files:
        n = count_gt(labels_of[p], class_ids)
        if a.min_gt <= n <= a.max_gt:
            cand.append(p)
    print(f"{len(cand)} of them have {a.min_gt}-{a.max_gt} labelled people "
          f"({len(files) - n_with_labels} have no label file = background)")
    if not cand:
        sys.exit("nothing to score - check --labels / --min-gt / --max-gt")
    if a.sample and a.sample < len(cand):
        cand = sorted(random.Random(a.seed).sample(cand, a.sample))
        print(f"scoring a random sample of {len(cand)} (seed {a.seed})")

    # -- run every model on every candidate
    rows, t0 = [], time.time()
    for k, p in enumerate(cand, 1):
        prep = decode_image(p.read_bytes(), p.name)
        gt = read_gt(labels_of[p], prep.width, prep.height, class_ids)
        res = reg.run(prep)
        row = {"image": p.name, "path": str(p), "label_path": str(labels_of[p]), "width": prep.width, "height": prep.height, "n_gt": len(gt),
               "gate_pred": res["gate"]["predicted"], "gate_conf": max(res["gate"]["probs"] or [0]),
               "routed": "+".join(res["gate"]["routed"])}
        ok = True
        for r in res["results"]:
            if r["status"] == "error":
                ok = False
                break
            tp, fp, fn = match(r["detections"], gt, a.conf, a.iou)
            row.update({f"{r['id']}_tp": tp, f"{r['id']}_fp": fp, f"{r['id']}_fn": fn, f"{r['id']}_f1": f1_score(tp, fp, fn)})
        if ok:
            rows.append(row)
        if k % 10 == 0 or k == len(cand):
            eta = (time.time() - t0) / k * (len(cand) - k)
            print(f"  scored {k}/{len(cand)}  (~{eta:0.0f}s left)", end="\r", flush=True)
    print()
    if not rows:
        sys.exit("no image could be scored")

    # -- dataset-level context (so the pick can be described honestly)
    print(f"\nWhole scored set: {len(rows)} images @ conf>={a.conf}, IoU>={a.iou}")
    print(f"  {'model':<18}{'mean F1':>9}{'precision':>11}{'recall':>9}{'F1 > baseline':>16}")
    for mid in ids:
        tp = sum(r[f"{mid}_tp"] for r in rows); fp = sum(r[f"{mid}_fp"] for r in rows); fn = sum(r[f"{mid}_fn"] for r in rows)
        mean_f1 = float(np.mean([r[f"{mid}_f1"] for r in rows]))
        better = "-" if mid == "baseline" else f"{100 * np.mean([r[f'{mid}_f1'] > r['baseline_f1'] for r in rows]):.0f}% of images"
        print(f"  {mid:<18}{mean_f1:>9.3f}{tp / max(tp + fp, 1):>11.3f}{tp / max(tp + fn, 1):>9.3f}{better:>16}")
    if a.terrain:
        right = np.mean([r["routed"].split("+")[0] == a.terrain for r in rows])
        print(f"  MoE gate routes to '{a.terrain}' first on {100 * right:.0f}% of these images")

    # -- rank images for the requested story
    for r in rows:
        f1s = {m: r[f"{m}_f1"] for m in ids}
        if a.story == "all-good":
            r["score"] = min(f1s.values()); r["tiebreak"] = float(np.mean(list(f1s.values())))
            r["eligible"] = r["score"] >= a.min_f1
        else:
            ours_min = min(f1s[m] for m in ours)
            r["score"] = ours_min - f1s["baseline"]; r["tiebreak"] = ours_min
            r["eligible"] = ours_min >= a.min_f1 and r["score"] >= a.margin
        if a.terrain and r["routed"].split("+")[0] != a.terrain:
            r["eligible"] = False                    # MoE must also route this image correctly
    rows.sort(key=lambda r: (r["eligible"], r["score"], r["tiebreak"]), reverse=True)
    picks = rows[: a.top]
    n_ok = sum(r["eligible"] for r in rows)
    print(f"\n{n_ok}/{len(rows)} images meet the '{a.story}' criteria "
          f"({'min F1 >= %.2f' % a.min_f1}{', gap >= %.2f' % a.margin if a.story == 'ours-better' else ''}).")
    if n_ok == 0:
        print("!! none qualify - showing the closest images instead; consider a different story/threshold.")

    # -- copy + report
    a.out.mkdir(parents=True, exist_ok=True)
    cols = ["rank", "eligible", "score", "image", "width", "height", "n_gt", "gate_pred", "gate_conf", "routed"] + \
           [f"{m}_{k}" for m in ids for k in ("tp", "fp", "fn", "f1")]
    for rank, r in enumerate(rows, 1):
        r["rank"] = rank
    with open(a.out / "scores.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    print(f"\n  {'#':<3}{'image':<34}{'GT':>4}  " + "  ".join(f"{m[:12]:>12}" for m in ids) + "   gate")
    for r in picks:
        dst = a.out / f"{r['rank']:02d}_{r['image']}"
        shutil.copy2(r["path"], dst)
        if Path(r["label_path"]).exists():       # same stem as the copied image -> the demo finds it by file name
            shutil.copy2(r["label_path"], dst.with_suffix(".txt"))
        cells = "  ".join(f"{r[f'{m}_f1']:>5.2f} ({r[f'{m}_tp']}/{r['n_gt']})".rjust(12) for m in ids)
        print(f"  {r['rank']:<3}{r['image'][:33]:<34}{r['n_gt']:>4}  {cells}   {r['routed']}")
    print("\n(per-model cell = F1 (true positives / people in ground truth))")
    print(f"Copied {len(picks)} image(s) (+ their label files) to {a.out}  -  full per-image scores: {a.out / 'scores.csv'}")


if __name__ == "__main__":
    main()
