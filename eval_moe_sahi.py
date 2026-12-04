"""Routed MoE evaluation (top-1). Each expert's weights and mode (plain or SAHI) come from the config.

Each test image goes through the gate once and then only through the expert it is
routed to, so per-image time is gate + one expert, as deployed.

Config (experts block):
    weights: {maritime: ..., urban: ..., vegetation: ...}
    mode:    {maritime: plain|sahi, urban: plain|sahi, vegetation: plain|sahi}   # missing = plain

  plain  full image, loaded and run as in eval_moe.py (local YOLOv5 repo, eval.conf /
         eval.iou / eval.max_det, experts.image_size)
  sahi   sliced inference with the sahi.eval settings eval_sahi.py uses (conf, image_size,
         slice, overlap; SAHI default postprocess, which SAHI itself switches to NMS/IOU 0.5
         at conf 0.001). Same call as baselines/sahi/common.py::sliced_prediction, but on the
         already-decoded image.

Scoring is eval_moe.py's YOLOv5 val.py-style scoring (same functions are imported):
person class only, mAP@0.5 and mAP@0.5:0.95 with 101-point interpolation, P and R at
the max-F1 confidence, per test set and the mean over the three test sets.
Fixed-threshold counts (TP / FP / FN at score >= 0.25, IoU >= 0.5) follow
baselines/sahi/counts.py (greedy matching in descending score order).

sec/img = gate + routed expert, CUDA-synchronised, image already decoded (as eval_moe.py
times it). Each model gets one untimed warm-up call first.

Usage (from the repo root):
    python eval_moe_sahi.py --config configs/moe_tiles_sahi.yaml --output runs/moe_tiles_sahi_eval_teamsplit
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import time
from collections import Counter
from pathlib import Path

# Sets TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD and the huggingface alias before torch loads checkpoints.
from baselines.sahi.common import load_model as load_sahi_model  # noqa: I001

import numpy as np
import torch
from PIL import Image, ImageOps
from sahi.predict import get_sliced_prediction
from tqdm import tqdm

from baselines.sahi.counts import COUNT_CONF, COUNT_IOU, iou_matrix
from eval_moe import _sync, collect_test_images, detection_metrics, load_gt, match
from moe.cache import prepare_gate_image
from moe.data import project_root
from moe.experts import ExpertBank
from moe.gate_data import build_transforms
from moe.gate_model import load_gate
from moe.utils import load_config, pick_device, set_seed

LABELS = {"vegetation": "Heridal_random test", "maritime": "SeaDronesSee team test", "urban": "NITC team test"}
ORDER = ("vegetation", "maritime", "urban")
MODES = ("plain", "sahi")


def repo_path(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else project_root() / path


def fixed_counts(gt: np.ndarray, pred: np.ndarray) -> tuple[int, int, int]:
    """TP, FP, FN at score >= COUNT_CONF, IoU >= COUNT_IOU, as baselines/sahi/counts.py::count_image."""
    dets = pred[pred[:, 4] >= COUNT_CONF]
    dets = dets[np.argsort(-dets[:, 4], kind="stable")][:, :4]
    ious = iou_matrix(dets, gt)
    taken = np.zeros(len(gt), bool)
    tp = 0
    for i in range(len(dets)):
        if not len(gt):
            break
        cand = np.where(taken, -1.0, ious[i])
        j = int(cand.argmax())
        if cand[j] >= COUNT_IOU:
            taken[j] = True
            tp += 1
    return tp, len(dets) - tp, len(gt) - tp


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--limit", type=int, default=0, help="images per test set (0 = all)")
    args = ap.parse_args()

    config = load_config(args.config)
    set_seed(0)
    names = list(config["class_names"])
    ev = config["eval"]
    person = int(ev.get("person_class", 0))
    imgsz = int(config["experts"]["image_size"])
    modes = {n: (config["experts"].get("mode") or {}).get(n, "plain") for n in names}
    bad = {n: m for n, m in modes.items() if m not in MODES}
    if bad:
        raise ValueError(f"experts.mode must be one of {MODES}: {bad}")
    device = pick_device(args.device)
    out = repo_path(args.output)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; refusing to overwrite")
    out.mkdir(parents=True, exist_ok=True)

    tests = collect_test_images(config, "test", args.limit, 0)
    print(f"Device {device}  modes {modes}  test: " + ", ".join(f"{t} {len(f)}" for t, f in tests.items()))

    gate_path = repo_path(config["gate"]["weights"])
    gate, meta = load_gate(str(gate_path), device)
    transform = build_transforms(int(meta.get("input_size", config["input_size"])), train=False)

    bank = ExpertBank(config, device)
    sahi_ev = config["sahi"]["eval"]
    weights = {"gate": str(gate_path)}
    models = {}
    for name in names:
        if modes[name] == "plain":
            model, _, _, w = bank.get(name, allow_fallback=False)
            model.conf, model.iou, model.max_det = float(ev["conf"]), float(ev["iou"]), int(ev["max_det"])
            models[name], weights[name] = model, f"{w} (plain, imgsz {imgsz})"
        else:
            w = repo_path(config["experts"]["weights"][name])
            models[name] = load_sahi_model(w, sahi_ev["conf"], str(device), sahi_ev["image_size"])
            weights[name] = (f"{w} (SAHI slice {sahi_ev['slice']}, overlap {sahi_ev['overlap']}, "
                             f"conf {sahi_ev['conf']}, image_size {sahi_ev['image_size']})")

    def run_expert(name: str, image: Image.Image) -> np.ndarray:
        if modes[name] == "sahi":
            size, overlap = sahi_ev["slice"], sahi_ev["overlap"]
            result = get_sliced_prediction(image, models[name], slice_height=size, slice_width=size,
                                           overlap_height_ratio=overlap, overlap_width_ratio=overlap)
            rows = [[*p.bbox.to_xyxy(), p.score.value] for p in result.object_prediction_list if p.category.id == person]
            return np.asarray(rows, np.float32).reshape(-1, 5)
        array = models[name](image, size=imgsz).xyxy[0].detach().cpu().numpy().astype(np.float32)
        array = array[array[:, 5] == person] if len(array) else array.reshape(0, 6)
        return array[:, :5]

    # Untimed warm-up of every model on the first image.
    with Image.open(next(iter(tests.values()))[0]) as h:
        warm = ImageOps.exif_transpose(h).convert("RGB")
    with torch.no_grad():
        gate(transform(prepare_gate_image(warm)).unsqueeze(0).to(device))
        for name in names:
            run_expert(name, warm)
    _sync(device)

    records = []
    with torch.no_grad(), tqdm(total=sum(map(len, tests.values())), desc="images") as bar:
        for terrain, files in tests.items():
            for path in files:
                with Image.open(path) as h:
                    image = ImageOps.exif_transpose(h).convert("RGB")
                gt, has_label = load_gt(path, *image.size, person)
                t0 = time.perf_counter()
                x = transform(prepare_gate_image(image)).unsqueeze(0).to(device)
                probs = torch.softmax(gate(x), dim=1)[0].cpu().numpy()
                _sync(device)
                t1 = time.perf_counter()
                routed = names[int(np.argmax(probs))]
                pred = run_expert(routed, image)
                _sync(device)
                t2 = time.perf_counter()
                records.append({"path": str(path), "terrain": terrain, "gt": gt, "has_label": has_label,
                                "probs": probs, "routed": routed, "pred": pred,
                                "gate_s": t1 - t0, "expert_s": t2 - t1, "counts": fixed_counts(gt, pred)})
                bar.update(1)
    (out / "predictions.pkl").write_bytes(pickle.dumps({"records": records, "weights": weights, "modes": modes}))

    # ---- scoring (eval_moe.py val.py-style) + fixed-threshold counts
    metrics = {}
    for terrain in [t for t in ORDER if t in tests]:
        recs = [r for r in records if r["terrain"] == terrain]
        correct = np.concatenate([match(r["gt"], r["pred"])[0] for r in recs])
        conf = np.concatenate([r["pred"][:, 4] for r in recs])
        m = detection_metrics(correct, conf, sum(len(r["gt"]) for r in recs))
        tp, fp, fn = (int(sum(r["counts"][k] for r in recs)) for k in range(3))
        m.update(n_img=len(recs), tp=tp, fp=fp, fn=fn,
                 sec_per_img=float(np.mean([r["gate_s"] + r["expert_s"] for r in recs])),
                 gate_sec=float(np.mean([r["gate_s"] for r in recs])),
                 expert_sec=float(np.mean([r["expert_s"] for r in recs])),
                 routed=dict(Counter(r["routed"] for r in recs)),
                 missing_labels=sum(not r["has_label"] for r in recs))
        metrics[terrain] = m
    domains = list(metrics)
    metrics["mean"] = {k: float(np.mean([metrics[t][k] for t in domains])) for k in ("p", "r", "map50", "map", "sec_per_img")}
    metrics["mean"].update({k: int(sum(metrics[t][k] for t in domains)) for k in ("tp", "fp", "fn")})
    metrics["mean"]["sec_per_img_pooled"] = float(np.mean([r["gate_s"] + r["expert_s"] for r in records]))

    misrouted = []
    for r in records:
        if r["routed"] != r["terrain"]:
            tp, fp, fn = r["counts"]
            misrouted.append({"image": Path(r["path"]).name, "test_set": r["terrain"], "routed": r["routed"],
                              "p_max": float(r["probs"].max()), "n_gt": len(r["gt"]), "tp": tp, "fp": fp, "fn": fn})

    # ---- files
    with (out / "routing.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "test_set", "routed", *[f"p_{n}" for n in names], "n_gt", "n_pred",
                    "tp@0.25", "fp@0.25", "fn@0.25", "gate_s", "expert_s"])
        for r in records:
            w.writerow([r["path"], r["terrain"], r["routed"], *[f"{v:.6f}" for v in r["probs"]],
                        len(r["gt"]), len(r["pred"]), *r["counts"], f"{r['gate_s']:.5f}", f"{r['expert_s']:.5f}"])
    (out / "summary.json").write_text(json.dumps(
        {"routing": "top-1", "modes": modes, "scoring": "eval_moe.py (YOLOv5 val.py-style)",
         "counts": f"score >= {COUNT_CONF}, IoU >= {COUNT_IOU} (baselines/sahi/counts.py)",
         "metrics": metrics, "misrouted": misrouted, "weights": weights, "device": str(device),
         "config": config["_config_path"]}, indent=2))

    lines = [f"# MoE (top-1) on the shared test sets: " + ", ".join(f"{n} {m}" for n, m in modes.items()), "",
             "Scoring: eval_moe.py's YOLOv5 val.py-style (P/R at max-F1 confidence, 101-point mAP). "
             f"TP/FP/FN at score >= {COUNT_CONF}, IoU >= {COUNT_IOU}.", "",
             "| Test set | img | persons | P | R | mAP@50 | mAP@50:95 | sec/img | TP | FP | FN | routed m/u/v |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for t in domains:
        m = metrics[t]
        rt = "/".join(str(m["routed"].get(n, 0)) for n in names)
        lines.append(f"| {LABELS[t]} | {m['n_img']} | {m['n_gt']} | {m['p']:.3f} | {m['r']:.3f} | {m['map50']:.3f} | "
                     f"{m['map']:.3f} | {m['sec_per_img']:.4f} | {m['tp']} | {m['fp']} | {m['fn']} | {rt} |")
    mm = metrics["mean"]
    lines.append(f"| Mean over domains (counts: total) | | | {mm['p']:.3f} | {mm['r']:.3f} | {mm['map50']:.3f} | "
                 f"{mm['map']:.3f} | {mm['sec_per_img']:.4f} | {mm['tp']} | {mm['fp']} | {mm['fn']} | |")
    lines += ["", f"Mis-routed images: {len(misrouted)}"]
    for m in misrouted:
        lines.append(f"- {m['image']} ({m['test_set']} -> {m['routed']}, p={m['p_max']:.3f}): "
                     f"TP {m['tp']}, FP {m['fp']}, FN {m['fn']}, {m['n_gt']} GT")
    lines += ["", "Weights:"] + [f"- {k}: {v}" for k, v in weights.items()]
    (out / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
