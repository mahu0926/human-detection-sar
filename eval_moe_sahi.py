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

from eval_moe import _sync, collect_test_images, detection_metrics, load_gt, match
from moe.cache import prepare_gate_image
from moe.data import project_root
from moe.experts import ExpertBank
from moe.gate_data import build_transforms
from moe.gate_model import load_gate
from moe.utils import load_config, pick_device, set_seed

LABELS = {"vegetation": "Heridal_random test", "maritime": "SeaDronesSee team test", "urban": "NITC team test"}
ORDER = ("vegetation", "maritime", "urban")
COUNT_CONF = 0.25  # detections counted on mis-routed images


def repo_path(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else project_root() / path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/moe_teamsplit.yaml")
    ap.add_argument("--vegetation", choices=("plain", "sahi"), required=True)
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
    device = pick_device(args.device)
    out = repo_path(args.output)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; refusing to overwrite")
    out.mkdir(parents=True, exist_ok=True)

    tests = collect_test_images(config, "test", args.limit, 0)
    print(f"Device {device}  vegetation={args.vegetation}  test: " + ", ".join(f"{t} {len(f)}" for t, f in tests.items()))

    gate_path = repo_path(config["gate"]["weights"])
    gate, meta = load_gate(str(gate_path), device)
    transform = build_transforms(int(meta.get("input_size", config["input_size"])), train=False)

    bank = ExpertBank(config, device)
    weights = {"gate": str(gate_path)}
    experts = {}
    for name in names:
        if name == "vegetation" and args.vegetation == "sahi":
            continue
        model, _, _, w = bank.get(name, allow_fallback=False)
        model.conf, model.iou, model.max_det = float(ev["conf"]), float(ev["iou"]), int(ev["max_det"])
        experts[name], weights[name] = model, w
    sahi_ev = config["sahi"]["eval"]
    if args.vegetation == "sahi":
        w = repo_path(config["experts"]["vegetation_sahi"]["weights"])
        sahi_model = load_sahi_model(w, sahi_ev["conf"], str(device), sahi_ev["image_size"])
        weights["vegetation"] = f"{w} (SAHI slice {sahi_ev['slice']}, overlap {sahi_ev['overlap']}, " \
                                f"conf {sahi_ev['conf']}, image_size {sahi_ev['image_size']})"

    def run_expert(name: str, image: Image.Image) -> np.ndarray:
        if name == "vegetation" and args.vegetation == "sahi":
            # Same call as baselines/sahi/common.py::sliced_prediction (used by eval_sahi.py), but on the
            # already-decoded image instead of the file path, so decoding is not timed.
            size, overlap = sahi_ev["slice"], sahi_ev["overlap"]
            result = get_sliced_prediction(image, sahi_model, slice_height=size, slice_width=size,
                                           overlap_height_ratio=overlap, overlap_width_ratio=overlap)
            rows = [[*p.bbox.to_xyxy(), p.score.value] for p in result.object_prediction_list if p.category.id == person]
            return np.asarray(rows, np.float32).reshape(-1, 5)
        array = experts[name](image, size=imgsz).xyxy[0].detach().cpu().numpy().astype(np.float32)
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
                                "gate_s": t1 - t0, "expert_s": t2 - t1})
                bar.update(1)
    (out / "predictions.pkl").write_bytes(pickle.dumps({"records": records, "weights": weights}))

    # ---- scoring (eval_moe.py val.py-style)
    metrics = {}
    for terrain in [t for t in ORDER if t in tests]:
        recs = [r for r in records if r["terrain"] == terrain]
        correct = np.concatenate([match(r["gt"], r["pred"])[0] for r in recs])
        conf = np.concatenate([r["pred"][:, 4] for r in recs])
        m = detection_metrics(correct, conf, sum(len(r["gt"]) for r in recs))
        m.update(n_img=len(recs),
                 sec_per_img=float(np.mean([r["gate_s"] + r["expert_s"] for r in recs])),
                 gate_sec=float(np.mean([r["gate_s"] for r in recs])),
                 expert_sec=float(np.mean([r["expert_s"] for r in recs])),
                 routed=dict(Counter(r["routed"] for r in recs)),
                 missing_labels=sum(not r["has_label"] for r in recs))
        metrics[terrain] = m
    keys = ("p", "r", "map50", "map", "sec_per_img")
    metrics["mean"] = {k: float(np.mean([metrics[t][k] for t in metrics])) for k in keys}
    metrics["mean"]["sec_per_img_pooled"] = float(np.mean([r["gate_s"] + r["expert_s"] for r in records]))

    # ---- mis-routed images
    misrouted = []
    for r in records:
        if r["routed"] != r["terrain"]:
            keep = r["pred"][r["pred"][:, 4] >= COUNT_CONF]
            corr, _ = match(r["gt"], keep, thresholds=np.array([0.5]))
            misrouted.append({"image": Path(r["path"]).name, "test_set": r["terrain"], "routed": r["routed"],
                              "p_max": float(r["probs"].max()), "n_gt": len(r["gt"]),
                              f"det@{COUNT_CONF}": len(keep), f"tp@{COUNT_CONF}": int(corr[:, 0].sum()),
                              f"fp@{COUNT_CONF}": int((~corr[:, 0]).sum())})

    # ---- files
    with (out / "routing.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "test_set", "routed", *[f"p_{n}" for n in names], "n_gt", "n_pred", "gate_s", "expert_s"])
        for r in records:
            w.writerow([r["path"], r["terrain"], r["routed"], *[f"{v:.6f}" for v in r["probs"]],
                        len(r["gt"]), len(r["pred"]), f"{r['gate_s']:.5f}", f"{r['expert_s']:.5f}"])
    (out / "summary.json").write_text(json.dumps(
        {"variant": "MoE" if args.vegetation == "plain" else "MoE + SAHI", "routing": "top-1",
         "scoring": "eval_moe.py (YOLOv5 val.py-style)", "metrics": metrics, "misrouted": misrouted,
         "weights": weights, "device": str(device), "config": config["_config_path"]}, indent=2))

    variant = "MoE" if args.vegetation == "plain" else "MoE + SAHI"
    lines = [f"# {variant} (top-1) on the shared test sets", "",
             "Scoring: eval_moe.py's YOLOv5 val.py-style (P/R at max-F1 confidence, 101-point mAP).", "",
             "| Test set | img | persons | P | R | mAP@50 | mAP@50:95 | sec/img | routed m/u/v |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for t in [t for t in ORDER if t in metrics]:
        m = metrics[t]
        rt = "/".join(str(m["routed"].get(n, 0)) for n in names)
        lines.append(f"| {LABELS[t]} | {m['n_img']} | {m['n_gt']} | {m['p']:.3f} | {m['r']:.3f} | "
                     f"{m['map50']:.3f} | {m['map']:.3f} | {m['sec_per_img']:.4f} | {rt} |")
    mm = metrics["mean"]
    lines.append(f"| Mean over domains | | | {mm['p']:.3f} | {mm['r']:.3f} | {mm['map50']:.3f} | {mm['map']:.3f} | "
                 f"{mm['sec_per_img']:.4f} | |")
    lines += ["", f"Mis-routed images: {len(misrouted)}"]
    for m in misrouted:
        lines.append(f"- {m['image']} ({m['test_set']} -> {m['routed']}, p={m['p_max']:.3f}): "
                     f"{m[f'det@{COUNT_CONF}']} det, {m[f'fp@{COUNT_CONF}']} FP at conf>={COUNT_CONF}, {m['n_gt']} GT")
    lines += ["", "Weights:"] + [f"- {k}: {v}" for k, v in weights.items()]
    (out / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
