"""Compare the old fine-tuned gate with the semantic gate. Read-only: changes no weights.

A. Routing accuracy on the shared test split (old gate, zero-shot, probe, blend).
B. Held-out-dataset check: the probe is refit without NITC (or VisDrone) and asked to route
   that dataset, so it has never seen that camera. The old gate cannot be tested this way
   without retraining it.
C. Outside images: a folder with maritime/ urban/ vegetation/ sub-folders (labelled) and/or
   individual image files (unlabelled). This is the check that measures real terrain
   understanding.
D. End to end: cached expert predictions from eval_moe.py are re-routed with each gate and
   scored (mAP@50). When the semantic gate is unsure, two experts run and their boxes are
   merged (top-2), so routing stays inside the mixture of experts.

Usage:
    python eval_semantic_gate.py --test-cache <predictions.pkl> \
        --probe-dir ../gate_probe_set --images photo.png --output ../semantic_gate_eval
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression

from moe.cache import prepare_gate_image
from moe.data import CLASS_NAMES, IMAGE_EXTENSIONS, project_root
from moe.gate_data import build_transforms
from moe.gate_model import load_gate
from moe.semantic_gate import SemanticGate, abstain_mask, blend_probs, load_gate_state
from moe.utils import load_config, pick_device
from train_semantic_gate import enumerate_cache

FALLBACK = "base:MD-weighted"


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def confusion(y_true, y_pred, title: str) -> str:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rows = []
    for i, name in enumerate(CLASS_NAMES):
        m = y_true == i
        rows.append([name, *[int(((y_pred == j) & m).sum()) for j in range(len(CLASS_NAMES))]])
    return f"**{title}** (rows = true terrain, columns = routed to)\n\n" + table(["true", *CLASS_NAMES], rows)


class OldGate:
    def __init__(self, config: dict, device: torch.device):
        self.device = device
        path = project_root() / config["gate"]["weights"]
        self.model, meta = load_gate(str(path), device)
        self.tf = build_transforms(int(meta.get("input_size", config["input_size"])), train=False)

    @torch.no_grad()
    def probs(self, image: Image.Image) -> np.ndarray:
        x = self.tf(prepare_gate_image(image)).unsqueeze(0).to(self.device)
        return torch.softmax(self.model(x), 1)[0].cpu().numpy()


def routing_accuracy(rows, clean, labels, split, state, old: OldGate) -> tuple[str, dict]:
    test = split == "test"
    p = blend_probs(clean[test], state.head_w, state.head_b, state.text_w, state.alpha)
    ab = abstain_mask(p["probe"], p["zeroshot"], p["blend"], state.tau)
    y = labels[test]
    old_pred = []
    for r in [r for r, t in zip(rows, test) if t]:
        with Image.open(r["path"]) as im:  # cached images are already gate-sized
            x = old.tf(im.convert("RGB")).unsqueeze(0).to(old.device)
        with torch.no_grad():
            old_pred.append(int(old.model(x).argmax(1)))
    result = {
        "Old gate (MobileNetV3)": float(np.mean(np.array(old_pred) == y)),
        "Zero-shot CLIP": float(np.mean(p["zeroshot"].argmax(1) == y)),
        "CLIP linear probe": float(np.mean(p["probe"].argmax(1) == y)),
        "Semantic gate (blend)": float(np.mean(p["blend"].argmax(1) == y)),
    }
    text = table(["Router", f"Accuracy on {int(test.sum())} test images"], [[k, f"{v:.4f}"] for k, v in result.items()])
    text += f"\n\nThe semantic gate abstains on {ab.mean():.1%} of test images (votes disagree or confidence < {state.tau})."
    text += "\n\n" + confusion(y, old_pred, "Old gate") + "\n\n" + confusion(y, p["blend"].argmax(1), "Semantic gate")
    return text, result


def held_out(clean, labels, split, dataset, c: float) -> str:
    out = []
    for held, name in (("ntic", "NITC (rooftop / oblique views)"), ("visdrone", "VisDrone (city streets)")):
        keep = (split == "train") & (dataset != held)
        clf = LogisticRegression(C=c, max_iter=2000, class_weight="balanced").fit(clean[keep], labels[keep])
        m = dataset == held
        out.append([name, f"{int(m.sum())}", f"{np.mean(clf.predict(clean[m]) == labels[m]):.4f}"])
    return table(["Dataset never seen by the probe", "Images", "Routed to urban"], out)


def gather_outside(probe_dir: Path | None, images: list[str]) -> list[tuple[Path, str | None]]:
    items: list[tuple[Path, str | None]] = []
    if probe_dir and probe_dir.is_dir():
        for cls in CLASS_NAMES:
            for p in sorted((probe_dir / cls).glob("*")) if (probe_dir / cls).is_dir() else []:
                if p.suffix.lower() in IMAGE_EXTENSIONS:
                    items.append((p, cls))
    items += [(Path(p), None) for p in images]
    return items


def outside_eval(items, sg: SemanticGate, old: OldGate) -> tuple[str, dict]:
    rows, stats = [], {k: [0, 0] for k in ("old", "zeroshot", "probe", "semantic")}
    abst = [0, 0]
    hist = {k: ([], []) for k in stats}
    for path, truth in items:
        with Image.open(path) as im:
            im = im.convert("RGB")
            o = old.probs(im)
            s = sg.predict(im)
        preds = {
            "old": CLASS_NAMES[int(o.argmax())],
            "zeroshot": CLASS_NAMES[int(s["zeroshot"].argmax())],
            "probe": CLASS_NAMES[int(s["probe"].argmax())],
            "semantic": s["label"],
        }
        if truth:
            for k, v in preds.items():
                stats[k][0] += int(v == truth)
                stats[k][1] += 1
                hist[k][0].append(CLASS_NAMES.index(truth))
                hist[k][1].append(CLASS_NAMES.index(v))
            abst[0] += int(s["abstain"])
            abst[1] += 1
        rows.append([path.name[:34], truth or "?", f"{preds['old']} ({o.max():.2f})", preds["zeroshot"], preds["probe"],
                     f"{preds['semantic']}{' (abstain)' if s['abstain'] else ''}"])
    text = table(["Image", "Truth", "Old gate", "Zero-shot", "Probe", "Semantic gate"], rows)
    summary = {}
    if abst[1]:
        acc = [[{"old": "Old gate", "zeroshot": "Zero-shot CLIP", "probe": "CLIP linear probe", "semantic": "Semantic gate (blend)"}[k],
                f"{v[0]}/{v[1]}", f"{v[0] / v[1]:.3f}"] for k, v in stats.items()]
        text = table(["Router", "Correct", "Accuracy"], acc) + f"\n\nSemantic gate abstains on {abst[0]}/{abst[1]} outside images.\n\n"
        text += confusion(*hist["old"], "Old gate") + "\n\n" + confusion(*hist["semantic"], "Semantic gate") + "\n\n"
        text += "<details><summary>Every image</summary>\n\n" + table(["Image", "Truth", "Old gate", "Zero-shot", "Probe", "Semantic gate"], rows) + "\n\n</details>"
        summary = {k: v[0] / v[1] for k, v in stats.items()}
    return text, summary


def end_to_end(cache_path: Path, sg: SemanticGate, device, config: dict) -> tuple[str, dict]:
    import eval_moe

    cache = pickle.loads(cache_path.read_bytes())
    names, records = list(cache["names"]), cache["records"]
    for i, rec in enumerate(records):
        with Image.open(rec["path"]) as im:
            out = sg.predict(im.convert("RGB"))
        rec["sg_probs"], rec["sg_abstain"] = out["probs"], out["abstain"]
        if i % 200 == 0:
            print(f"  semantic gate on test image {i}/{len(records)}", flush=True)

    def pick(probs_key):
        def fn(rec):
            c = int(np.argmax(rec[probs_key]))
            return rec["preds"][names[c]], [c]
        return fn

    ev = config.get("eval", {})
    merge_iou = float(config["experts"].get("merge_iou", 0.5))
    max_det = int(ev.get("max_det", 300))

    def top2_when_unsure(rec):
        """Stays inside the MoE: when the gate is unsure, run its two best experts and merge."""
        order = [int(i) for i in np.argsort(-rec["sg_probs"])]
        chosen = order[:2] if rec["sg_abstain"] else order[:1]
        return eval_moe.combine([rec["preds"][names[c]] for c in chosen], merge_iou, max_det), chosen

    methods = {
        "MoE, old gate": ("a", pick("probs")),
        "MoE, semantic gate (top-1)": ("b", pick("sg_probs")),
        "MoE, semantic gate (top-2 when unsure)": ("c", top2_when_unsure),
        "MoE, perfect routing (upper bound)": ("d", lambda r: (r["preds"][r["terrain"]], [names.index(r["terrain"])])),
    }
    if FALLBACK in cache["model_keys"]:
        methods["Multi-domain weighted (no gate)"] = ("e", lambda r: (r["preds"][FALLBACK], []))
    metrics, _ = eval_moe.score(records, methods, names)
    cols = [*names, "Macro avg"]
    rows = [[label, *[f"{metrics[label].get(t, {}).get('map50', 0):.3f}" for t in cols]] for label in methods]
    routed = {
        "old": float(np.mean([names[int(np.argmax(r["probs"]))] == r["terrain"] for r in records])),
        "semantic": float(np.mean([names[int(np.argmax(r["sg_probs"]))] == r["terrain"] for r in records])),
        "fallback_rate": float(np.mean([r["sg_abstain"] for r in records])),
    }
    text = table(["Method (mAP@50)", *cols], rows)
    text += f"\n\nThe gate was unsure on {routed['fallback_rate']:.1%} of images, so two experts ran on those."
    return text, {"map50": {k: metrics[k] for k in methods}, **routed}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--weights", default="weights/semantic_gate.pt")
    parser.add_argument("--features-dir", default="gate_cache/semantic")
    parser.add_argument("--test-cache", default=None)
    parser.add_argument("--probe-dir", default=None)
    parser.add_argument("--images", nargs="*", default=[])
    parser.add_argument("--output", default="runs/semantic_gate_eval")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    root = project_root()
    config = load_config(args.config)
    device = pick_device(args.device)
    state = load_gate_state(root / args.weights)
    ckpt = torch.load(str(root / args.weights), map_location="cpu", weights_only=False)
    old = OldGate(config, device)
    sg = SemanticGate(root / args.weights, device)

    rows = enumerate_cache(root)
    data = np.load(root / args.features_dir / "clean.npz", allow_pickle=True)
    clean = data["feats"]
    labels = np.array([r["label"] for r in rows])
    split = np.array([r["split"] for r in rows])
    dataset = np.array([r["dataset"] for r in rows])

    out = Path(args.output)
    if not out.is_absolute():
        out = root / out
    out.mkdir(parents=True, exist_ok=True)
    report, summary = ["# Semantic gate evaluation", ""], {}

    text, summary["routing_accuracy"] = routing_accuracy(rows, clean, labels, split, state, old)
    report += ["## A. Routing accuracy on the shared test split", "", text, ""]
    report += ["## B. Held-out dataset (probe refit without it)", "", held_out(clean, labels, split, dataset, float(ckpt.get("C", 10.0))), ""]

    items = gather_outside(Path(args.probe_dir) if args.probe_dir else None, args.images)
    if items:
        text, summary["outside"] = outside_eval(items, sg, old)
        report += [f"## C. Outside images ({len(items)})", "", text, ""]
    if args.test_cache:
        text, summary["end_to_end"] = end_to_end(Path(args.test_cache), sg, device, config)
        report += ["## D. End to end on the shared test set", "", text, ""]

    (out / "report.md").write_text("\n".join(report))
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("\n".join(report))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
