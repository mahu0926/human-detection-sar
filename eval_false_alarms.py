"""Deployment-aware evaluation: people found per false alarm, and threshold transfer.

mAP summarises every confidence threshold at once. A search-and-rescue operator
instead works at one threshold, and has to review every alert it raises. This script
reports, from cached predictions (eval_moe.py's predictions.pkl):

  A. Recall at a fixed false-alarm budget (false alarms per image), per terrain.
     This is the FROC view: how many people are found for a given review workload.
  B. Threshold transfer. A threshold is set on a calibration split (e.g. validation)
     to give a target false-alarm rate, then applied to the test split in two ways:
       - one global threshold for every terrain, and
       - one threshold per terrain, chosen by the terrain gate at run time.
     It reports the false-alarm rate actually obtained on test per terrain, and the
     recall, so a threshold that floods the operator in one terrain is visible.
  C. "Is anyone in this frame?" (image-level AUROC from the highest confidence).

Definitions. A detection is a true positive if it overlaps (IoU >= --iou) a person
not already matched by a higher-confidence detection, otherwise a false alarm.
Matching goes in descending confidence, so raising the threshold never changes the
status of the detections that remain. This differs slightly from the YOLOv5 val.py
matching behind the mAP tables, which matches by IoU.

Usage:
    python eval_false_alarms.py --test-cache runs/moe_eval_sar/predictions.pkl \
        --calib-cache <val predictions.pkl> --output runs/false_alarm_eval
Both caches come from eval_moe.py (its --output folder holds predictions.pkl).
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

MOE = "MoE (gate top-1)"
PRETTY = {"base:MD-weighted": "Multi-domain (weighted)"}


# ----------------------------------------------------------------- matching

def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    area_a = np.clip(a[:, 2:] - a[:, :2], 0, None).prod(1)
    area_b = np.clip(b[:, 2:] - b[:, :2], 0, None).prod(1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def match_by_confidence(gt: np.ndarray, pred: np.ndarray, iou_thr: float) -> tuple[np.ndarray, np.ndarray]:
    """Greedy matching in descending confidence. Returns (confidences desc, true-positive flags)."""
    pred = pred[np.argsort(-pred[:, 4])] if len(pred) else pred.reshape(0, 5)
    tp = np.zeros(len(pred), bool)
    if len(gt) and len(pred):
        iou = iou_matrix(pred[:, :4], gt[:, :4])
        free = np.ones(len(gt), bool)
        for i in range(len(pred)):
            cand = np.where(free, iou[i], -1.0)
            j = int(cand.argmax())
            if cand[j] >= iou_thr:
                tp[i] = True
                free[j] = False
    return pred[:, 4].astype(np.float64), tp


# ------------------------------------------------------------------- items

def method_list(cache: dict) -> list[str]:
    return [MOE] + [k for k in cache["model_keys"] if k.startswith("base:")]


def method_preds(rec: dict, method: str, names: list[str]) -> np.ndarray:
    if method == MOE:
        return rec["preds"][names[int(np.argmax(rec["probs"]))]]
    return rec["preds"][method]


def build_items(cache: dict, method: str, iou_thr: float) -> list[dict]:
    names = list(cache["names"])
    items = []
    for rec in cache["records"]:
        conf, tp = match_by_confidence(np.asarray(rec["gt"]), np.asarray(method_preds(rec, method, names)), iou_thr)
        items.append({
            "terrain": rec["terrain"],
            "gate": names[int(np.argmax(rec["probs"]))],
            "conf": conf, "tp": tp, "n_gt": len(rec["gt"]),
        })
    return items


# ----------------------------------------------------------------- measures

def realized(items: list[dict], thr_of) -> dict:
    """Recall and false alarms per image when each image uses threshold thr_of(item)."""
    tp = fp = n_gt = 0
    for it in items:
        keep = it["conf"] >= thr_of(it)
        tp += int(it["tp"][keep].sum())
        fp += int((~it["tp"][keep]).sum())
        n_gt += it["n_gt"]
    return {"recall": tp / max(n_gt, 1), "fp_per_img": fp / max(len(items), 1), "n_img": len(items), "n_gt": n_gt}


def threshold_for_budget(items: list[dict], budget: float) -> float:
    """Lowest threshold whose false alarms per image stay within the budget on these items."""
    if not items or not sum(len(it["conf"]) for it in items):
        return 1.0
    conf = np.concatenate([it["conf"] for it in items])
    is_fp = np.concatenate([~it["tp"] for it in items])
    order = np.argsort(-conf)
    conf, cum_fp = conf[order], np.cumsum(is_fp[order])
    k = int(np.searchsorted(cum_fp, budget * len(items), side="right"))  # detections allowed in
    if k == 0:
        return float(conf[0]) + 1e-6
    if k >= len(conf):
        return float(conf[-1])
    return float((conf[k - 1] + conf[k]) / 2)


def froc_curve(items: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    conf = np.concatenate([it["conf"] for it in items]) if items else np.zeros(0)
    tp = np.concatenate([it["tp"] for it in items]) if items else np.zeros(0, bool)
    order = np.argsort(-conf)
    tp = tp[order]
    n_gt = max(sum(it["n_gt"] for it in items), 1)
    return np.cumsum(~tp) / max(len(items), 1), np.cumsum(tp) / n_gt


def image_auroc(items: list[dict]) -> float | None:
    labels = np.array([it["n_gt"] > 0 for it in items])
    if labels.all() or not labels.any():
        return None
    from sklearn.metrics import roc_auc_score

    scores = np.array([it["conf"].max() if len(it["conf"]) else 0.0 for it in items])
    return float(roc_auc_score(labels, scores))


# ------------------------------------------------------------------- report

def fmt(v, digits=3):
    return "n/a" if v is None else f"{v:.{digits}f}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--test-cache", required=True, help="eval_moe.py predictions.pkl for the test split")
    p.add_argument("--calib-cache", default=None, help="predictions.pkl for the calibration split (e.g. val)")
    p.add_argument("--budgets", type=float, nargs="+", default=[0.05, 0.1, 0.25, 0.5, 1.0],
                   help="false alarms per image for table A")
    p.add_argument("--report-budgets", type=float, nargs="+", default=[0.1, 0.5], help="budgets for table B")
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--output", default="runs/false_alarm_eval")
    args = p.parse_args()

    test = pickle.load(open(args.test_cache, "rb"))
    calib = pickle.load(open(args.calib_cache, "rb")) if args.calib_cache else None
    names = list(test["names"])
    methods = method_list(test)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    t_items = {m: build_items(test, m, args.iou) for m in methods}
    c_items = {m: build_items(calib, m, args.iou) for m in methods if m in method_list(calib)} if calib else {}
    by_terrain = lambda items, t: [it for it in items if it["terrain"] == t]
    label = lambda m: PRETTY.get(m, m)

    n_img = {t: len(by_terrain(t_items[methods[0]], t)) for t in names}
    n_gt = {t: sum(it["n_gt"] for it in by_terrain(t_items[methods[0]], t)) for t in names}
    empty = {t: sum(it["n_gt"] == 0 for it in by_terrain(t_items[methods[0]], t)) for t in names}
    md = ["# False-alarm evaluation", "",
          f"Test predictions: `{args.test_cache}`" + (f"; calibration predictions: `{args.calib_cache}`" if calib else "; no calibration split given"),
          f"Test images: " + ", ".join(f"{t} {n_img[t]} ({n_gt[t]} persons, {empty[t]} without any)" for t in names),
          f"A detection is a true positive at IoU >= {args.iou}, matched in descending confidence; otherwise it is a false alarm.", ""]
    summary: dict = {"iou": args.iou, "A": {}, "B": {}, "C": {}}

    # ---- A: recall at fixed false-alarm budget (threshold picked on the test split itself = best case)
    md += ["## A. Recall at a fixed false-alarm budget (best case: threshold picked on the test split)", "",
           "| Terrain | Model | " + " | ".join(f"{b:g} FP/img" for b in args.budgets) + " |",
           "|---|---|" + "---|" * len(args.budgets)]
    for t in names:
        for m in methods:
            its = by_terrain(t_items[m], t)
            row = []
            for b in args.budgets:
                thr = threshold_for_budget(its, b)
                r = realized(its, lambda it, thr=thr: thr)
                row.append(r["recall"])
                summary["A"].setdefault(t, {}).setdefault(label(m), {})[str(b)] = {"recall": r["recall"], "fp_per_img": r["fp_per_img"]}
            md.append(f"| {t} | {label(m)} | " + " | ".join(fmt(v) for v in row) + " |")
    md.append("")

    # ---- B: threshold transfer
    if calib:
        md += ["## B. Does a threshold set on the calibration split hold on test?", "",
               "Target = false alarms per image on the calibration split. *Global* uses one threshold for every image; "
               "*terrain-aware* uses the threshold of the terrain the gate picks for each image. "
               "FP/img is what was obtained on test (target in the first column); recall is the share of people found.", "",
               "| Target FP/img | Model | Thresholds | " + " | ".join(f"FP/img {t}" for t in names) + " | " +
               " | ".join(f"recall {t}" for t in names) + " | macro recall |",
               "|---|---|---|" + "---|" * (2 * len(names) + 1)]
        for b in args.report_budgets:
            for m in methods:
                if m not in c_items:
                    continue
                pooled = threshold_for_budget(c_items[m], b)
                per_t = {t: threshold_for_budget(by_terrain(c_items[m], t), b) for t in names}
                for scen, thr_of, desc in (
                    ("global", lambda it, pooled=pooled: pooled, f"one: {pooled:.2f}"),
                    ("terrain-aware", lambda it, per_t=per_t: per_t[it["gate"]], " / ".join(f"{per_t[t]:.2f}" for t in names)),
                ):
                    res = {t: realized(by_terrain(t_items[m], t), thr_of) for t in names}
                    macro = float(np.mean([res[t]["recall"] for t in names]))
                    md.append(f"| {b:g} | {label(m)} ({scen}) | {desc} | " + " | ".join(fmt(res[t]["fp_per_img"]) for t in names)
                              + " | " + " | ".join(fmt(res[t]["recall"]) for t in names) + f" | {macro:.3f} |")
                    summary["B"].setdefault(str(b), {}).setdefault(label(m), {})[scen] = {
                        "thresholds": per_t if scen == "terrain-aware" else pooled,
                        "test": {t: res[t] for t in names}, "macro_recall": macro}
        md += ["", "Thresholds for terrain-aware rows are listed in terrain order: " + ", ".join(names) + ".", ""]

    # ---- C: image-level presence
    md += ["## C. Is anyone in this frame? (image-level AUROC from the highest detection confidence)", "",
           "| Terrain | Model | AUROC |", "|---|---|---|"]
    for t in names:
        for m in methods:
            a = image_auroc(by_terrain(t_items[m], t))
            summary["C"].setdefault(t, {})[label(m)] = a
            md.append(f"| {t} | {label(m)} | {fmt(a)} |")
    md += ["", "n/a means every (or no) frame in that terrain contains a person, so the score is undefined.", ""]

    # ---- FROC plot
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, len(names), figsize=(4.6 * len(names), 3.8), sharey=True)
        for ax, t in zip(np.atleast_1d(axes), names):
            for m in methods:
                x, y = froc_curve(by_terrain(t_items[m], t))
                keep = x > 0
                ax.plot(x[keep], y[keep], label=label(m))
            for b in args.report_budgets:
                ax.axvline(b, color="gray", ls=":", lw=0.8)
            ax.set_xscale("log")
            ax.set_xlim(0.01, 10)
            ax.set_ylim(0, 1.02)
            ax.set_title(t)
            ax.set_xlabel("false alarms per image")
            ax.grid(alpha=0.3)
        np.atleast_1d(axes)[0].set_ylabel("recall (people found)")
        np.atleast_1d(axes)[0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "froc.png", dpi=150)
        md += ["![FROC](froc.png)", ""]
    except Exception as exc:  # plotting is optional
        md += [f"(FROC plot skipped: {exc})", ""]

    (out / "report.md").write_text("\n".join(md) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("\n".join(md))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
