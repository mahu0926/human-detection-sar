"""Evaluate a YOLOv5 model on a test split, with or without SAHI slicing.

By default the images are sahi.dataset/test/images (Heridal). --test-list (or
sahi.eval.test_list) takes a file of image paths instead. For SeaDronesSee, use
the team's 1,047-image test set that eval_moe.py reports, not sds/test (1,547
images, SeaDronesSee's official val):

Usage (from the repo root):
    python -m baselines.sahi.eval_sahi               # SAHI sliced inference
    python -m baselines.sahi.eval_sahi --no-slice    # plain full-image inference
    python -m baselines.sahi.eval_sahi --weights weights/best_seabornsee.pt \
        --test-list baselines/sahi/splits/seadronessee_test.txt

--counts also runs the other mode (sliced vs full-image) on every image and
prints TP / FP / FN, precision, recall and detections per image for both, at
score >= 0.25 and IoU >= 0.5. It saves side-by-side images (no-slice | SAHI; GT
green, TP blue, FP red) of the 10 images where SAHI adds the most false positives
to <sahi.output_dir>/fp_examples/. The mAP line is unchanged.

Metrics come from torchmetrics (COCO style, 100 detections per image), so they are
not directly comparable to eval_moe.py, which follows YOLOv5's val.py.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from baselines.sahi.common import (
    label_path_for,
    load_boxes,
    load_gt,
    load_model,
    load_sahi_config,
    resolve,
    sliced_prediction,
    test_images,
)


def preds_to_tensors(result) -> dict:
    import torch

    preds = [p for p in result.object_prediction_list if p.category.id == 0]
    boxes = [p.bbox.to_xyxy() for p in preds]
    return {
        "boxes": torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4)),
        "labels": torch.tensor([p.category.id for p in preds], dtype=torch.long),
        "scores": torch.tensor([p.score.value for p in preds], dtype=torch.float32),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--no-slice", action="store_true", help="full-image inference instead of SAHI")
    ap.add_argument("--weights", default=None, help="override sahi.eval.weights")
    ap.add_argument("--test-list", default=None,
                    help="file of image paths to evaluate (overrides sahi.eval.test_list and sahi.dataset)")
    ap.add_argument("--counts", action="store_true",
                    help="also run the other mode; print TP/FP/FN at conf>=0.25, IoU>=0.5 and save FP examples")
    args = ap.parse_args()

    config = load_sahi_config(args.config)
    ev = config["eval"]
    paths = test_images(config, args.test_list or ev.get("test_list"))
    print(f"{len(paths)} test images")

    from PIL import Image
    from sahi.predict import get_prediction
    from torchmetrics.detection import MeanAveragePrecision

    model = load_model(args.weights or ev["weights"], ev["conf"], config["device"], ev["image_size"])
    metric = MeanAveragePrecision(iou_type="bbox")

    if args.counts:
        from baselines.sahi.counts import Totals, count_image, save_fp_examples
        plain, sliced = Totals(), Totals()

    times = []
    for img_path in paths:
        W, H = Image.open(img_path).size
        t0 = time.perf_counter()
        if args.no_slice:
            result = get_prediction(str(img_path), model)
        else:
            result = sliced_prediction(img_path, model, ev["slice"], ev["overlap"])
        times.append(time.perf_counter() - t0)
        metric.update([preds_to_tensors(result)], [load_gt(label_path_for(img_path), W, H)])
        if args.counts:
            # The other mode is not timed, so sec/img still describes the main mode only.
            other = (sliced_prediction(img_path, model, ev["slice"], ev["overlap"]) if args.no_slice
                     else get_prediction(str(img_path), model))
            gt_rows = load_boxes(label_path_for(img_path), W, H)
            res_plain, res_sliced = (result, other) if args.no_slice else (other, result)
            plain.add(count_image(res_plain, gt_rows))
            sliced.add(count_image(res_sliced, gt_rows))

    r = metric.compute()
    print("mAP50:", r["map_50"].item(),
          "mAP50-95:", r["map"].item(),
          "mAP_medium:", r["map_medium"].item(),
          "recall@100:", r["mar_100"].item(),
          "sec/img:", sum(times) / len(times))

    if args.counts:
        print(f"\nCounts at conf >= 0.25, IoU >= 0.5 ({len(paths)} images):")
        print(plain.line("no-slice"))
        print(sliced.line("SAHI"))
        out_dir = resolve(config["output_dir"]) / "fp_examples"
        saved = save_fp_examples(paths, plain, sliced, out_dir)
        print(f"\nSAHI minus no-slice FP, top {len(saved)} images -> {out_dir}")
        for dst, delta in saved:
            print(f"  {delta:+5d}  {dst.name}")


if __name__ == "__main__":
    main()
