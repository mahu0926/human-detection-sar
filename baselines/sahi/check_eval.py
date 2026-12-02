"""Sanity check: score the ground truth against itself.

If label loading is right, mAP should be 1.0. Needs no model or GPU.

Usage: python -m baselines.sahi.check_eval
"""

from __future__ import annotations

import argparse

from baselines.sahi.common import label_path_for, load_gt, load_sahi_config, test_images


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    paths = test_images(load_sahi_config(args.config))

    import torch
    from PIL import Image
    from torchmetrics.detection import MeanAveragePrecision

    metric = MeanAveragePrecision(iou_type="bbox")
    for img_path in paths:
        W, H = Image.open(img_path).size
        gt = load_gt(label_path_for(img_path), W, H)
        fake_pred = {**gt, "scores": torch.ones(len(gt["labels"]))}
        metric.update([fake_pred], [gt])

    r = metric.compute()
    print("mAP50:", r["map_50"].item(), "mAP50-95:", r["map"].item())


if __name__ == "__main__":
    main()
