"""Compare SAHI and standard inference on one image and save both visualizations.

Uses stock COCO yolov5s by default; set sahi.demo in config.yaml.

Usage: python -m baselines.sahi.demo_sahi
"""

from __future__ import annotations

import argparse

from baselines.sahi.common import existing, load_model, load_sahi_config, resolve, sliced_prediction


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    config = load_sahi_config(args.config)
    demo = config["demo"]
    image = existing(f"{config['dataset']}/test/images/{demo['image']}")

    from sahi.predict import get_prediction

    model = load_model(demo["weights"], demo["conf"], config["device"])
    result_sahi = sliced_prediction(image, model, demo["slice"], demo["overlap"])
    result_standard = get_prediction(str(image), model)

    out_dir = resolve(config["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, result in [("sahi", result_sahi), ("standard", result_standard)]:
        people = [p for p in result.object_prediction_list if p.category.name == "person"]
        print(f"{name}: {len(people)} people, {len(result.object_prediction_list)} total detections")
        result.export_visuals(export_dir=str(out_dir), file_name=f"test_{name}", hide_labels=True)


if __name__ == "__main__":
    main()
