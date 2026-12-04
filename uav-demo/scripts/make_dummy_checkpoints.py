#!/usr/bin/env python3
"""Write RANDOM-WEIGHT checkpoints in the real file formats.

For smoke-testing the real inference path (loading, letterbox, NMS, gate,
MoE routing) before the trained checkpoints are available.  They do NOT
detect people; boxes are noise.  Never present their output as results.

    python scripts/make_dummy_checkpoints.py --out ckp_dummy
    python run.py --ckp-dir ckp_dummy --strict
"""
import argparse
import os
import sys
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

YOLO_FILES = ["baseline", "multidomain_downsampled", "multidomain_weighted",
              "expert_maritime", "expert_urban", "expert_vegetation", "expert_vegetation_tile"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "ckp_dummy"))
    ap.add_argument("--yolov5-dir", default=os.environ.get("YOLOV5_DIR", str(ROOT / "third_party" / "yolov5")))
    a = ap.parse_args()

    yolov5 = Path(a.yolov5_dir).resolve()
    if not (yolov5 / "models" / "yolo.py").exists():
        sys.exit(f"yolov5 not found at {yolov5} (run ./setup.sh first)")
    sys.path.insert(0, str(yolov5))

    import torch
    import torch.nn as nn
    from models.yolo import Model
    from torchvision.models import mobilenet_v3_large

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    for i, name in enumerate(YOLO_FILES):
        torch.manual_seed(i)
        model = Model(str(yolov5 / "models" / "yolov5s.yaml"), ch=3, nc=1)
        det = model.model[-1]
        for mi in det.m:                      # raise objectness so random weights emit boxes
            mi.bias.data.view(det.na, -1)[:, 4] += 4.0
        ckpt = {"epoch": -1, "best_fitness": None, "model": deepcopy(model).half(), "ema": None,
                "updates": 0, "optimizer": None, "opt": {}, "git": "", "date": ""}
        torch.save(ckpt, out / f"{name}.pt")
        print("wrote", out / f"{name}.pt")

    torch.manual_seed(99)
    gate = mobilenet_v3_large(weights=None)
    gate.classifier[3] = nn.Linear(gate.classifier[3].in_features, 3)
    torch.save({"model_state_dict": gate.state_dict()}, out / "gate.pt")
    print("wrote", out / "gate.pt")

    # Gate B: random probe / text weights in the team repo's semantic_gate.pt layout (no "prompts" key, so the
    # CLIP self-check is skipped).  The real CLIP encoder still runs (open_clip + a one-off weights download), so
    # the routing it produces is noise - it only exercises loading and plumbing.
    g = torch.Generator().manual_seed(7)
    torch.save({
        "head_w": torch.randn(3, 512, generator=g) * 0.05, "head_b": torch.zeros(3),
        "text_w": torch.nn.functional.normalize(torch.randn(3, 512, generator=g), dim=-1),
        "alpha": 0.5, "tau": 0.6, "class_names": ["maritime", "urban", "vegetation"],
        "clip_model": "ViT-B-32", "clip_pretrained": "openai",
    }, out / "semantic_gate.pt")
    print("wrote", out / "semantic_gate.pt")


if __name__ == "__main__":
    main()
