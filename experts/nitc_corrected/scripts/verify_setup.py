"""Pre-flight checks for the NITC Human YOLOv5 expert, scene-disjoint split (called by verify_setup.sh).

Checks: CUDA/GPU, YOLOv5 commit, dataset YAML resolution + image/label integrity,
and that the VisDrone checkpoint loads and fully transfers into a 1-class YOLOv5 model.
Exit code is non-zero if any check fails.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--pkg-root", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--weights", required=True)
ap.add_argument("--commit", required=True)
ap.add_argument("--cpu-ok", action="store_true", help="do not fail when CUDA is unavailable")
args = ap.parse_args()

PKG = Path(args.pkg_root)
YOLO = PKG / "yolov5"
sys.path.insert(0, str(YOLO))
os.chdir(YOLO)

failures = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))
    if not ok:
        failures.append(name)


# ---------------------------------------------------------------- GPU / CUDA
import torch

print(f"torch {torch.__version__} | CUDA build {torch.version.cuda} | cuDNN {torch.backends.cudnn.version()}")
cuda = torch.cuda.is_available()
check("CUDA available", cuda or args.cpu_ok, "torch.cuda.is_available() = %s" % cuda)
if cuda:
    name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    mem = torch.cuda.get_device_properties(0).total_memory / 2**30
    archs = torch.cuda.get_arch_list()
    print(f"GPU0: {name} | compute capability {cap[0]}.{cap[1]} | {mem:.1f} GiB | torch archs {archs}")
    sm = f"sm_{cap[0]}{cap[1]}"
    check(f"torch build supports {sm}", sm in archs or f"compute_{cap[0]}{cap[1]}" in archs,
          "RTX 5090 needs a CUDA >= 12.8 torch build (sm_120)")
    try:
        a = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
        b = (a @ a).float().sum().item()
        torch.cuda.synchronize()
        check("CUDA FP16 matmul", b == b)
    except Exception as e:  # noqa: BLE001
        check("CUDA FP16 matmul", False, repr(e))

# ---------------------------------------------------------------- YOLOv5 commit
try:
    head = subprocess.check_output(["git", "-C", str(YOLO), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(YOLO), "status", "--porcelain", "--untracked-files=no"],
                                    text=True).strip()
    check("YOLOv5 commit", head == args.commit, head)
    check("YOLOv5 source unmodified", dirty == "", dirty[:200])
except Exception as e:  # noqa: BLE001
    print(f"[INFO] git check skipped ({e}); expected commit {args.commit}")

# ---------------------------------------------------------------- dataset
from utils.dataloaders import IMG_FORMATS, img2label_paths
from utils.general import check_dataset

data = check_dataset(args.data, autodownload=False)
check("dataset nc == 1 and names == {0: 'person'}", data["nc"] == 1 and data["names"] == {0: "person"},
      f"nc={data['nc']} names={data['names']}")
# Expected membership comes from the split manifest (source of truth for the scene-disjoint split).
import csv
import hashlib

rows = list(csv.DictReader(open(PKG / "splits" / "nitc_scene_split.csv")))
expected = {s: sum(r["split"] == s for r in rows) for s in ("train", "val", "test")}
scene_split = {}
for r in rows:
    scene_split.setdefault(r["scene_id"], set()).add(r["split"])
check("manifest: every scene_id belongs to exactly one split", all(len(v) == 1 for v in scene_split.values()),
      str({k: sorted(v) for k, v in scene_split.items()}))
ds_root = Path(data["path"])
mismatch = [r["image"] for r in rows if not (ds_root / r["image"]).is_file()
            or hashlib.sha256((ds_root / r["image"]).read_bytes()).hexdigest() != r["sha256_image"]]
check("manifest: all images present with matching SHA-256", not mismatch, f"{len(mismatch)} missing/mismatched")
for split in ("train", "val", "test"):
    d = Path(data[split])
    imgs = sorted(p for p in d.iterdir() if p.suffix[1:].lower() in IMG_FORMATS) if d.is_dir() else []
    labels = [Path(p) for p in img2label_paths([str(p) for p in imgs])]
    missing = [p for p in labels if not p.exists()]
    nbox = nempty = bad = 0
    for lp in labels:
        if not lp.exists():
            continue
        rows = [r.split() for r in lp.read_text().splitlines() if r.strip()]
        nempty += not rows
        for r in rows:
            nbox += 1
            try:
                c, x, y, w, h = int(r[0]), *map(float, r[1:])
                ok = len(r) == 5 and c == 0 and 0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1
            except ValueError:
                ok = False
            bad += not ok
    check(f"{split}: {len(imgs)} images at {d}", len(imgs) == expected[split], f"expected {expected[split]}")
    check(f"{split}: every image has a label file", not missing, f"{len(missing)} missing")
    check(f"{split}: labels valid (class 0, normalized xywh)", bad == 0,
          f"{nbox} boxes, {nempty} negative (empty) images, {bad} invalid rows")

# ---------------------------------------------------------------- checkpoint
from models.yolo import Model
from utils.general import intersect_dicts
from utils.torch_utils import de_parallel
from ultralytics.utils.patches import torch_load

ckpt = torch_load(args.weights, map_location="cpu")
m = ckpt["model"]
print(f"checkpoint: {args.weights}")
print(f"  trained with --data {ckpt['opt'].get('data')}  --weights {ckpt['opt'].get('weights')}  "
      f"name={ckpt['opt'].get('name')}  git={ckpt.get('git', {}).get('commit')}")
y = m.yaml
check("checkpoint is YOLOv5s (depth 0.33, width 0.5)", y["depth_multiple"] == 0.33 and y["width_multiple"] == 0.5)
check("checkpoint nc == 1 ('person')", m.nc == 1 and m.names == {0: "person"}, f"nc={m.nc} names={m.names}")
check("checkpoint trained on VisDrone person data", "visdrone" in str(ckpt["opt"].get("data", "")).lower(),
      str(ckpt["opt"].get("data")))
# Same construction as train.py (no --cfg, no hyp anchors -> nothing excluded).
new = Model(y, ch=3, nc=1, anchors=None)
csd = intersect_dicts(de_parallel(m).float().state_dict(), new.state_dict(), exclude=[])
check("all checkpoint tensors transfer into a 1-class YOLOv5 model",
      len(csd) == len(new.state_dict()), f"{len(csd)}/{len(new.state_dict())}")
new.load_state_dict(csd, strict=False)
new.eval()
with torch.no_grad():
    out = new(torch.zeros(1, 3, 640, 640))[0]
check("forward pass at 640", out.shape[-1] == 6, f"output {tuple(out.shape)}")

print()
if failures:
    print(f"{len(failures)} check(s) FAILED: {failures}")
    sys.exit(1)
print("All checks passed.")
