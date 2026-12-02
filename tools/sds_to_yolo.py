"""
Convert SeaDronesSee Object Detection v2 (COCO json) into the same YOLO layout as Heridal:

    <dst>/{train,val,test}/{images,labels}
    <dst>/sds.yaml

- Keeps only 'swimmer' (category_id 1) as class 0 ("person"); boats, buoys, etc. are dropped.
- Their val  -> our test (their test labels are withheld).
- Their train -> our train/val, split BY VIDEO so near-identical frames never land in both.
- Images are symlinked, not copied, to save disk space.

Usage:
    python tools/sds_to_yolo.py --src <SeaDronesSee dir> --dst <output dir>
"""
import argparse
import os
import json
import random
from collections import defaultdict

import yaml

ap = argparse.ArgumentParser(description="SeaDronesSee (COCO json) -> YOLO layout")
ap.add_argument("--src", required=True, help="folder with annotations/ and images/{train,val}/")
ap.add_argument("--dst", required=True, help="output folder")
args = ap.parse_args()
SRC = os.path.abspath(args.src)  # absolute, because images are symlinked
DST = os.path.abspath(args.dst)
SWIMMER_ID = 1
VAL_FRAC = 0.15
random.seed(0)


def group_key(im):
    """Video/sequence an image came from; images with no source info form their own group."""
    src = im.get("source") or {}
    return src.get("video") or src.get("folder_name") or f"single_{im['id']}"


def write_split(images, boxes_by_img, img_src_dir, split):
    img_out = os.path.join(DST, split, "images")
    lbl_out = os.path.join(DST, split, "labels")
    os.makedirs(img_out, exist_ok=True)
    os.makedirs(lbl_out, exist_ok=True)

    n_boxes = n_empty = n_missing = 0
    for im in images:
        src_path = os.path.join(img_src_dir, im["file_name"])
        if not os.path.exists(src_path):
            n_missing += 1
            continue
        dst_path = os.path.join(img_out, im["file_name"])
        if not os.path.lexists(dst_path):
            os.symlink(src_path, dst_path)

        W, H = im["width"], im["height"]
        lines = []
        for x, y, w, h in boxes_by_img.get(im["id"], []):
            cx = min(max((x + w / 2) / W, 0.0), 1.0)
            cy = min(max((y + h / 2) / H, 0.0), 1.0)
            lines.append(f"0 {cx:.6f} {cy:.6f} {min(w / W, 1.0):.6f} {min(h / H, 1.0):.6f}")
        stem = os.path.splitext(im["file_name"])[0]
        with open(os.path.join(lbl_out, stem + ".txt"), "w") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))
        n_boxes += len(lines)
        n_empty += not lines

    print(f"[{split}] images: {len(images) - n_missing} | swimmers: {n_boxes} | "
          f"images with no swimmers: {n_empty} | missing image files: {n_missing}")


def load(json_name):
    d = json.load(open(os.path.join(SRC, "annotations", json_name)))
    boxes = defaultdict(list)
    for a in d["annotations"]:
        if a["category_id"] == SWIMMER_ID:
            boxes[a["image_id"]].append(a["bbox"])
    return d["images"], boxes


# their train -> our train / val, split by video
train_imgs, train_boxes = load("instances_train.json")
groups = defaultdict(list)
for im in train_imgs:
    groups[group_key(im)].append(im)
keys = sorted(groups)
random.shuffle(keys)

val_imgs, target = [], VAL_FRAC * len(train_imgs)
for k in keys:
    if len(val_imgs) >= target:
        break
    val_imgs += groups[k]
val_ids = {im["id"] for im in val_imgs}
our_train = [im for im in train_imgs if im["id"] not in val_ids]
print(f"{len(groups)} video groups in their train set; val takes {len(val_imgs)} images")

write_split(our_train, train_boxes, os.path.join(SRC, "images", "train"), "train")
write_split(val_imgs, train_boxes, os.path.join(SRC, "images", "train"), "val")

# their val -> our test
test_imgs, test_boxes = load("instances_val.json")
write_split(test_imgs, test_boxes, os.path.join(SRC, "images", "val"), "test")

with open(os.path.join(DST, "sds.yaml"), "w") as f:
    yaml.safe_dump({"path": DST, "train": "train/images", "val": "val/images",
                    "test": "test/images", "names": {0: "person"}}, f)
print(f"wrote {os.path.join(DST, 'sds.yaml')}")
