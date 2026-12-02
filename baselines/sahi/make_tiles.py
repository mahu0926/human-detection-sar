"""
Cut Heridal train/val images into 640x640 tiles with YOLO labels.

Usage:
    python -m baselines.sahi.make_tiles            # build the tile dataset
    python -m baselines.sahi.make_tiles --check 10 # draw boxes on 10 random tiles to verify labels

Paths and tiling settings come from the sahi block in config.yaml.
"""
import os
import glob
import random
import argparse

import yaml
from baselines.sahi.common import existing, load_boxes, load_sahi_config, resolve

IMG_EXTS = (".jpg", ".jpeg", ".png")


def configure(config: dict) -> None:
    """Set the module settings from config.yaml (sahi block)."""
    global SRC, DST, HERIDAL_YAML, TILE, STRIDE, MIN_VIS, NEG_KEEP, SPLITS
    tiles = config["tiles"]
    SRC = str(resolve(config["dataset"]))          # original full-size dataset (YOLO format)
    DST = str(resolve(config["tiles_dir"]))        # output tile dataset
    HERIDAL_YAML = str(resolve(config["names_yaml"]))  # to copy class names from
    TILE = tiles["tile"]
    STRIDE = int(TILE * (1 - tiles["overlap"]))
    MIN_VIS = tiles["min_vis"]    # keep a box only if at least this share of it is inside the tile
    NEG_KEEP = tiles["neg_keep"]  # fraction of empty (no-person) tiles to keep
    SPLITS = tiles["splits"]      # test is NOT tiled; SAHI slices it at eval time
    random.seed(tiles["seed"])


def starts(length):
    """Tile start positions along one side; last tile is clamped to the edge."""
    if length <= TILE:
        return [0]
    s = list(range(0, length - TILE + 1, STRIDE))
    if s[-1] + TILE < length:
        s.append(length - TILE)
    return s


def tile_labels(boxes, x0, y0):
    """Boxes that are mostly inside the tile, as YOLO lines normalized by TILE."""
    lines = []
    for cls, x1, y1, x2, y2 in boxes:
        ix1, iy1 = max(x1, x0), max(y1, y0)
        ix2, iy2 = min(x2, x0 + TILE), min(y2, y0 + TILE)
        if ix2 <= ix1 or iy2 <= iy1:
            continue  # no overlap
        area = (x2 - x1) * (y2 - y1)
        if area <= 0 or (ix2 - ix1) * (iy2 - iy1) / area < MIN_VIS:
            continue  # mostly cut off by the tile edge
        l, t, r, b = ix1 - x0, iy1 - y0, ix2 - x0, iy2 - y0
        lines.append(
            f"{cls} {(l + r) / 2 / TILE:.6f} {(t + b) / 2 / TILE:.6f} "
            f"{(r - l) / TILE:.6f} {(b - t) / TILE:.6f}"
        )
    return lines


def build():
    from PIL import Image
    from tqdm import tqdm

    existing(SRC)
    for split in SPLITS:
        img_dir = os.path.join(SRC, split, "images")
        lbl_dir = os.path.join(SRC, split, "labels")
        out_img = os.path.join(DST, split, "images")
        out_lbl = os.path.join(DST, split, "labels")
        os.makedirs(out_img, exist_ok=True)
        os.makedirs(out_lbl, exist_ok=True)

        paths = sorted(p for p in glob.glob(os.path.join(img_dir, "*")) if p.lower().endswith(IMG_EXTS))
        n_pos = n_neg = n_boxes = n_orig_boxes = 0

        for img_path in tqdm(paths, desc=split):
            img = Image.open(img_path).convert("RGB")
            W, H = img.size
            stem = os.path.splitext(os.path.basename(img_path))[0]
            boxes = load_boxes(os.path.join(lbl_dir, stem + ".txt"), W, H)
            n_orig_boxes += len(boxes)

            for y0 in starts(H):
                for x0 in starts(W):
                    lines = tile_labels(boxes, x0, y0)
                    if not lines and random.random() >= NEG_KEEP:
                        continue  # drop most empty tiles
                    name = f"{stem}_{x0}_{y0}"
                    img.crop((x0, y0, x0 + TILE, y0 + TILE)).save(
                        os.path.join(out_img, name + ".jpg"), quality=95
                    )
                    with open(os.path.join(out_lbl, name + ".txt"), "w") as f:
                        f.write("\n".join(lines) + ("\n" if lines else ""))
                    if lines:
                        n_pos += 1
                        n_boxes += len(lines)
                    else:
                        n_neg += 1

        print(f"[{split}] source images: {len(paths)} | tiles with people: {n_pos} | "
              f"empty tiles kept: {n_neg} | boxes written: {n_boxes} "
              f"(original boxes: {n_orig_boxes})")

    # dataset yaml for YOLOv5, class names copied from heridal.yaml if available
    names = {0: "person"}
    if os.path.exists(HERIDAL_YAML):
        with open(HERIDAL_YAML) as f:
            names = yaml.safe_load(f).get("names", names)
    out_yaml = os.path.join(DST, "heridal_tiles.yaml")
    with open(out_yaml, "w") as f:
        yaml.safe_dump({"path": DST, "train": "train/images", "val": "val/images", "names": names}, f)
    print(f"wrote {out_yaml}  (names: {names})")


def check(n):
    """Draw labels on n random tiles that contain people, saved to DST/check/."""
    from PIL import Image, ImageDraw

    out_dir = os.path.join(DST, "check")
    os.makedirs(out_dir, exist_ok=True)
    lbl_dir = os.path.join(DST, "train", "labels")
    labeled = [p for p in glob.glob(os.path.join(lbl_dir, "*.txt")) if os.path.getsize(p) > 0]
    for lbl_path in random.sample(labeled, min(n, len(labeled))):
        stem = os.path.splitext(os.path.basename(lbl_path))[0]
        img = Image.open(os.path.join(DST, "train", "images", stem + ".jpg"))
        draw = ImageDraw.Draw(img)
        with open(lbl_path) as f:
            for line in f:
                _, cx, cy, w, h = map(float, line.split())
                cx, cy, w, h = cx * TILE, cy * TILE, w * TILE, h * TILE
                draw.rectangle([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], outline="red", width=2)
        img.save(os.path.join(out_dir, stem + ".jpg"))
    print(f"saved {min(n, len(labeled))} check images to {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", type=int, default=0, help="draw boxes on N random tiles instead of building")
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    configure(load_sahi_config(args.config))
    if args.check:
        check(args.check)
    else:
        build()
