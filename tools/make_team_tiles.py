"""Cut a team-split dataset (sds_team, nitc_team) into 640x640 tiles, with the heridal_tiles recipe.

The recipe is baselines/sahi/make_tiles.py with the sahi.tiles settings of config.yaml,
imported rather than copied: tile 640, overlap 0.2 (stride 512, last tile clamped to the
edge), a box is kept only if >= 50% of its area lies inside the tile, 15% of empty tiles
kept (random.seed(0) once, then train before val), JPEG quality 95. Only the source layout
differs: team splits are <src>/images/<split>, <src>/labels/<split>.

Only train and val are tiled. Before writing, the source images are checked by MD5
against the dataset's test split (and the script refuses if any match).

Output (same layout as heridal_tiles):
    <dst>/{train,val}/images/<stem>_<x0>_<y0>.jpg
    <dst>/{train,val}/labels/<stem>_<x0>_<y0>.txt
    <dst>/<name>.yaml, <dst>/summary.json

Usage (from the repo root):
    python tools/make_team_tiles.py --src ~/project/sds_team  --dst ~/project/sds_team_tiles  --name sds_team_tiles
    python tools/make_team_tiles.py --src ~/project/nitc_team --dst ~/project/nitc_team_tiles --name nitc_team_tiles
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402
from PIL import Image  # noqa: E402
from tqdm import tqdm  # noqa: E402

import baselines.sahi.make_tiles as mt  # noqa: E402
from baselines.sahi.common import load_boxes, load_sahi_config  # noqa: E402

IMG_EXTS = (".jpg", ".jpeg", ".png")


def images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS)


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md5s(paths: list[Path]) -> dict[Path, str]:
    with ThreadPoolExecutor(8) as pool:
        return dict(zip(paths, pool.map(md5, paths)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--name", required=True, help="yaml file name (without .yaml)")
    ap.add_argument("--config", default="config.yaml", help="settings from its sahi.tiles block")
    args = ap.parse_args()
    src, dst = args.src.expanduser().absolute(), args.dst.expanduser().absolute()
    if dst.exists():
        raise FileExistsError(f"{dst} exists; remove it first to rebuild")

    mt.configure(load_sahi_config(args.config))  # TILE, STRIDE, MIN_VIS, NEG_KEEP, SPLITS, random.seed
    if "test" in mt.SPLITS:
        raise ValueError("sahi.tiles.splits includes test; test images must never be tiled")
    settings = {"tile": mt.TILE, "stride": mt.STRIDE, "min_vis": mt.MIN_VIS, "neg_keep": mt.NEG_KEEP,
                "splits": list(mt.SPLITS), "jpeg_quality": 95}
    print(f"settings: {settings}")

    # Leak check: no tile source image may be a test image (by MD5 of file bytes).
    sources = {s: images(src / "images" / s) for s in mt.SPLITS}
    test = images(src / "images" / "test")
    test_md5 = set(md5s(test).values())
    overlap = {}
    for s, paths in sources.items():
        overlap[s] = sum(h in test_md5 for h in md5s(paths).values())
    print(f"test images: {len(test)}; source images: "
          + ", ".join(f"{s} {len(p)}" for s, p in sources.items())
          + "; MD5 overlap with test: " + ", ".join(f"{s} {n}" for s, n in overlap.items()))
    if any(overlap.values()):
        raise RuntimeError("tile source images overlap the test split; refusing to build")

    summary = {"src": str(src), "settings": settings, "test_images": len(test), "md5_overlap_with_test": overlap}
    for split in mt.SPLITS:
        out_img, out_lbl = dst / split / "images", dst / split / "labels"
        out_img.mkdir(parents=True)
        out_lbl.mkdir(parents=True)
        n_pos = n_neg = n_boxes = n_orig = 0
        for img_path in tqdm(sources[split], desc=split):
            img = Image.open(img_path).convert("RGB")
            W, H = img.size
            boxes = load_boxes(src / "labels" / split / (img_path.stem + ".txt"), W, H)
            n_orig += len(boxes)
            for y0 in mt.starts(H):
                for x0 in mt.starts(W):
                    lines = mt.tile_labels(boxes, x0, y0)
                    if not lines and random.random() >= mt.NEG_KEEP:
                        continue
                    name = f"{img_path.stem}_{x0}_{y0}"
                    img.crop((x0, y0, x0 + mt.TILE, y0 + mt.TILE)).save(out_img / f"{name}.jpg", quality=95)
                    (out_lbl / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
                    if lines:
                        n_pos += 1
                        n_boxes += len(lines)
                    else:
                        n_neg += 1
        summary[split] = {"source_images": len(sources[split]), "tiles": n_pos + n_neg, "tiles_with_people": n_pos,
                          "empty_tiles_kept": n_neg, "boxes_written": n_boxes, "source_boxes": n_orig}
        print(f"[{split}] {summary[split]}")

    out_yaml = dst / f"{args.name}.yaml"
    out_yaml.write_text(
        f"# 640px tiles of {src.name} train/val, made by human-detection-sar/tools/make_team_tiles.py\n"
        f"# (heridal_tiles recipe; test is not tiled, SAHI slices it at eval time).\n"
        + yaml.safe_dump({"path": str(dst), "train": "train/images", "val": "val/images", "names": {0: "person"}},
                         sort_keys=False))
    (dst / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"wrote {out_yaml}")


if __name__ == "__main__":
    main()
