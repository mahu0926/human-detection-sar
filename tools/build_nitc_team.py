"""Build a YOLO dataset of NITC Person Rescue on the team's 70/20/10 split.

The split is the one reweighting/data_prep/prepare_sar_datasets.py makes (without
--preserve-ntic-splits): all images from NITC's three 70_percent_{train,val,test}
folders are pooled (1,824 images), images with and without persons are split
separately, each sorted by its path inside the archive, shuffled with
random.Random(0), and cut 70/20/10 (1277/365/182).

Checks before anything is written (the script fails otherwise):
  * split sizes are 1277 / 365 / 182
  * the test split holds 1,367 person boxes
  * all 12 NITC images in the report's gallery (runs/moe_eval_sar/vis/urban) are in test.
    Those files are named as prepare_sar_datasets.py's dest_for() names them,
    ntic_<sha1("ntic/" + path inside the archive)[:16]>.jpg, so matching them also
    confirms the archive layout (and so the sort order) is the one the team used.

Nothing is copied. Images and labels link to the extracted NITC files; link
targets are absolute.

    <dst>/images/{train,val,test}/<name>.jpg -> <src>/70_percent/70_percent_<x>/images/<name>.jpg
    <dst>/labels/{train,val,test}/<name>.txt -> <src>/70_percent/70_percent_<x>/labels/<name>.txt
    <dst>/nitc_team.yaml

Usage (from the repo root):
    python tools/build_nitc_team.py \
        --src /home/ec2-user/project/team_data/NITC_person_rescue/dataset \
        --dst /home/ec2-user/project/nitc_team
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import os
import random
from pathlib import Path

SEED = 0
SPLITS = ("train", "val", "test")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
EXPECTED = {"train": 1277, "val": 365, "test": 182}
EXPECTED_TEST_PERSONS = 1367
GALLERY = Path(__file__).resolve().parent.parent / "runs/moe_eval_sar/vis/urban"


def label_for(image: Path) -> Path:
    return image.parent.parent / "labels" / (image.stem + ".txt")


def n_boxes(label: Path) -> int:
    return sum(1 for line in label.read_text(encoding="utf-8-sig").splitlines() if line.strip())


def team_name(src: Path, image: Path) -> str:
    """File name prepare_sar_datasets.py's dest_for() gives this image."""
    digest = hashlib.sha1(("ntic/" + image.relative_to(src).as_posix()).encode("utf8")).hexdigest()[:16]
    return f"ntic_{digest}{image.suffix.lower()}"


def team_split(src: Path) -> dict[Path, str]:
    """{image path: team split}, as split_records() in prepare_sar_datasets.py."""
    images = sorted(p for p in src.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    records = []
    for im in images:
        lab = label_for(im)
        if not lab.is_file():
            raise FileNotFoundError(f"no label for {im}")
        records.append((im.relative_to(src).as_posix(), im, n_boxes(lab)))
    if len({im.name for _, im, _ in records}) != len(records):
        raise ValueError("duplicate image filenames across NITC folders")

    rng = random.Random(SEED)
    out = {}
    for cohort in ([r for r in records if r[2]], [r for r in records if not r[2]]):
        cohort.sort(key=lambda r: r[0])
        rng.shuffle(cohort)
        n = len(cohort)
        a, b = round(n * 0.70), round(n * 0.20)
        for i, (_, im, _) in enumerate(cohort):
            out[im] = "train" if i < a else "val" if i < a + b else "test"
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True, help="extracted NITC dataset.zip (contains 70_percent/)")
    ap.add_argument("--dst", type=Path, required=True)
    args = ap.parse_args()
    src, dst = args.src.absolute(), args.dst.absolute()
    if dst.exists():
        raise FileExistsError(f"{dst} exists; remove it first to rebuild")

    split = team_split(src)
    counts = collections.Counter(split.values())
    if dict(counts) != EXPECTED:
        raise RuntimeError(f"split sizes {dict(counts)} != {EXPECTED}")
    test = {team_name(src, im): im for im, s in split.items() if s == "test"}
    persons = sum(n_boxes(label_for(im)) for im in test.values())
    if persons != EXPECTED_TEST_PERSONS:
        raise RuntimeError(f"test split has {persons} persons, expected {EXPECTED_TEST_PERSONS}")
    gallery = sorted(p.name for p in GALLERY.glob("*.jpg"))
    if len(gallery) != 12:
        raise RuntimeError(f"expected 12 gallery images in {GALLERY}, found {len(gallery)}")
    missing = [g for g in gallery if g not in test]
    if missing:
        raise RuntimeError(f"gallery images not in test: {missing}")

    for s in SPLITS:
        (dst / "images" / s).mkdir(parents=True)
        (dst / "labels" / s).mkdir(parents=True)
    for im, s in sorted(split.items()):
        os.symlink(im.resolve(), dst / "images" / s / im.name)
        os.symlink(label_for(im).resolve(), dst / "labels" / s / (im.stem + ".txt"))

    (dst / "nitc_team.yaml").write_text(
        "# NITC Person Rescue on the team's sar_person 70/20/10 split (seed 0).\n"
        "# Built by human-detection-sar/tools/build_nitc_team.py\n"
        f"path: {dst}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: person\n"
    )
    print(f"{dst}: " + ", ".join(f"{s} {counts[s]}" for s in SPLITS)
          + f"; test persons {persons}; gallery {len(gallery)}/12 in test")


if __name__ == "__main__":
    main()
