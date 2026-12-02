"""Rebuild the team's SeaDronesSee test list (the 1,047 images in the report).

eval_moe.py scored maritime on the team's shared sar_person split
(config.yaml eval.test_sets). That split was made by
reweighting/data_prep/prepare_sar_datasets.py: it pools SeaDronesSee's
official train + val (10,477 images; the official test has no labels), sorts
each cohort (with swimmers / without) by filename, shuffles with
random.Random(0), and takes the last 10% of each as test.

This repeats that split from the COCO annotations and writes one image path
per line, pointing into the sds/ YOLO folders made by sds_to_yolo.py. Check:
1,047 images, 4,372 swimmer boxes, and the hashed names match the eval_moe
gallery (sha1("seadronessee/" + filename)[:16]).

Note: sds/test (1,547 images) is SeaDronesSee's official val, not this set.

Usage (from the repo root):
    python tools/sds_team_test_list.py --src ../seadronessee --sds ../sds \
        --out baselines/sahi/splits/seadronessee_test.txt
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
from pathlib import Path

SWIMMER_ID = 1
SEED = 0


def team_test_names(src: Path) -> list[tuple[str, int]]:
    records = []
    for split in ("train", "val"):
        data = json.loads((src / "annotations" / f"instances_{split}.json").read_text())
        boxes = collections.Counter(a["image_id"] for a in data["annotations"] if a["category_id"] == SWIMMER_ID)
        records += [(im["file_name"], boxes[im["id"]]) for im in data["images"]]

    # Same order of operations as split_records() in prepare_sar_datasets.py.
    rng = random.Random(SEED)
    test = []
    for cohort in ([r for r in records if r[1]], [r for r in records if not r[1]]):
        cohort.sort(key=lambda r: r[0])
        rng.shuffle(cohort)
        n = len(cohort)
        test += cohort[round(n * 0.70) + round(n * 0.20):]
    return sorted(test)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True, help="raw SeaDronesSee folder with annotations/")
    ap.add_argument("--sds", type=Path, required=True, help="YOLO folder made by sds_to_yolo.py")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    test = team_test_names(args.src)
    out_dir = args.out.resolve().parent
    lines = []
    for name, _ in test:
        hits = [args.sds / s / "images" / name for s in ("train", "val", "test")]
        hits = [p for p in hits if p.exists()]
        if len(hits) != 1:
            raise FileNotFoundError(f"{name}: expected one match under {args.sds}, found {len(hits)}")
        # absolute(), not resolve(): sds images are symlinks, and the labels sit next to the link.
        lines.append(os.path.relpath(hits[0].absolute(), out_dir))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} images, {sum(b for _, b in test)} swimmer boxes -> {args.out}")


if __name__ == "__main__":
    main()
