"""Build a YOLO dataset of SeaDronesSee on the team's 70/20/10 split, for retraining the maritime expert.

The split is the one reweighting/data_prep/prepare_sar_datasets.py makes: official
train + val pooled (10,477 images), images with and without swimmers split
separately, each sorted by filename, shuffled with random.Random(0), cut 70/20/10.
The test split is checked against baselines/sahi/splits/seadronessee_test.txt
(the 1,047 images the report scores) before anything is written.

Nothing is copied. Images link to the original SeaDronesSee files, labels link to
the swimmer-only YOLO labels made by sds_to_yolo.py. Link targets are absolute.

    <dst>/images/{train,val,test}/<name>.jpg -> <src>/images/<official split>/<name>.jpg
    <dst>/labels/{train,val,test}/<name>.txt -> <sds>/<sds split>/labels/<name>.txt
    <dst>/sds_team.yaml

Usage (from the repo root):
    python tools/build_sds_team.py --src /home/ec2-user/project/seadronessee \
        --sds /home/ec2-user/project/sds --dst /home/ec2-user/project/sds_team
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
SPLITS = ("train", "val", "test")
TEST_LIST = Path(__file__).resolve().parent.parent / "baselines/sahi/splits/seadronessee_test.txt"


def team_split(src: Path) -> dict[str, tuple[str, str]]:
    """{filename: (team split, official split)}, as split_records() in prepare_sar_datasets.py."""
    records = []
    for official in ("train", "val"):
        data = json.loads((src / "annotations" / f"instances_{official}.json").read_text())
        boxes = collections.Counter(a["image_id"] for a in data["annotations"] if a["category_id"] == SWIMMER_ID)
        records += [(im["file_name"], boxes[im["id"]], official) for im in data["images"]]
    if len({r[0] for r in records}) != len(records):
        raise ValueError("duplicate filenames across official train/val")

    rng = random.Random(SEED)
    out = {}
    for cohort in ([r for r in records if r[1]], [r for r in records if not r[1]]):
        cohort.sort(key=lambda r: r[0])
        rng.shuffle(cohort)
        n = len(cohort)
        a, b = round(n * 0.70), round(n * 0.20)
        for i, (name, _, official) in enumerate(cohort):
            out[name] = ("train" if i < a else "val" if i < a + b else "test", official)
    return out


def sds_label(sds: Path, name: str) -> Path:
    stem = Path(name).stem + ".txt"
    hits = [sds / s / "labels" / stem for s in SPLITS if (sds / s / "labels" / stem).is_file()]
    if len(hits) != 1:
        raise FileNotFoundError(f"{name}: expected one label under {sds}, found {len(hits)}")
    return hits[0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True, help="raw SeaDronesSee folder (annotations/, images/)")
    ap.add_argument("--sds", type=Path, required=True, help="YOLO folder made by sds_to_yolo.py (for labels)")
    ap.add_argument("--dst", type=Path, required=True)
    args = ap.parse_args()
    src, sds, dst = args.src.absolute(), args.sds.absolute(), args.dst.absolute()
    if dst.exists():
        raise FileExistsError(f"{dst} exists; remove it first to rebuild")

    split = team_split(src)
    want_test = {Path(l.strip()).name for l in TEST_LIST.read_text().splitlines() if l.strip()}
    got_test = {n for n, (s, _) in split.items() if s == "test"}
    if got_test != want_test:
        raise RuntimeError(f"test split differs from {TEST_LIST}: "
                           f"{len(got_test - want_test)} extra, {len(want_test - got_test)} missing")

    links = []
    for name, (team, official) in sorted(split.items()):
        image = src / "images" / official / name
        if not image.is_file():
            raise FileNotFoundError(image)
        # Link to the real label file, not to another link.
        label = sds_label(sds, name).resolve()
        links.append((dst / "images" / team / name, image.resolve()))
        links.append((dst / "labels" / team / (Path(name).stem + ".txt"), label))

    for s in SPLITS:
        (dst / "images" / s).mkdir(parents=True)
        (dst / "labels" / s).mkdir(parents=True)
    for link, target in links:
        os.symlink(target, link)

    (dst / "sds_team.yaml").write_text(
        "# SeaDronesSee, swimmers only, on the team's sar_person 70/20/10 split (seed 0).\n"
        "# Built by human-detection-sar/tools/build_sds_team.py; test = baselines/sahi/splits/seadronessee_test.txt\n"
        f"path: {dst}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: person\n"
    )
    counts = collections.Counter(s for s, _ in split.values())
    print(f"{dst}: " + ", ".join(f"{s} {counts[s]}" for s in SPLITS))


if __name__ == "__main__":
    main()
