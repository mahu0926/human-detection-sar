"""Redraw the old MoE gallery (runs/moe_eval_sar/vis) for another MoE run, one image for one.

The old gallery files are named as the team's sar_person dataset names them
(seadronessee_<sha1>, ntic_<sha1>, heridal_new_<sha1>). Each is mapped to the same image
in the current shared test sets:
  * urban, vegetation: MD5 of the sar_person copy (~/datasets/sar_person_v2) == MD5 of the test image
  * maritime: the sar_person copy is re-encoded, so by name: seadronessee_<sha1("seadronessee/" + file)[:16]>
    (prepare_sar_datasets.py's dest_for())
The run's saved predictions (eval_moe_sahi.py predictions.pkl) are drawn with eval_moe.py's
draw_example: boxes at conf >= eval.vis_conf (0.25), TP/FP/FN at IoU >= 0.5, gate banner.
Output files keep the old names, plus mapping.csv.

Usage (from the repo root):
    python tools/make_moe_gallery.py --run runs/moe_mixed_sahi_eval_teamsplit \
        --output runs/moe_mixed_sahi_gallery_teamsplit
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from eval_moe import draw_example  # noqa: E402
from moe.utils import load_config  # noqa: E402

NAMES = ["maritime", "urban", "vegetation"]


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="eval_moe_sahi.py output folder (predictions.pkl)")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--old", type=Path, default=ROOT / "runs/moe_eval_sar/vis")
    ap.add_argument("--sar-person", type=Path, default=Path.home() / "datasets/sar_person_v2/images")
    ap.add_argument("--config", default="config.yaml", help="for eval.vis_conf")
    args = ap.parse_args()
    run = args.run if args.run.is_absolute() else ROOT / args.run
    out = args.output if args.output.is_absolute() else ROOT / args.output
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; refusing to overwrite")
    vis_conf = float(load_config(args.config)["eval"].get("vis_conf", 0.25))

    cache = pickle.loads((run / "predictions.pkl").read_bytes())
    by_terrain = {t: [r for r in cache["records"] if r["terrain"] == t] for t in NAMES}

    rows = []
    for terrain in NAMES:
        recs = by_terrain[terrain]
        if terrain == "maritime":
            key = {f"seadronessee_{hashlib.sha1(('seadronessee/' + Path(r['path']).name).encode()).hexdigest()[:16]}.jpg": r
                   for r in recs}
        else:
            key = {md5(Path(r["path"])): r for r in recs}
        for old in sorted((args.old / terrain).glob("*.jpg")):
            if terrain == "maritime":
                rec = key.get(old.name)
            else:
                copies = list(args.sar_person.glob(f"*/*/{old.name}"))
                if len(copies) != 1:
                    raise FileNotFoundError(f"{old.name}: expected one copy under {args.sar_person}, found {len(copies)}")
                rec = key.get(md5(copies[0]))
            if rec is None:
                raise RuntimeError(f"{terrain}/{old.name}: no matching image in the run's test set")
            stats = draw_example(rec, rec["pred"], [NAMES.index(rec["routed"])], NAMES, vis_conf,
                                 out / "vis" / terrain / old.name)
            rows.append({"terrain": terrain, "old_gallery_file": old.name, "test_image": rec["path"],
                         "n_gt": len(rec["gt"]), **stats})
            print(f"{terrain:<10} {old.name:<40} -> {Path(rec['path']).name:<40} "
                  f"TP {stats['tp']:>3} FP {stats['fp']:>3} FN {stats['fn']:>3}")

    with (out / "mapping.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} images -> {out / 'vis'}; mapping in {out / 'mapping.csv'}")


if __name__ == "__main__":
    main()
