"""Check that no gate train/val image is also a shared test image (by MD5 of file bytes).

The shared test sets (1,388 images) are defined independently of the gate config:
  * Heridal_random test          <heridal>/test/images           (159)
  * SeaDronesSee team test       baselines/sahi/splits/seadronessee_test.txt (1,047)
  * NITC team test               <nitc_team>/images/test         (182)

Gate train/val images come from the gate config via moe.gate_data.split_records,
exactly as train_gate.py sees them. Symlinks are followed (MD5 of the target bytes).

Exits non-zero unless every overlap is 0. Also reports whether the gate's own test
split is the same set of images as the shared test sets.

Usage (from the repo root):
    python tools/check_gate_overlap.py --config configs/gate_teamsplit.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from moe.gate_data import split_records  # noqa: E402
from moe.utils import load_config  # noqa: E402

EXPECTED = {"heridal": 159, "seadronessee": 1047, "nitc": 182}


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def list_file(path: Path) -> list[Path]:
    out = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            p = Path(line)
            out.append(p if p.is_absolute() else path.parent / p)
    return out


def hash_all(paths: list[Path]) -> dict[Path, str]:
    with ThreadPoolExecutor(8) as pool:
        return dict(zip(paths, pool.map(md5, paths)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/gate_teamsplit.yaml")
    ap.add_argument("--heridal-test", type=Path, default=ROOT.parent / "heridal/Heridal_random/test/images")
    ap.add_argument("--sds-test-list", type=Path, default=ROOT / "baselines/sahi/splits/seadronessee_test.txt")
    ap.add_argument("--nitc-test", type=Path, default=ROOT.parent / "nitc_team/images/test")
    args = ap.parse_args()

    tests = {
        "heridal": sorted(args.heridal_test.glob("*.jpg")),
        "seadronessee": list_file(args.sds_test_list),
        "nitc": sorted(args.nitc_test.glob("*.jpg")),
    }
    failed = False
    for name, paths in tests.items():
        missing = [p for p in paths if not p.is_file()]
        print(f"shared test {name:<13} {len(paths):5d} images" + (f"  ({len(missing)} MISSING)" if missing else ""))
        if len(paths) != EXPECTED[name] or missing:
            print(f"  FAIL: expected {EXPECTED[name]} existing images")
            failed = True
    if failed:
        sys.exit(1)

    grouped = split_records(load_config(args.config))
    gate = {s: [r.path for r in grouped[s]] for s in ("train", "val", "test")}
    for s, paths in gate.items():
        print(f"gate {s:<5} {len(paths):6d} images  " +
              ", ".join(f"{k} {v}" for k, v in sorted(Counter(r.class_name for r in grouped[s]).items())))

    test_paths = [p for ps in tests.values() for p in ps]
    print(f"Hashing {len(test_paths)} shared test + {sum(len(v) for v in gate.values())} gate images ...", flush=True)
    test_md5 = hash_all(test_paths)
    by_md5 = defaultdict(list)
    for p, h in test_md5.items():
        by_md5[h].append(p)
    dup_test = {h: ps for h, ps in by_md5.items() if len(ps) > 1}
    print(f"shared test: {len(test_md5)} files, {len(by_md5)} distinct MD5s"
          + (f" ({len(dup_test)} duplicated within test, not a leak)" if dup_test else ""))

    for split in ("train", "val"):
        hashes = hash_all(gate[split])
        hits = [(p, h) for p, h in hashes.items() if h in by_md5]
        per_set = Counter(name for _, h in hits for name, ps in tests.items()
                          if any(q in by_md5[h] for q in ps))
        print(f"OVERLAP gate {split} vs shared test: {len(hits)}"
              + (f"  by test set: {dict(per_set)}" if hits else ""))
        for p, h in hits[:10]:
            print(f"  {p}  ==  {by_md5[h][0]}")
        if hits:
            failed = True

    gate_test_md5 = set(hash_all(gate["test"]).values())
    same = gate_test_md5 == set(by_md5)
    print(f"gate test split == shared test sets (by MD5): {same}"
          + ("" if same else f"  ({len(gate_test_md5 - set(by_md5))} only in gate test, "
                             f"{len(set(by_md5) - gate_test_md5)} only in shared test)"))

    if failed:
        print("FAIL: gate train/val overlaps the shared test sets")
        sys.exit(1)
    print("PASS: 0 overlap between gate train/val and all shared test images")


if __name__ == "__main__":
    main()
