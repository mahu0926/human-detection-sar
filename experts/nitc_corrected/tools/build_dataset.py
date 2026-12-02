"""Rebuild datasets/nitc_scene (the corrected scene-disjoint NITC split) from the ORIGINAL NITC files.

The dataset is not stored in git. The 1,824 JPEGs and YOLO label files are byte-identical to the team
archive (sar_person.zip: images/ntic, labels/ntic; also NTIC_human_dataset_70_percent/ and the old
weights/nitc_expert_export data). Only the split folder changed, so this script copies each file into the
split folder named by splits/nitc_scene_split.csv and verifies every file against the manifest SHA-256.

  python tools/build_dataset.py --src <dir with the original NITC images+labels> [--src <more dirs>]

--src is searched recursively by file name (ntic_<16 hex>.jpg / .txt), so the old split layout does not matter.
Output: datasets/nitc_scene/{images,labels}/{train,val,test}  (1234 / 220 / 370 images). Exits non-zero on any
missing or mismatched file. Safe to re-run (existing, matching files are skipped).
"""
import argparse, csv, hashlib, os, shutil, sys, collections

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument('--src', action='append', required=True, help='directory containing original NITC jpg/txt files')
ap.add_argument('--manifest', default=os.path.join(PKG, 'splits', 'nitc_scene_split.csv'))
ap.add_argument('--out', default=os.path.join(PKG, 'datasets', 'nitc_scene'))
a = ap.parse_args()

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()

rows = list(csv.DictReader(open(a.manifest)))
need = {os.path.basename(r['image']) for r in rows} | {os.path.basename(r['label']) for r in rows}
index = collections.defaultdict(list)
for root in a.src:
    for d, _, fs in os.walk(root):
        for f in fs:
            if f in need:
                index[f].append(os.path.join(d, f))

def find(name, want):
    for p in index.get(name, []):
        if sha(p) == want:
            return p
    return None

bad, n = [], 0
for r in rows:
    for key, want in (('image', r['sha256_image']), ('label', r['sha256_label'])):
        dst = os.path.join(a.out, r[key])
        if os.path.isfile(dst) and sha(dst) == want:
            continue
        src = find(os.path.basename(r[key]), want)
        if src is None:
            bad.append(r[key]); continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(src, dst); n += 1
if bad:
    print(f'FAILED: {len(bad)} files missing or with a different SHA-256, e.g. {bad[:5]}', file=sys.stderr)
    sys.exit(1)
cnt = collections.Counter(r['split'] for r in rows)
print(f'OK: {a.out} ready ({n} files copied). images per split: {dict(cnt)}')
