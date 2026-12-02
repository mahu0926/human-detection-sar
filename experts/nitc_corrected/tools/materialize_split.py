"""Turn one or more split manifests into training inputs for other models (CNN gate, multi-domain YOLO).

Nothing is copied: it writes path lists that point at the existing dataset files.

Each --manifest must have the columns of splits/nitc_scene_split.csv (at least: domain, image, label, split).
Pass one --root per manifest: the directory its image/label paths are relative to.

Outputs in --out:
  <split>.txt              absolute image paths (YOLOv5 accepts .txt image lists; labels are found by
                           replacing /images/ with /labels/, which this dataset layout satisfies)
  gate_<split>.csv         path,domain,scene_id  -> labels for a domain-classification (gate) CNN
  data.yaml                YOLOv5 dataset config over the combined lists (single class 'person')

Example (NITC alone, from the package root):
  python tools/materialize_split.py --manifest splits/nitc_scene_split.csv --root datasets/nitc_scene --out runs/lists/nitc
Example (multi-domain, once the other domains have scene-disjoint manifests of their own):
  python tools/materialize_split.py \
      --manifest splits/nitc_scene_split.csv --root datasets/nitc_scene \
      --manifest /data/sds/sds_split.csv     --root /data/sds \
      --out runs/lists/moe
"""
import argparse, csv, os, collections

ap = argparse.ArgumentParser()
ap.add_argument('--manifest', action='append', required=True)
ap.add_argument('--root', action='append', required=True)
ap.add_argument('--out', required=True)
a = ap.parse_args()
assert len(a.manifest) == len(a.root), 'give one --root per --manifest'
os.makedirs(a.out, exist_ok=True)
lists = collections.defaultdict(list)
gate = collections.defaultdict(list)
for man, root in zip(a.manifest, a.root):
    root = os.path.abspath(root)
    for r in csv.DictReader(open(man)):
        img = os.path.join(root, r['image']).replace('\\', '/')
        lab = os.path.join(root, r['label'])
        if not (os.path.isfile(img) and os.path.isfile(lab)):
            raise SystemExit(f'missing file for {r["image"]} under {root}')
        lists[r['split']].append(img)
        gate[r['split']].append((img, r.get('domain', ''), r.get('scene_id', '')))
for s, paths in lists.items():
    open(os.path.join(a.out, f'{s}.txt'), 'w', newline='\n').write('\n'.join(paths) + '\n')
    with open(os.path.join(a.out, f'gate_{s}.csv'), 'w', newline='') as fh:
        w = csv.writer(fh, lineterminator='\n'); w.writerow(['path', 'domain', 'scene_id']); w.writerows(gate[s])
out = os.path.abspath(a.out).replace('\\', '/')
with open(os.path.join(a.out, 'data.yaml'), 'w', newline='\n') as fh:
    fh.write(f'path: {out}\n')
    for s in ('train', 'val', 'test'):
        if s in lists:
            fh.write(f'{s}: {s}.txt\n')
    fh.write('nc: 1\nnames:\n  0: person\n')
print({s: len(v) for s, v in lists.items()}, '->', out)
