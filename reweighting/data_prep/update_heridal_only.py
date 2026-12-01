#!/usr/bin/env python3
"""Replace ONLY Heridal inside an existing sar_person YOLOv5 dataset.

- Uses a new, accessible Heridal YOLO data.yaml (train/val/test).
- Copies its images/labels into images/heridal_updated and labels/heridal_updated.
- Rebuilds per-source Heridal and two combined image lists, WITHOUT changing
  SeaDronesSee/NTIC images, labels, or their list entries.
- Writes backup copies of manifests/configs before changes.

Requires: pip install pyyaml
"""
from __future__ import annotations
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
import yaml

SPLITS = ('train', 'val', 'test')
EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}
PERSON_NAMES = {'person','people','pedestrian','human','swimmer','persons','humans','pedestrians','swimmers'}


def names_from_yaml(data):
    names = data.get('names')
    if isinstance(names, (list, tuple)):
        return {i: str(s).strip().lower() for i, s in enumerate(names)}
    if isinstance(names, dict):
        return {int(k): str(v).strip().lower() for k, v in names.items()}
    raise ValueError('New Heridal YAML needs names: [person] (or equivalent class list).')


def resolve_entry(spec, yaml_file, base):
    p = Path(str(spec)).expanduser()
    if p.is_absolute():
        if not p.exists():
            raise FileNotFoundError(f'YAML references missing path {p}')
        return p.resolve()
    candidates = [base / p, yaml_file.parent / p]
    # Some Roboflow exports use train: ../train/images even though the
    # actual train/ directory is alongside data.yaml.
    bits = p.parts
    while bits and bits[0] in {'.', '..'}:
        bits = bits[1:]
        if bits:
            candidates.extend([base.joinpath(*bits), yaml_file.parent.joinpath(*bits)])
    existing = [c.resolve() for c in candidates if c.exists()]
    if not existing:
        raise FileNotFoundError(f'Cannot locate YAML path {spec!r}. Tried:\n' + '\n'.join('  '+str(c) for c in candidates))
    if existing[0] != candidates[0].resolve():
        print(f'[path fallback] {spec!r} -> {existing[0]}')
    return existing[0]


def read_split_images(spec, yaml_file, base):
    if isinstance(spec, list):
        images = []
        for s in spec:
            images.extend(read_split_images(s, yaml_file, base))
        return images
    p = resolve_entry(spec, yaml_file, base)
    if p.is_dir():
        out = sorted(q.resolve() for q in p.rglob('*') if q.is_file() and q.suffix.lower() in EXTS)
    elif p.suffix.lower() == '.txt':
        out = []
        for line in p.read_text(encoding='utf8').splitlines():
            t = line.strip()
            if not t:
                continue
            f = Path(t).expanduser()
            if not f.is_absolute():
                # YOLOv5 treats ./foo in manifests as relative to the manifest.
                candidates = [p.parent / f, base / f, yaml_file.parent / f]
                f = next((x for x in candidates if x.is_file()), candidates[0])
            if not f.is_file() or f.suffix.lower() not in EXTS:
                raise FileNotFoundError(f'Invalid image path in {p}: {t!r}')
            out.append(f.resolve())
    elif p.suffix.lower() in EXTS:
        out = [p]
    else:
        raise ValueError(f'YAML path is not an image directory, image, or .txt list: {p}')
    if not out:
        raise ValueError(f'Empty dataset split at {p}')
    return out


def yolo_label_path(image):
    parts = list(image.parts)
    matches = [i for i, part in enumerate(parts[:-1]) if part.lower() == 'images']
    if not matches:
        raise ValueError(f'Cannot find labels for image without an images/ directory: {image}')
    idx = matches[-1]
    label = Path(*parts[:idx], 'labels', *parts[idx+1:]).with_suffix('.txt')
    if not label.is_file():
        raise FileNotFoundError(f'Missing YOLO label for {image}: expected {label}')
    return label


def normalized_boxes(label, person_ids, valid_ids):
    result = []
    for i, line in enumerate(label.read_text(encoding='utf-8-sig').splitlines(), 1):
        fields = line.split()
        if not fields:
            continue
        if len(fields) != 5:
            raise ValueError(f'{label}:{i}: Expected class cx cy w h, got {len(fields)} columns')
        old = int(fields[0])
        if old not in valid_ids:
            raise ValueError(f'{label}:{i}: Class ID {old} missing in new YAML names')
        vals = [float(v) for v in fields[1:]]
        x, y, w, h = vals
        if not (0 <= x <= 1 and 0 <= y <= 1 and w > 0 and h > 0 and x-w/2 >= -0.002
                and x+w/2 <= 1.002 and y-h/2 >= -0.002 and y+h/2 <= 1.002):
            raise ValueError(f'{label}:{i}: Bounding box is not valid normalized YOLO xywh')
        if old in person_ids:
            result.append('0 ' + ' '.join(f'{v:.8f}' for v in vals))
    return result


def atomic_text(path, txt):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(txt, encoding='utf8')
    temp.replace(path)


def is_heridal_entry(line, root):
    # Includes original paths and entries from prior runs of this updater.
    normalized = line.replace('\\','/')
    return '/images/heridal/' in normalized or '/images/heridal_updated/' in normalized


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset-root', required=True, type=Path, help='The existing datasets/sar_person directory')
    ap.add_argument('--new-heridal-yaml', required=True, type=Path, help='Teammate\'s updated Heridal data.yaml')
    ap.add_argument('--new-heridal-root', type=Path, help='Override dataset root if YAML paths do not resolve')
    ap.add_argument('--dry-run', action='store_true', help='Validate and count before copying anything')
    ap.add_argument('--allow-non-70-20-10', action='store_true',
                    help='Allow teammate split ratios that differ from requested 70/20/10')
    args = ap.parse_args()
    root = args.dataset_root.expanduser().resolve()
    ypath = args.new_heridal_yaml.expanduser().resolve()
    if not root.is_dir() or not (root/'splits').is_dir():
        ap.error(f'Not an existing prepared dataset: {root}')
    if not ypath.is_file():
        ap.error(f'New Heridal YAML not found: {ypath}')
    data = yaml.safe_load(ypath.read_text(encoding='utf8'))
    if not isinstance(data, dict):
        raise ValueError('New Heridal YAML is not a mapping')
    names = names_from_yaml(data)
    keep = {i for i,n in names.items() if n.replace('_',' ').replace('-',' ') in PERSON_NAMES}
    if not keep:
        raise ValueError(f'New Heridal YAML has no person-like class: {names}. Verify annotations first.')
    print('New Heridal classes:', names, '; remapping', sorted(keep), '-> 0/person')
    base = args.new_heridal_root.expanduser().resolve() if args.new_heridal_root else ypath.parent
    if not args.new_heridal_root and data.get('path'):
        base = resolve_entry(data['path'], ypath, ypath.parent)
    samples = {}
    seen = set()
    for split in SPLITS:
        if split not in data:
            raise ValueError(f'New Heridal YAML missing {split}: entry. Need train, val AND test to update combined datasets.')
        images = read_split_images(data[split], ypath, base)
        rows = []
        for image in images:
            if image in seen:
                raise ValueError(f'Image appears in more than one split: {image}')
            seen.add(image)
            lab = yolo_label_path(image)
            rows.append((image, normalized_boxes(lab, keep, names)))
        samples[split] = rows
    counts = {s:len(samples[s]) for s in SPLITS}
    person_boxes = sum(len(boxes) for split_rows in samples.values() for _, boxes in split_rows)
    if person_boxes == 0:
        raise ValueError('No person bounding boxes found in updated Heridal labels. Verify class names and annotation data.')
    print('New Heridal split sizes:', counts, '; person boxes:', person_boxes)
    total = sum(counts.values())
    ratios = {s:round(counts[s]/total, 4) for s in SPLITS}
    print('New Heridal ratios:', ratios)
    if any(abs(ratios[s]-r)>0.035 for s,r in zip(SPLITS,(.7,.2,.1))):
        if not args.allow_non_70_20_10:
            raise ValueError('Updated Heridal splits are not approximately 70/20/10. '
                             'Use an updated 70/20/10 YAML/splits or pass '
                             '--allow-non-70-20-10 to preserve the teammate splits explicitly.')
        print('WARNING: The teammate\'s split is not approximately 70/20/10; it is being preserved as given.')
    combos = ('heridal_sea', 'heridal_sea_ntic')
    saved_nonheridal = {}
    original_heridal = {}
    for tag in combos:
        tagdir = root / 'splits'
        if not (root/'configs'/f'{tag}.yaml').is_file():
            raise FileNotFoundError(f'Missing existing combined YAML: {root / "configs" / f"{tag}.yaml"}')
        saved_nonheridal[tag] = {}
        original_heridal[tag] = {}
        for split in SPLITS:
            p = tagdir/f'{tag}_{split}.txt'
            if not p.is_file():
                raise FileNotFoundError(f'Missing existing combined manifest: {p}')
            all_lines = [line.strip() for line in p.read_text(encoding='utf8').splitlines() if line.strip()]
            saved_nonheridal[tag][split] = [line for line in all_lines if not is_heridal_entry(line, root)]
            original_heridal[tag][split] = len(all_lines)-len(saved_nonheridal[tag][split])
            if not saved_nonheridal[tag][split] or not original_heridal[tag][split]:
                raise ValueError(f'{p} does not look like a combined Heridal+other dataset image list. '\
                                 f'Found {original_heridal[tag][split]} Heridal and '\
                                 f'{len(saved_nonheridal[tag][split])} other entries.')
            # This validation protects against silently mixing Mac/AWS paths.
            bad = [x for x in saved_nonheridal[tag][split] if not Path(x).is_file()]
            if bad:
                raise FileNotFoundError(f'{p}: Non-Heridal image not found: {bad[0]}. '\
                                        'Relocate the existing dataset paths before updating.')
    for tag in combos:
        print(f'{tag}: original Heridal={original_heridal[tag]}; unchanged non-Heridal='
              f'{ {s:len(saved_nonheridal[tag][s]) for s in SPLITS} }')
    if args.dry_run:
        print('DRY RUN PASSED: no files changed.')
        return

    # Stage all new Heridal content in a different subdirectory, leaving original unchanged.
    updated_paths = {}
    new_manifest_rows = []
    for split, rows in samples.items():
        updated_paths[split] = []
        for image, boxes in rows:
            digest = hashlib.sha1(str(image).encode('utf8')).hexdigest()[:20]
            filename = f'heridal_new_{digest}{image.suffix.lower()}'
            dst = root/'images'/'heridal_updated'/split/filename
            lab = root/'labels'/'heridal_updated'/split/(Path(filename).stem+'.txt')
            dst.parent.mkdir(parents=True,exist_ok=True)
            lab.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(image, dst)
            atomic_text(lab, '\n'.join(boxes)+('\n' if boxes else ''))
            updated_paths[split].append(str(dst))
            new_manifest_rows.append({'dataset':'heridal','original_image':str(image),
                        'original_split':split,'new_split':split,'person_boxes':len(boxes),
                        'output_image':str(dst),'output_label':str(lab)})
        updated_paths[split].sort()

    # Back up only metadata that we modify; no Sea/NTIC data files are changed.
    backup_dir = root/'heridal_update_backup'
    backup_dir.mkdir(exist_ok=True)
    paths_to_modify = [root/'splits'/f'{t}_{s}.txt' for t in combos for s in SPLITS]
    paths_to_modify.extend(root/'splits'/f'heridal_{s}.txt' for s in SPLITS)
    paths_to_modify.append(root/'configs'/'heridal.yaml')
    for name in ('manifest.csv','summary.json'):
        if (root/name).exists():
            paths_to_modify.append(root/name)
    for p in paths_to_modify:
        if p.is_file():
            shutil.copy2(p, backup_dir/p.name)

    for split in SPLITS:
        atomic_text(root/'splits'/f'heridal_{split}.txt','\n'.join(updated_paths[split])+'\n')
        for tag in combos:
            # Preserve Sea/NTIC image-list entries verbatim and in the same order.
            combined = saved_nonheridal[tag][split] + updated_paths[split]
            atomic_text(root/'splits'/f'{tag}_{split}.txt','\n'.join(combined)+'\n')
    heridal_yaml = {'path':str(root),'train':'splits/heridal_train.txt',
                'val':'splits/heridal_val.txt','test':'splits/heridal_test.txt',
                'nc':1,'names':['person']}
    atomic_text(root/'configs'/'heridal.yaml',yaml.safe_dump(heridal_yaml, sort_keys=False))

    mf = root/'manifest.csv'
    if mf.is_file():
        with mf.open(newline='',encoding='utf8') as f:
            rdr=csv.DictReader(f); fields=rdr.fieldnames; old_rows=list(rdr)
        if fields:
            other_rows = [r for r in old_rows if r.get('dataset')!='heridal']
            with mf.open('w',newline='',encoding='utf8') as f:
                writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
                writer.writeheader(); writer.writerows(other_rows+new_manifest_rows)
    summary_path=root/'summary.json'
    if summary_path.is_file():
        doc=json.loads(summary_path.read_text(encoding='utf8'))
        doc.setdefault('sources',{})['heridal'] = {
            'images':total,
            'persons':sum(r['person_boxes'] for r in new_manifest_rows),
            'negatives':sum(r['person_boxes']==0 for r in new_manifest_rows),
            'splits':counts,
        }
        doc.setdefault('notes',[]).append('Heridal replaced using teammate YAML; SeaDronesSee and NTIC unchanged. Check Heridal test split baseline comparability.')
        atomic_text(summary_path,json.dumps(doc,indent=2)+'\n')
    print('\nSUCCESS. Updated ONLY Heridal paths and metadata; SeaDronesSee and NTIC untouched.')
    print('Combined config 1:',root/'configs'/'heridal_sea.yaml')
    print('Combined config 2:',root/'configs'/'heridal_sea_ntic.yaml')
    print('Metadata backup:',backup_dir)
    print('NOTE: Combined test set changed if the new Heridal test split differs from the old one.')

if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, yaml.YAMLError) as e:
        sys.exit('ERROR: '+str(e))
