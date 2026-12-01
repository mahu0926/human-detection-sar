#!/usr/bin/env python3
"""Prepare reproducible, single-class YOLOv5 Search-and-Rescue datasets.

Inputs: Heridal.zip (or extracted directory), Ultralytics SeaDronesSee NDJSON,
optional NTIC.zip (or extracted directory). Local archives may use YOLO txt,
COCO JSON, or Pascal VOC XML annotations.

Outputs: paired images/labels, seeded per-source 70/20/10 stratified splits,
image-list manifests, and YOLOv5 YAML files for two training experiments.

Run with --help. No network is required except to fetch SeaDronesSee image URLs.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import csv
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import stat
import sys
import tempfile
import time
from urllib.parse import parse_qs, urlparse
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

import yaml
from PIL import Image

IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}
PERSON_ALIASES = {'person', 'persons', 'people', 'human', 'humans', 'pedestrian', 'pedestrians', 'swimmer', 'swimmers'}
SPLITS = ('train', 'val', 'test')
RATIOS = (0.70, 0.20, 0.10)


@dataclass
class Sample:
    source: str
    key: str
    image_name: str
    image_path: Path | None
    boxes: list[tuple[float, float, float, float]]
    old_split: str = ''
    url: str = ''
    new_split: str = ''
    dest: Path | None = field(default=None, compare=False)


def canonical(name: str) -> str:
    return ' '.join(str(name).lower().replace('_', ' ').replace('-', ' ').split())


def selected_names(spec: str | None) -> set[str]:
    return {canonical(s) for s in (spec.split(',') if spec else PERSON_ALIASES) if canonical(s)}


def make_names(raw) -> dict[int, str]:
    if isinstance(raw, list):
        return {i: str(v) for i, v in enumerate(raw)}
    if isinstance(raw, dict):
        return {int(k): str(v) for k, v in raw.items()}
    raise ValueError('Class metadata must contain names: [..] or names: {0: ...}.')


def split_hint(path: Path) -> str:
    """Recognize Roboflow and NTIC's 70_percent_train-style split folders."""
    for bit in path.parts[:-1]:
        bit = bit.lower().replace('-', '_')
        # Examples: train, valid, test, 70_percent_train, 70_percent_val.
        match = re.fullmatch(r'(?:\d+_percent_)?(train|training|val|valid|validation|test|testing)', bit)
        if match:
            term = match.group(1)
            return ('train' if term in {'train', 'training'} else
                    'val' if term in {'val', 'valid', 'validation'} else 'test')
    return ''


def check_box(box, context='') -> tuple[float, float, float, float]:
    try:
        a = tuple(float(z) for z in box)
        x, y, w, h = a
    except Exception as e:
        raise ValueError(f'{context}: expected normalized [x_center,y_center,w,h], got {box!r}') from e
    if not all(math.isfinite(z) for z in a) or w <= 0 or h <= 0:
        raise ValueError(f'{context}: nonpositive/invalid box {a}')
    left, right, top, bottom = x - w/2, x + w/2, y - h/2, y + h/2
    if min(left, top) < -0.002 or max(right, bottom) > 1.002:
        raise ValueError(f'{context}: box goes outside image: {a}')
    # Small roundoff errors can be clipped, rather than invalidating good data.
    left, top, right, bottom = max(0., left), max(0., top), min(1., right), min(1., bottom)
    if right <= left or bottom <= top:
        raise ValueError(f'{context}: zero-area box after clipping')
    return ((left + right)/2, (top + bottom)/2, right - left, bottom - top)


def safe_unzip(archive: Path, target: Path):
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            filename = member.filename.replace('\\', '/')
            pieces = Path(filename).parts
            if not filename or filename.startswith('/') or '..' in pieces or filename.startswith('__MACOSX/'):
                if filename.startswith('__MACOSX/'):
                    continue
                raise ValueError(f'Unsafe ZIP path: {member.filename!r}')
            if stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError(f'ZIP contains a symlink (not supported): {filename}')
            out = target.joinpath(*pieces)
            if member.is_dir():
                out.mkdir(parents=True, exist_ok=True)
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            with z.open(member) as src, out.open('wb') as dst:
                shutil.copyfileobj(src, dst, length=1024*1024)


def image_index(root: Path) -> tuple[list[Path], dict[str, list[Path]]]:
    imgs = sorted(p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    lookup = collections.defaultdict(list)
    for p in imgs:
        lookup[p.name.lower()].append(p)
    return imgs, lookup


def label_for_image(image: Path) -> Path | None:
    parts = list(image.parts)
    indices = [i for i, seg in enumerate(parts[:-1]) if seg.lower() == 'images']
    for idx in reversed(indices):
        proposal = Path(*parts[:idx], 'labels', *parts[idx+1:]).with_suffix('.txt')
        if proposal.is_file():
            return proposal
    return None


def guess_label_path(image: Path) -> Path:
    parts = list(image.parts)
    indices = [i for i, seg in enumerate(parts[:-1]) if seg.lower() == 'images']
    if not indices:
        raise ValueError(f'YOLO image is not located under an images/ folder: {image}')
    idx = indices[-1]
    return Path(*parts[:idx], 'labels', *parts[idx+1:]).with_suffix('.txt')


def observed_yolo_class_ids(root: Path) -> collections.Counter:
    """Count class IDs in labels paired with actual images; avoid unrelated .txt files."""
    images, _ = image_index(root)
    ids = collections.Counter()
    for im in images:
        lab = label_for_image(im)
        if lab is None:
            continue
        for n, line in enumerate(lab.read_text(encoding='utf-8-sig').splitlines(), 1):
            fields = line.strip().split()
            if not fields:
                continue
            if len(fields) != 5:
                raise ValueError(f'{lab}:{n}: expected five YOLO box columns; got {len(fields)}')
            try:
                old_id = int(fields[0])
            except ValueError as ex:
                raise ValueError(f'{lab}:{n}: class ID must be an integer') from ex
            if old_id < 0:
                raise ValueError(f'{lab}:{n}: negative class ID {old_id}')
            ids[old_id] += 1
    return ids


def detect_yolo_names(root: Path, cli_names: str | None, source: str) -> dict[int, str]:
    # An explicit mapping must override autodetection, including exported YAMLs.
    if cli_names is not None:
        result = {i: n.strip() for i, n in enumerate(cli_names.split(','))}
        if not result or any(not name for name in result.values()):
            raise ValueError(f'[{source}] Empty class name in --{source}-names')
        print(f'[{source}] Using explicit class mapping: {result}')
        return result
    yaml_files = sorted([p for p in root.rglob('*.yaml') if p.is_file()] +
                        [p for p in root.rglob('*.yml') if p.is_file()],
                        key=lambda p: (p.name.lower() not in {'data.yaml','dataset.yaml','data.yml'}, len(p.parts)))
    for p in yaml_files:
        try:
            data = yaml.safe_load(p.read_text(encoding='utf8'))
            if isinstance(data, dict) and 'names' in data:
                print(f'[{source}] Class names loaded from {p.relative_to(root)}')
                return make_names(data['names'])
        except (OSError, ValueError, yaml.YAMLError):
            continue
    ids = observed_yolo_class_ids(root)
    print(f'[{source}] No class-name YAML; observed class IDs in YOLO labels: {dict(sorted(ids.items()))}')
    if set(ids) == {0}:
        # Single-class SAR export: no class-name metadata to validate semantics.
        # Never silently infer multiclass mappings.
        print(f'[WARNING: {source}] No data.yaml. Assuming class ID 0 means "person" '
              f'BECAUSE only ID 0 is annotated. Check the source dataset documentation/labels '
              f'before training. Override with --{source}-names if needed.', flush=True)
        return {0: 'person'}
    if not ids:
        raise ValueError(f'[{source}] No YOLO class IDs found in paired labels; check label files.')
    raise ValueError(f'[{source}] No class-name YAML and multiple/nonzero IDs {sorted(ids)}. '
                     f'Provide --{source}-names "person,other_class,..." in ID order '
                     f'(use real names from the dataset; do not guess).')


def load_yolo(root: Path, source: str, allowed: set[str], names_override: str | None,
              allow_missing_labels: bool) -> list[Sample]:
    names = detect_yolo_names(root, names_override, source)
    keep = {k for k, v in names.items() if canonical(v) in allowed}
    print(f'[{source}] YOLO classes={names}; mapping old IDs {sorted(keep)} -> person (0)')
    if not keep:
        raise ValueError(f'[{source}] No person-like class found. Specify --{source}-person-classes with exact class names.')
    images, _ = image_index(root)
    records = []
    no_label_count = 0
    for img in images:
        lab = label_for_image(img)
        if lab is None and not allow_missing_labels:
            no_label_count += 1
            continue
        boxes = []
        if lab is not None:
            for ln, line in enumerate(lab.read_text(encoding='utf-8-sig').splitlines(), 1):
                fields = line.strip().split()
                if not fields:
                    continue
                if len(fields) != 5:
                    raise ValueError(f'{lab}:{ln}: YOLO detection requires 5 columns, got {len(fields)}')
                old_id = int(fields[0])
                if old_id not in names:
                    raise ValueError(f'{lab}:{ln}: unknown class ID {old_id} (YAML: {names})')
                bb = check_box(fields[1:], context=f'{lab}:{ln}')
                if old_id in keep:
                    boxes.append(bb)
        rel = img.relative_to(root).as_posix()
        records.append(Sample(source, rel, img.name, img, boxes, split_hint(img.relative_to(root))))
    if no_label_count:
        print(f'[{source}] {no_label_count} images skipped: missing YOLO label files (use --allow-missing-labels to treat as negatives after verifying annotations).')
    if not records:
        raise ValueError(f'No usable YOLO images under {root}. Check ZIP structure and labels.')
    return records


def find_image_for_annotation(filename: str, base: Path, root: Path,
                              lookup: dict[str, list[Path]]) -> Path:
    filename = filename.replace('\\', '/')
    rel = Path(filename)
    options = [base / rel, base / 'images' / rel, base.parent / rel, root / rel]
    for opt in options:
        if opt.is_file() and opt.suffix.lower() in IMAGE_EXTS:
            return opt
    candidates = lookup.get(rel.name.lower(), [])
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        # Prefer a matching split, then exact relative suffix.
        stem_suffix = filename.lower()
        matching = [p for p in candidates if p.as_posix().lower().endswith(stem_suffix)]
        if len(matching) == 1:
            return matching[0]
    raise ValueError(f'Could not uniquely resolve annotation image {filename!r}; candidate matches={len(candidates)}')


def load_coco(root: Path, source: str, allowed: set[str]) -> list[Sample]:
    _, lookup = image_index(root)
    records = []
    coco_files = []
    for p in sorted(root.rglob('*.json')):
        try:
            data = json.loads(p.read_text(encoding='utf-8'))
        except Exception:
            continue
        if not isinstance(data, dict) or not all(k in data for k in ('images', 'categories', 'annotations')):
            continue
        coco_files.append((p, data))
    if not coco_files:
        return []
    used = set()
    for path, data in coco_files:
        names = {int(c['id']): str(c['name']) for c in data['categories']}
        keep = {k for k, name in names.items() if canonical(name) in allowed}
        print(f'[{source}] COCO {path.name}: classes={names}; person IDs={sorted(keep)}')
        if not keep:
            raise ValueError(f'[{source}] No person categories in COCO annotations: {names}')
        # A COCO test export may contain images but no annotations at all.
        if not data['annotations']:
            print(f'[{source}] Skipping {path.name}: zero annotations (possibly unlabeled test export).')
            continue
        by_image = collections.defaultdict(list)
        for ann in data['annotations']:
            if int(ann['category_id']) not in names:
                raise ValueError(f'{path}: annotation refers to unknown category')
            if int(ann.get('iscrowd', 0)):
                continue
            by_image[ann['image_id']].append(ann)
        for img in data['images']:
            local_image = find_image_for_annotation(str(img['file_name']), path.parent, root, lookup)
            resolved = local_image.resolve()
            if resolved in used:
                raise ValueError(f'Image referenced in multiple COCO files: {resolved}')
            used.add(resolved)
            w, h = float(img['width']), float(img['height'])
            if w <= 0 or h <= 0:
                raise ValueError(f'{path}: invalid image dimensions {img}')
            boxes = []
            for ann in by_image.get(img['id'], []):
                if int(ann['category_id']) not in keep:
                    continue
                left, top, bw, bh = map(float, ann['bbox'])
                if bw <= 0 or bh <= 0:
                    continue
                boxes.append(check_box(((left+bw/2)/w, (top+bh/2)/h, bw/w, bh/h), str(path)))
            records.append(Sample(source, str(local_image.relative_to(root)), local_image.name,
                                  local_image, boxes, split_hint(local_image.relative_to(root)) or split_hint(path.relative_to(root))))
    return records


def load_voc(root: Path, source: str, allowed: set[str]) -> list[Sample]:
    xml_files = list(sorted(root.rglob('*.xml')))
    if not xml_files:
        return []
    _, lookup = image_index(root)
    records = []
    for xml in xml_files:
        try:
            doc = ET.parse(xml).getroot()
        except ET.ParseError:
            continue
        if doc.tag.lower() != 'annotation':
            continue
        name = (doc.findtext('filename') or xml.stem + '.jpg').strip()
        img = find_image_for_annotation(name, xml.parent, root, lookup)
        size = doc.find('size')
        if size is None:
            raise ValueError(f'{xml}: VOC annotation missing image size')
        w, h = float(size.findtext('width')), float(size.findtext('height'))
        boxes = []
        for obj in doc.findall('object'):
            if canonical(obj.findtext('name') or '') not in allowed:
                continue
            bb = obj.find('bndbox')
            if bb is None:
                continue
            x1, y1 = float(bb.findtext('xmin')), float(bb.findtext('ymin'))
            x2, y2 = float(bb.findtext('xmax')), float(bb.findtext('ymax'))
            if x2 <= x1 or y2 <= y1:
                continue
            boxes.append(check_box((((x1+x2)/2)/w, ((y1+y2)/2)/h,
                                    (x2-x1)/w, (y2-y1)/h), str(xml)))
        records.append(Sample(source, str(img.relative_to(root)), img.name, img, boxes,
                              split_hint(img.relative_to(root)) or split_hint(xml.relative_to(root))))
    return records


def load_archive(root: Path, source: str, names_override: str | None,
                 person_classes: str | None, allow_missing: bool) -> list[Sample]:
    allowed = selected_names(person_classes)
    images, _ = image_index(root)
    if not images:
        raise ValueError(f'[{source}] ZIP contains no images; it may be annotations-only. Supply the corresponding image files.')
    if any(label_for_image(im) is not None for im in images):
        records = load_yolo(root, source, allowed, names_override, allow_missing)
    else:
        records = load_coco(root, source, allowed)
        if not records:
            records = load_voc(root, source, allowed)
        if not records:
            raise ValueError(f'[{source}] Unknown ZIP annotation format. Supported: YOLO images+labels+data.yaml; COCO detection JSON; Pascal VOC XML. Please inspect the ZIP.')
    if not any(r.boxes for r in records):
        raise ValueError(f'[{source}] Zero person boxes after conversion; check class mappings.')
    print(f'[{source}] loaded {len(records):,} annotated images; '
          f'{sum(len(r.boxes) for r in records):,} person boxes; '
          f'{sum(not r.boxes for r in records):,} negatives.')
    return records


def load_sea(ndjson: Path, limit: int | None = None, positives_only: bool = False) -> list[Sample]:
    records = []
    original = collections.Counter()
    used_names = set()
    with ndjson.open(encoding='utf8') as f:
        header = json.loads(next(f))
        if header.get('type') != 'dataset' or header.get('task') != 'detect':
            raise ValueError('SeaDronesSee export must be Ultralytics detection NDJSON.')
        names = make_names(header.get('class_names'))
        keep = [i for i, name in names.items() if canonical(name) == 'swimmer']
        if len(keep) != 1:
            raise ValueError(f'Expected exactly one swimmer class; got {names}')
        swimmer_id = keep[0]
        print(f'[seadronessee] NDJSON classes={names}, swimmer class ID={swimmer_id}')
        for line_no, line in enumerate(f, 2):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get('type') != 'image':
                continue
            sp = row.get('split')
            original[sp] += 1
            if sp == 'test':
                if 'annotations' in row:
                    raise ValueError('This code assumes SeaDronesSee test images are unlabeled; inspect export before proceeding.')
                continue
            if sp not in {'train', 'val'} or 'annotations' not in row:
                raise ValueError(f'NDJSON line {line_no}: non-test image has no annotations or invalid split')
            name = row.get('file')
            if not name or Path(name).name != name or Path(name).suffix.lower() not in IMAGE_EXTS:
                raise ValueError(f'Unsafe SeaDronesSee filename at line {line_no}: {name}')
            if name in used_names:
                raise ValueError(f'Duplicate SeaDronesSee name: {name}')
            used_names.add(name)
            boxes = []
            for b in row['annotations'].get('boxes', []):
                if len(b) != 5 or int(b[0]) not in names:
                    raise ValueError(f'Invalid NDJSON bbox at line {line_no}: {b}')
                bb = check_box(b[1:], f'NDJSON line {line_no}')
                if int(b[0]) == swimmer_id:
                    boxes.append(bb)
            if positives_only and not boxes:
                continue
            url = row.get('url','')
            if urlparse(url).scheme != 'https':
                raise ValueError(f'Invalid URL at line {line_no}: expected HTTPS')
            records.append(Sample('seadronessee', name, name, None, boxes, sp, url))
            if limit and len(records) >= limit:
                break
    print(f'[seadronessee] original NDJSON counts {dict(original)}; '
          f'{len(records):,} annotated usable images; '
          f'{sum(len(r.boxes) for r in records):,} swimmer boxes; '
          f'{sum(not r.boxes for r in records):,} negatives')
    print('[seadronessee] Original unlabeled test images are excluded; annotated train+val will be re-split 70/20/10.')
    if len(records) < 3:
        raise ValueError('Not enough annotated SeaDronesSee images to create three splits')
    return records


def split_records(records: list[Sample], seed: int, preserve: bool = False):
    if len(records) < 3:
        raise ValueError(f'Only {len(records)} images for {records[0].source}; need at least 3')
    if preserve:
        if not all(s.old_split in SPLITS for s in records):
            raise ValueError('Cannot preserve original splits: some images are not tagged train/val/test')
        counts_preserved = collections.Counter(r.old_split for r in records)
        for k, target_ratio in zip(SPLITS, RATIOS):
            observed = counts_preserved[k] / len(records)
            if abs(observed - target_ratio) > 0.035:
                raise ValueError(f'Original {records[0].source} {k} ratio {observed:.2%} is not approximately {target_ratio:.0%}; cannot preserve and satisfy 70/20/10.')
        for r in records:
            r.new_split = r.old_split
    else:
        rng = random.Random(seed)
        for cohort in ([r for r in records if r.boxes], [r for r in records if not r.boxes]):
            cohort.sort(key=lambda r: r.key)
            rng.shuffle(cohort)
            n = len(cohort)
            a, b = round(n*0.70), round(n*0.20)
            for i, r in enumerate(cohort):
                r.new_split = ('train' if i < a else 'val' if i < a+b else 'test')
    counts = collections.Counter(r.new_split for r in records)
    if any(not counts[split] for split in SPLITS):
        raise ValueError(f'Split creates empty partition: {dict(counts)}. Need more samples.')
    print(f'[{records[0].source}] final 70/20/10 (or preserved) split: {dict(counts)}')


def verify_image(img: Path) -> bool:
    try:
        if not img.is_file() or not img.stat().st_size:
            return False
        with Image.open(img) as im:
            im.verify()
        return True
    except (OSError, ValueError):
        return False


def download_one(url: str, dest: Path, attempts: int = 4):
    p = urlparse(url)
    exp = parse_qs(p.query).get('Expires')
    if exp and float(exp[0]) <= time.time():
        raise RuntimeError(f'Image URL expired. Re-export NDJSON from Ultralytics before retrying: {p.path}')
    tmp = dest.with_name(dest.name + '.part')
    for i in range(attempts):
        try:
            req = urllib.request.Request(url, headers={'User-Agent':'YOLOv5-SAR-dataset-prep/1.0'})
            with urllib.request.urlopen(req, timeout=90) as response, tmp.open('wb') as out:
                shutil.copyfileobj(response, out, length=1024*1024)
            if not verify_image(tmp):
                raise OSError('Downloaded image failed Pillow verification')
            os.replace(tmp, dest)
            return
        except urllib.error.HTTPError as e:
            tmp.unlink(missing_ok=True)
            if e.code in (401, 403):
                raise RuntimeError('Sea image access denied; signed NDJSON URLs may have expired. Re-export.') from e
            if i == attempts-1:
                raise
        except Exception:
            tmp.unlink(missing_ok=True)
            if i == attempts-1:
                raise
        time.sleep(min(2**i, 8))


def dest_for(s: Sample, root: Path) -> Path:
    # Unique, stable basename; preserve YOLO's /images/ -> /labels/ correspondence.
    digest = hashlib.sha1((s.source + '/' + s.key).encode('utf8')).hexdigest()[:16]
    suffix = Path(s.image_name).suffix.lower()
    return root / 'images' / s.source / s.new_split / f'{s.source}_{digest}{suffix}'


def place_one(s: Sample, root: Path, sea_images_dir: Path | None, local_sea: dict[str, Path]):
    dest = dest_for(s, root)
    label = root / 'labels' / s.source / s.new_split / (dest.stem + '.txt')
    dest.parent.mkdir(parents=True, exist_ok=True)
    label.parent.mkdir(parents=True, exist_ok=True)
    if s.source == 'seadronessee':
        if not verify_image(dest):
            if sea_images_dir:
                existing = local_sea.get(s.image_name.lower())
                if not existing:
                    raise FileNotFoundError(f'Sea image missing from --sea-images-dir: {s.image_name}')
                shutil.copy2(existing, dest)
            else:
                download_one(s.url, dest)
    else:
        if not dest.exists():
            assert s.image_path is not None
            shutil.copy2(s.image_path, dest)
    rows = ['0 ' + ' '.join(f'{v:.8f}' for v in b) for b in s.boxes]
    label.write_text(('\n'.join(rows) + '\n') if rows else '', encoding='utf8')
    s.dest = dest
    return s


def save_manifest(root: Path, tag: str, splits_by_source: dict[str, list[Sample]], included: list[str]):
    """Save one image path per line; YOLOv5 supports image-list .txt in data YAML."""
    list_dir = root / 'splits'
    list_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split in SPLITS:
        images = [r.dest for src in included for r in splits_by_source[src] if r.new_split == split]
        if not images or any(p is None or not p.is_file() for p in images):
            raise RuntimeError(f'Cannot create valid {tag}/{split}: missing images')
        images.sort()
        (list_dir / f'{tag}_{split}.txt').write_text('\n'.join(str(p) for p in images) + '\n', encoding='utf8')
        counts[split] = len(images)
    yaml_data = {
        'path': str(root),
        'train': f'splits/{tag}_train.txt',
        'val': f'splits/{tag}_val.txt',
        'test': f'splits/{tag}_test.txt',
        'nc': 1,
        'names': ['person'],
    }
    cfg = root / 'configs' / f'{tag}.yaml'
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(yaml.safe_dump(yaml_data, sort_keys=False), encoding='utf8')
    print(f'[{tag}] {counts}  ->  {cfg}')
    return cfg


def main():
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    pa.add_argument('--heridal', required=True, type=Path, help='Heridal.zip or extracted dataset folder')
    pa.add_argument('--sea', required=True, type=Path, help='SeaDronesSee Ultralytics *.ndjson export')
    pa.add_argument('--ntic', type=Path, help='NTIC.zip or extracted folder (omit for Heridal+Sea only)')
    pa.add_argument('--output', required=True, type=Path, help='Output root (datasets are written to OUTPUT/sar_person)')
    pa.add_argument('--seed', type=int, default=0)
    pa.add_argument('--sea-workers', type=int, default=6)
    pa.add_argument('--sea-images-dir', type=Path, default=None, help='Optional existing SeaDronesSee images folder: avoids downloading URLs')
    pa.add_argument('--sea-positive-only', action='store_true', help='Exclude Sea images with no swimmer labels (default includes negatives)')
    pa.add_argument('--limit-sea', type=int, default=None, help='For local smoke tests ONLY; NEVER for experiments')
    pa.add_argument('--heridal-names', default=None, help='Class names in YOLO ID order if missing data.yaml')
    pa.add_argument('--ntic-names', default=None, help='Class names in YOLO ID order if missing data.yaml')
    pa.add_argument('--heridal-person-classes', default=None, help='Comma-separated exact person class names')
    pa.add_argument('--ntic-person-classes', default=None, help='Comma-separated exact person class names')
    pa.add_argument('--allow-missing-labels', action='store_true', help='Treat unannotated local images as negatives; verify first!')
    pa.add_argument('--preserve-heridal-splits', action='store_true', help='Use original Heridal train/val/test splits to match teammate; only if already 70/20/10')
    pa.add_argument('--preserve-ntic-splits', action='store_true', help='Keep existing NTIC 70_percent_train/val/test split, only if already approximately 70/20/10')
    args = pa.parse_args()
    if not 1 <= args.sea_workers <= 32:
        pa.error('--sea-workers must be 1..32')
    for arg in ('heridal', 'sea', 'ntic'):
        source = getattr(args, arg)
        if source and not source.expanduser().exists():
            pa.error(f'Input missing: {source}')
    root = (args.output.expanduser().resolve() / 'sar_person')
    root.mkdir(parents=True, exist_ok=True)
    work_dir = root / '_working'
    work_dir.mkdir(exist_ok=True)

    with tempfile.TemporaryDirectory(prefix='sar_unpack_', dir=work_dir) as tmp:
        tmp = Path(tmp)
        sources = {}
        for name in ('heridal', 'ntic'):
            p = getattr(args, name)
            if p is None:
                continue
            p = p.expanduser().resolve()
            if p.is_file():
                if p.suffix.lower() != '.zip':
                    raise ValueError(f'{name} input should be a ZIP or extracted directory: {p}')
                folder = tmp / name
                print(f'[{name}] Unpacking {p.name} ...', flush=True)
                safe_unzip(p, folder)
            else:
                folder = p
            records = load_archive(folder, name, getattr(args, f'{name}_names'),
                                   getattr(args, f'{name}_person_classes'), args.allow_missing_labels)
            split_records(records, args.seed, preserve=((name == 'heridal' and args.preserve_heridal_splits) or
                                                        (name == 'ntic' and args.preserve_ntic_splits)))
            sources[name] = records
        sea = load_sea(args.sea.expanduser().resolve(), args.limit_sea, args.sea_positive_only)
        split_records(sea, args.seed)
        sources['seadronessee'] = sea

        local_sea = {}
        if args.sea_images_dir:
            sea_dir = args.sea_images_dir.expanduser().resolve()
            for p in sea_dir.rglob('*'):
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                    key = p.name.lower()
                    if key in local_sea:
                        raise ValueError(f'Ambiguous Sea filename {key} in --sea-images-dir')
                    local_sea[key] = p
            print(f'[seadronessee] Found {len(local_sea):,} local images')
        all_samples = [r for dataset in sources.values() for r in dataset]
        print(f'Preparing {len(all_samples):,} images under {root}', flush=True)
        # Put local ZIP images first; then network-bound Sea images via worker pool.
        for source in ('heridal','ntic'):
            for i, record in enumerate(sources.get(source, []), 1):
                place_one(record, root, args.sea_images_dir, local_sea)
                if i % 500 == 0:
                    print(f'[{source}] copied {i:,}/{len(sources[source]):,}', flush=True)
        failures = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.sea_workers) as pool:
            future_map = {pool.submit(place_one, r, root, args.sea_images_dir, local_sea): r for r in sea}
            for n, future in enumerate(concurrent.futures.as_completed(future_map), 1):
                try:
                    future.result()
                except Exception as e:
                    failures.append((future_map[future].image_name, str(e)))
                if n % 200 == 0 or n == len(sea):
                    print(f'[seadronessee] images {n:,}/{len(sea):,}; failures={len(failures)}', flush=True)
        if failures:
            (root / 'download_failures.json').write_text(json.dumps(failures, indent=2))
            raise RuntimeError(f'{len(failures)} SeaDronesSee images failed. Rerun to resume. First error: {failures[0]}')

        summary = {}
        for source, records in sources.items():
            summary[source] = {'images': len(records), 'persons': sum(len(r.boxes) for r in records),
                               'negatives': sum(not r.boxes for r in records),
                               'splits': dict(collections.Counter(r.new_split for r in records))}
            save_manifest(root, source, sources, [source])
        save_manifest(root, 'heridal_sea', sources, ['heridal','seadronessee'])
        if 'ntic' in sources:
            save_manifest(root, 'heridal_sea_ntic', sources, ['heridal','seadronessee','ntic'])
        # Image-level provenance and checks; usable to audit split overlap.
        with (root / 'manifest.csv').open('w', newline='', encoding='utf8') as f:
            writer = csv.writer(f)
            writer.writerow(['dataset','original_image','original_split','new_split','person_boxes','output_image','output_label'])
            for r in all_samples:
                label = str(r.dest).replace(f'{os.sep}images{os.sep}', f'{os.sep}labels{os.sep}')
                label = str(Path(label).with_suffix('.txt'))
                writer.writerow([r.source,r.key,r.old_split,r.new_split,len(r.boxes),r.dest,label])
        (root / 'summary.json').write_text(json.dumps({'seed':args.seed,'ratio':'70/20/10 per source',
                                'class_names':['person'],'sources':summary,'notes':[
                                'SeaDronesSee exported test images lack annotations; only its annotated train/val are re-split.',
                                'Old Heridal mAP cannot be compared if held-out images change.',
                                'Only annotated person/swimmer boxes retained; other classes omitted.']},indent=2))
        print('\nSUCCESS -- final YAMLs:')
        print(root / 'configs' / 'heridal_sea.yaml')
        if args.ntic:
            print(root / 'configs' / 'heridal_sea_ntic.yaml')
        print('Per-dataset evaluation YAMLs: ' + ', '.join(str(root / 'configs' / (s+'.yaml')) for s in sources))
        print(f'Image-label manifest: {root / "manifest.csv"}')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, FileNotFoundError, RuntimeError, zipfile.BadZipFile) as err:
        print(f'ERROR: {err}', file=sys.stderr)
        sys.exit(1)
