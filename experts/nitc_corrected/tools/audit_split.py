"""Leakage audit for a split manifest (needs only numpy + Pillow).

Checks, across every pair of splits:
  1. exact duplicates  - SHA-256 of file bytes, of decoded RGB pixels, and of label files
  2. near-duplicates   - nearest cross-split neighbour by 64-bit DCT pHash and 256-bit dHash
  3. label overlap     - share of a query image's boxes reproduced (IoU>=0.5) by its nearest other-split frame
  4. scene leakage     - connected components of the near-duplicate graph that span >1 split,
                         at strict and at deliberately loose thresholds
  5. scene_id hygiene  - every scene_id must belong to exactly one split

Usage:
  python tools/audit_split.py --manifest splits/nitc_scene_split.csv --root datasets/nitc_scene \
      --out docs/split_audit.json [--workers 8]
Exit code 1 if any hard check (exact duplicates, scene_id in >1 split, loose-threshold component
spanning splits) fails.
"""
import argparse, csv, hashlib, json, os, sys, collections
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image

N = 32
_k = np.arange(N)
DCT = np.sqrt(2 / N) * np.cos(np.pi * (2 * _k[None, :] + 1) * _k[:, None] / (2 * N))
DCT[0] /= np.sqrt(2)


def hash_one(args):
    img, lab = args
    raw = open(img, 'rb').read()
    with Image.open(img) as im:
        rgb = im.convert('RGB')
    a = np.asarray(rgb)
    g = rgb.convert('L')
    d = np.asarray(g.resize((17, 16), Image.BILINEAR), dtype=np.int16)
    s = np.asarray(g.resize((N, N), Image.LANCZOS), dtype=np.float64)
    low = (DCT @ s @ DCT.T)[:8, :8].ravel()
    lb = open(lab, 'rb').read() if os.path.exists(lab) else b''
    boxes = [[float(x) for x in r.split()[1:5]] for r in lb.decode().splitlines() if r.strip()]
    return (hashlib.sha256(raw).hexdigest(), hashlib.sha256(a.tobytes() + str(a.shape).encode()).hexdigest(),
            hashlib.sha256(lb.strip()).hexdigest(), np.packbits((d[:, 1:] > d[:, :-1]).ravel()),
            np.packbits(low > np.median(low[1:])), boxes)


def hamming(H):
    B = np.unpackbits(H, axis=1).astype(np.int32)
    D = B.sum(1)[:, None] + B.sum(1)[None, :] - 2 * B @ B.T
    np.fill_diagonal(D, 10**6)
    return D


def iou(a, b):
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    inter = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(0, min(ay2, by2) - max(ay1, by1))
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-12)


def box_match(A, B):
    if not A:
        return float('nan')
    used, hit = set(), 0
    for a in A:
        best, bj = 0.0, -1
        for k, b in enumerate(B):
            if k not in used and (v := iou(a, b)) > best:
                best, bj = v, k
        if best >= 0.5:
            hit += 1; used.add(bj)
    return hit / len(A)


def components(adj):
    n = len(adj); par = list(range(n))
    def f(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    for i, j in zip(*np.where(np.triu(adj, 1))):
        par[f(i)] = f(j)
    return np.array([f(i) for i in range(n)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--root', required=True, help='dataset root the manifest image/label paths are relative to')
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=None)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.manifest)))
    S = np.array([r['split'] for r in rows]); scene = np.array([r['scene_id'] for r in rows])
    splits = [s for s in ('train', 'val', 'test') if (S == s).any()]
    with ProcessPoolExecutor(a.workers) as ex:
        R = list(ex.map(hash_one, [(os.path.join(a.root, r['image']), os.path.join(a.root, r['label'])) for r in rows],
                        chunksize=16))
    fsha, psha, lsha, dh, ph, boxes = zip(*R)
    n = len(rows); rep = {'n_images': n, 'counts': {s: int((S == s).sum()) for s in splits}, 'checks': {}}
    hard_fail = []

    # 1. exact duplicates
    for key, H in (('file_sha256', fsha), ('pixel_sha256', psha), ('label_sha256', lsha)):
        g = collections.defaultdict(list)
        for i, h in enumerate(H):
            g[h].append(i)
        dup = [v for v in g.values() if len(v) > 1]
        cross = [v for v in dup if len(set(S[v])) > 1]
        rep['checks'][f'exact_{key}'] = {'duplicate_groups': len(dup), 'cross_split_groups': len(cross),
                                         'cross_split_images': int(sum(len(v) for v in cross))}
        if cross and key != 'label_sha256':
            hard_fail.append(f'exact_{key}')
    # manifest hashes still match the files
    bad = [rows[i]['image'] for i in range(n) if rows[i].get('sha256_image') and rows[i]['sha256_image'] != fsha[i]]
    rep['checks']['manifest_sha256_matches_files'] = {'mismatches': len(bad), 'examples': bad[:5]}
    if bad:
        hard_fail.append('manifest_sha256')

    # 2-3. near duplicates + label overlap
    Dd, Dp = hamming(np.stack(dh)), hamming(np.stack(ph))
    rng = np.random.default_rng(0); x = rng.integers(0, n, 20000); y = rng.integers(0, n, 20000); m = x != y
    rep['random_pair_baseline'] = {'dhash256_pct_1_5_50': np.percentile(Dd[x[m], y[m]], [1, 5, 50]).tolist(),
                                   'phash64_pct_1_5_50': np.percentile(Dp[x[m], y[m]], [1, 5, 50]).tolist()}
    near = {}
    pairs = [(q, r) for q in splits for r in splits if splits.index(q) > splits.index(r)]
    for q, r in pairs:
        qi, ri = np.where(S == q)[0], np.where(S == r)[0]
        dmin = Dd[np.ix_(qi, ri)].min(1); pmin = Dp[np.ix_(qi, ri)].min(1)
        jn = ri[Dd[np.ix_(qi, ri)].argmin(1)]
        bm = np.array([box_match(boxes[i], boxes[j]) for i, j in zip(qi, jn)])
        near[f'{q}->{r}'] = {
            'n': int(len(qi)),
            'dhash256_le': {t: [int((dmin <= t).sum()), round(float((dmin <= t).mean() * 100), 2)] for t in (5, 10, 20, 30)},
            'phash64_le': {t: [int((pmin <= t).sum()), round(float((pmin <= t).mean() * 100), 2)] for t in (2, 4, 8, 10)},
            'dhash256_nearest_min_median': [int(dmin.min()), float(np.median(dmin))],
            'phash64_nearest_min_median': [int(pmin.min()), float(np.median(pmin))],
            'box_match_iou50_to_nearest': {'mean': round(float(np.nanmean(bm)), 4),
                                           'images_ge_0.8': [int((bm >= 0.8).sum()), round(float((bm >= 0.8).mean() * 100), 2)]},
        }
    rep['checks']['near_duplicates'] = near

    # 4. components spanning splits
    comp = {}
    for name, adj, hard in (('strict dHash<=10', Dd <= 10, False), ('dHash<=20', Dd <= 20, False),
                            ('pHash<=10 | dHash<=30', (Dp <= 10) | (Dd <= 30), True),
                            ('loose pHash<=12 | dHash<=40', (Dp <= 12) | (Dd <= 40), False)):
        lab = components(adj)
        mixed = [c for c in set(lab) if len(set(S[lab == c])) > 1]
        imgs = {s: int(sum(1 for i in np.where(S == s)[0] if lab[i] in set(mixed))) for s in splits}
        comp[name] = {'components': int(len(set(lab))), 'components_spanning_splits': len(mixed), 'images_in_them': imgs}
        if hard and mixed:
            hard_fail.append(f'components {name}')
    rep['checks']['cross_split_components'] = comp

    # 5. scene ids
    sc = {s: sorted(set(S[scene == s])) for s in sorted(set(scene))}
    multi = {k: v for k, v in sc.items() if len(v) > 1}
    rep['checks']['scene_ids'] = {'scene_to_split': {k: v[0] if len(v) == 1 else v for k, v in sc.items()},
                                  'scenes_in_multiple_splits': multi}
    if multi:
        hard_fail.append('scene_id in >1 split')
    rep['hard_failures'] = hard_fail
    rep['result'] = 'PASS' if not hard_fail else 'FAIL'
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(rep, open(a.out, 'w'), indent=2)
    print(json.dumps(rep, indent=2))
    sys.exit(1 if hard_fail else 0)


if __name__ == '__main__':
    main()
