"""Read-only hashing of every NITC image/label. Writes results to an .npz in the output dir.
usage: python -I hash_all.py <dataset_root> <out.npz>"""
import sys, os, hashlib, numpy as np
from PIL import Image
from concurrent.futures import ProcessPoolExecutor

N = 32
k = np.arange(N)
DCT = np.sqrt(2 / N) * np.cos(np.pi * (2 * k[None, :] + 1) * k[:, None] / (2 * N))
DCT[0] /= np.sqrt(2)


def work(args):
    p, lp = args
    raw = open(p, 'rb').read()
    fsha = hashlib.sha256(raw).hexdigest()
    with Image.open(p) as im:
        meta = {'format': im.format, 'size': im.size, 'mode': im.mode,
                'exif_tags': len(im.getexif()), 'info_keys': sorted(k for k in im.info if k not in ('jfif', 'jfif_version', 'jfif_unit', 'jfif_density', 'dpi'))}
        rgb = im.convert('RGB')
    a = np.asarray(rgb)
    psha = hashlib.sha256(a.tobytes() + str(a.shape).encode()).hexdigest()
    g = rgb.convert('L')
    # dHash 256-bit (same construction as the earlier tools/dhash.py, but from full decode)
    d = np.asarray(g.resize((17, 16), Image.BILINEAR), dtype=np.int16)
    dh = np.packbits((d[:, 1:] > d[:, :-1]).ravel())
    # pHash 64-bit (DCT of 32x32, top-left 8x8 excluding nothing, median threshold excl. DC)
    s = np.asarray(g.resize((N, N), Image.LANCZOS), dtype=np.float64)
    c = DCT @ s @ DCT.T
    low = c[:8, :8].ravel()
    ph = np.packbits(low > np.median(low[1:]))
    # tiny thumbnail for pixel-level similarity (64x36 gray)
    th = np.asarray(g.resize((64, 36), Image.BILINEAR), dtype=np.uint8)
    lab = open(lp, 'rb').read() if os.path.exists(lp) else b''
    lsha = hashlib.sha256(lab.strip()).hexdigest()
    boxes = np.array([[float(x) for x in l.split()] for l in lab.decode().splitlines() if l.strip()]).reshape(-1, 5)
    return fsha, psha, dh, ph, th, lsha, boxes, meta, len(raw)


if __name__ == '__main__':
    root, out = sys.argv[1], sys.argv[2]
    paths, splits, labs = [], [], []
    for sp in ['train', 'val', 'test']:
        d = os.path.join(root, 'images', sp)
        for f in sorted(os.listdir(d)):
            paths.append(os.path.join(d, f)); splits.append(sp)
            labs.append(os.path.join(root, 'labels', sp, os.path.splitext(f)[0] + '.txt'))
    with ProcessPoolExecutor() as ex:
        R = list(ex.map(work, zip(paths, labs), chunksize=16))
    fsha, psha, dh, ph, th, lsha, boxes, meta, sz = zip(*R)
    np.savez(out, paths=np.array(paths), splits=np.array(splits), fsha=np.array(fsha), psha=np.array(psha),
             dh=np.stack(dh), ph=np.stack(ph), th=np.stack(th), lsha=np.array(lsha),
             boxes=np.array(boxes, dtype=object), meta=np.array([repr(m) for m in meta]), size=np.array(sz))
    print('hashed', len(paths))
