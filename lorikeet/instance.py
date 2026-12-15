import cv2
import numpy as np
from lorikeet.models.instance_palette import PALETTE_M11

MIN_AREA = 256
BG_THRESH = -.85


def decode_v32(rgb):
    features = rgb.reshape(-1, 3).astype(np.float32) / 127.5 - 1.
    keys, distances = [], []
    for start in range(0, len(features), 8192):
        d2 = _cdist2(features[start:start + 8192], PALETTE_M11)
        keys.append(d2.argmin(1).astype(np.int64) + 1)
        distances.append(np.sqrt(d2.min(1)))
    key = np.concatenate(keys)
    key[(features < BG_THRESH).all(1)] = 0
    key = key.reshape(rgb.shape[:2])
    comp = _components(key)
    area, mdist, thick = _features(comp, np.concatenate(distances).reshape(key.shape))
    return decode(key, comp, area, mdist, thick, {'A': 1024, 'D': np.inf, 'T': 3., 'inst': 'color'}, MIN_AREA)

def _fill_unlabeled(seg):
    unk = seg == 0
    if not unk.any() or unk.all():
        return seg
    (_, near) = cv2.distanceTransformWithLabels(unk.astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
    lut = np.zeros(near.max() + 1, np.int32)
    lut[near[~unk]] = seg[~unk]
    return np.where(unk, lut[near], seg)


def _cdist2(a, b):
    a = np.ascontiguousarray(a, np.float32)
    b = np.ascontiguousarray(b, np.float32)
    d2 = (a * a).sum(1)[:, None] - 2.0 * (a @ b.T) + (b * b).sum(1)[None]
    return np.maximum(d2, 0.0)

def _components(key):
    from skimage.measure import label
    comp = label(key, background=0, connectivity=1).astype(np.int64)
    n = int(comp.max())
    parent = np.arange(n + 1)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    (l, r) = (comp[:, 0], comp[:, -1])
    same = (key[:, 0] == key[:, -1]) & (l > 0) & (r > 0)
    for (a, b) in zip(l[same], r[same]):
        (ra, rb) = (find(a), find(b))
        if ra != rb:
            parent[rb] = ra
    roots = np.array([find(i) for i in range(n + 1)])
    return roots[comp]

def _features(comp, dist):
    n = int(comp.max()) + 1
    area = np.bincount(comp.ravel(), minlength=n).astype(np.float64)
    dsum = np.bincount(comp.ravel(), weights=dist.ravel(), minlength=n)
    edge = np.zeros(comp.shape, bool)
    edge[:, :-1] |= comp[:, :-1] != comp[:, 1:]
    edge[:, 1:] |= comp[:, :-1] != comp[:, 1:]
    edge[:-1] |= comp[:-1] != comp[1:]
    edge[1:] |= comp[:-1] != comp[1:]
    edge[:, 0] |= comp[:, 0] != comp[:, -1]
    edge[:, -1] |= comp[:, 0] != comp[:, -1]
    per = np.bincount(comp[edge].ravel(), minlength=n).astype(np.float64)
    return (area, dsum / np.maximum(area, 1), 2.0 * area / np.maximum(per, 1))

def decode(key, comp, area, mdist, thick, cfg, min_area):
    bad = (area < cfg['A']) & ((mdist > cfg['D']) | (thick < cfg['T']))
    bad[0] = False
    lab = (comp if cfg['inst'] == 'comp' else key).copy()
    lab[bad[comp]] = 0
    (ids, cnt) = np.unique(lab, return_counts=True)
    keep = ids[(ids > 0) & (cnt >= min_area)]
    remap = np.zeros(int(lab.max()) + 1, np.int64)
    remap[keep] = np.arange(1, len(keep) + 1)
    return _fill_unlabeled(remap[lab].astype(np.int32))

