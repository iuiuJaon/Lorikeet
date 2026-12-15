import numpy as np
PALETTE_N = 256

def build_palette(n=PALETTE_N):
    g = np.stack(np.meshgrid(*[np.arange(16, 256, 24)] * 3, indexing='ij'), -1).reshape(-1, 3).astype(np.float64)
    g = g[g.sum(1) > 120]
    picked = [np.array([255.0, 0.0, 0.0])]
    d = np.linalg.norm(g - picked[0], axis=1)
    while len(picked) < n:
        i = int(np.argmax(d))
        picked.append(g[i])
        d = np.minimum(d, np.linalg.norm(g - g[i], axis=1))
    return np.stack(picked).astype(np.uint8)
PALETTE = build_palette(PALETTE_N)
PALETTE_M11 = PALETTE.astype(np.float32) / 127.5 - 1.0

