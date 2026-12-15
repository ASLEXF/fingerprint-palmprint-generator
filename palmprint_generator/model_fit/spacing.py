"""Ridge spacing on the 3D surface over ridge spacing in the generator image, per region.
usage: python spacing.py <tile> <map2048.npy> <gen_height.png> <gen_dpi> [<regions.png> <regions_dpi>] [--png out.png]
map2048.npy comes from bake_tile.py; regions.png from -layers of the same seed and fit
(any dpi: its coordinates are scaled by regions_dpi / gen_dpi). Ratio 1 = the generator's
ridge period is kept on the model; only the stretch across the ridges counts."""
import os
import sys

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from common import tile_dir

args = [a for a in sys.argv[1:]]
png = None
if "--png" in args:
    i = args.index("--png"); png = args[i + 1]; del args[i:i + 2]
tile, mp_path, hpath, dpi = int(args[0]), args[1], args[2], float(args[3])
rpath, rdpi = (args[4], float(args[5])) if len(args) > 5 else (None, None)
gen_mm = 25.4 / dpi
m = np.load(mp_path).astype(np.float64)
xyz = np.load(os.path.join(tile_dir(tile), "xyz.npy")).astype(np.float64) * 1e3
ok = ndi.binary_erosion(~np.isnan(m[0]) & ~np.isnan(xyz[..., 0]), iterations=3)
J = np.stack([np.stack(np.gradient(m[0])[::-1], -1), np.stack(np.gradient(m[1])[::-1], -1)], -2)
J3 = np.stack([np.stack([np.gradient(xyz[..., k], axis=1) for k in range(3)], -1),
               np.stack([np.gradient(xyz[..., k], axis=0) for k in range(3)], -1)], -1)

h = (np.array(Image.open(hpath)).astype(np.float32) - 32768) / 32767.5
s = max(1.0, 0.25 / gen_mm)
hx = ndi.sobel(h, 1); hy = ndi.sobel(h, 0)
Txx = ndi.gaussian_filter(hx * hx, 3 * s); Tyy = ndi.gaussian_filter(hy * hy, 3 * s); Txy = ndi.gaussian_filter(hx * hy, 3 * s)
del hx, hy
theta = 0.5 * np.arctan2(2 * Txy, Txx - Tyy)
ys, xs = np.nonzero(ok)
gpx, gpy = m[0][ys, xs], m[1][ys, xs]
th = ndi.map_coordinates(theta, [gpy, gpx], order=0)
k_g = np.stack([np.cos(th), np.sin(th)], -1) / gen_mm
k_uv = np.einsum("nij,ni->nj", J[ys, xs], k_g * gen_mm)
J3p = J3[ys, xs]
G = np.einsum("nki,nkj->nij", J3p, J3p)
k3 = np.einsum("nki,ni->nk", J3p, np.linalg.solve(G, k_uv[..., None])[..., 0])
ratio = np.linalg.norm(k_g, axis=1) / np.linalg.norm(k3, axis=1)
p = np.percentile(ratio, [5, 25, 50, 75, 95])
print(f"all: p5 {p[0]:.2f} p25 {p[1]:.2f} median {p[2]:.2f} p75 {p[3]:.2f} p95 {p[4]:.2f}  within +-20% {np.mean(np.abs(np.log(ratio)) < np.log(1.2)):.2f}")
if rpath:
    reg = np.array(Image.open(rpath).convert("RGB")).astype(int)
    k = rdpi / dpi
    rc = reg[np.clip(np.round(gpy * k).astype(int), 0, reg.shape[0] - 1), np.clip(np.round(gpx * k).astype(int), 0, reg.shape[1] - 1)]
    cols = {"distal pad": (220, 80, 40), "middle ph.": (80, 180, 40), "proximal ph.": (40, 160, 200), "interdigital": (200, 80, 180),
            "thenar": (220, 140, 60), "hypothenar": (200, 80, 80), "central": (160, 160, 160), "wrist": (40, 80, 120)}
    for name, c in cols.items():
        sel = np.all(np.abs(rc - c) < 12, axis=1)
        if sel.sum() >= 100:
            r = ratio[sel]
            print(f"{name:13s} median {np.median(r):.2f}  p5 {np.percentile(r,5):.2f}  p95 {np.percentile(r,95):.2f}  within +-20% {np.mean(np.abs(np.log(r)) < np.log(1.2)):.2f}")
if png:
    img = np.zeros(ok.shape + (3,), np.uint8)
    lr = np.clip(np.log(ratio) / np.log(1.5), -1, 1)
    img[ys, xs, 0] = (np.clip(lr, 0, 1) * 255).astype(np.uint8)
    img[ys, xs, 2] = (np.clip(-lr, 0, 1) * 255).astype(np.uint8)
    img[ys, xs, 1] = ((1 - np.abs(lr)) * 120).astype(np.uint8)
    Image.fromarray(img).crop((950, 850, 2000, 2000)).save(png)
