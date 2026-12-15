"""Measured ridge period (mm) per region of a generator height map, from local spectra.
usage: python measure_period.py <height.png> <dpi> <regions.png> <regions_dpi>"""
import sys
import numpy as np
from PIL import Image

h = (np.array(Image.open(sys.argv[1])).astype(np.float32) - 32768) / 32767.5
dpi = float(sys.argv[2]); reg = np.array(Image.open(sys.argv[3]).convert("RGB")).astype(int); k = float(sys.argv[4]) / dpi
mm = 25.4 / dpi
P = int(round(3.2 / mm)) // 2 * 2          # 3.2 mm patches
win = np.outer(np.hanning(P), np.hanning(P))
fy = np.fft.fftfreq(P)[:, None]; fx = np.fft.fftfreq(P)[None, :]
fr = np.hypot(fx, fy)
cols = {"distal": (220, 80, 40), "middle": (80, 180, 40), "proximal": (40, 160, 200), "interdigital": (200, 80, 180),
        "thenar": (220, 140, 60), "hypothenar": (200, 80, 80), "central": (160, 160, 160), "wrist": (40, 80, 120)}
res = {n: [] for n in cols}
H, W = h.shape
for y in range(0, H - P, P // 2):
    for x in range(0, W - P, P // 2):
        c = reg[min(int((y + P / 2) * k), reg.shape[0] - 1), min(int((x + P / 2) * k), reg.shape[1] - 1)]
        name = next((n for n, cc in cols.items() if np.all(np.abs(c - cc) < 12)), None)
        if name is None:
            continue
        # the whole patch must be in that region
        r0 = reg[int(y * k):int((y + P) * k), int(x * k):int((x + P) * k)]
        if np.mean(np.all(np.abs(r0 - cols[name]) < 12, axis=-1)) < 0.9:
            continue
        p = h[y:y + P, x:x + P]
        p = (p - p.mean()) * win
        S = np.abs(np.fft.fft2(p)) ** 2
        band = (fr > 1 / 40.0) & (fr < 0.5)
        f = fr[band][np.argmax(S[band])]
        res[name].append(mm / f)
for n, v in res.items():
    if v:
        v = np.array(v)
        print(f"{n:12s} n={len(v):4d}  period median {np.median(v):.3f} mm  (p25 {np.percentile(v,25):.3f}, p75 {np.percentile(v,75):.3f})  ridges/5mm {5/np.median(v):.1f}")
