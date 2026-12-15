"""Model side of one hand tile: palm island rasters, finger landmarks and crease lines.
usage: python prepare_tile.py <tile>      (after blender_dump.py)
Writes into WORK/t<tile>/:
  sculpt.npy   crease relief of the palm island at 2048 (mm, negative = groove, NaN outside)
  xyz.npy      3D position (m) of every island pixel at 2048
  mask.png     island mask at 2048;   sculpt.png  8 bit preview of the relief
  fingers.json per finger: tip, axis, flexion creases (centre, both edge points, distance
               from the tip along the surface in cm), tip first
  creases.json crease centre lines snapped to the groove floor, with radius in mm"""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

import heapq

from common import WORK, N, ROUGH_FINGERS, DATA, HAND_TILES, TIP_EXT_MM, tile_dir, island, palm_island, palm_with_tips
from raster import raster


# ---------------------------------------------------------------- UV islands (both tiles)
def islands(uv, vid):
    """connected components of quads sharing an edge with the same UVs on both ends."""
    F = len(uv)
    par = np.arange(F)

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a
    seen = {}
    for f in range(F):
        for k in range(4):
            a, b = vid[f, k], vid[f, (k + 1) % 4]
            ua, ub = tuple(np.round(uv[f, k], 6)), tuple(np.round(uv[f, (k + 1) % 4], 6))
            key = (a, ua, b, ub) if a < b else (b, ub, a, ua)
            if key in seen:
                ra, rb = find(f), find(seen[key])
                if ra != rb:
                    par[ra] = rb
            else:
                seen[key] = f
    return np.array([find(f) for f in range(F)])


def ensure_islands():
    path = os.path.join(WORK, "islands.npz")
    if os.path.exists(path):
        return
    d = np.load(os.path.join(WORK, "hand.npz"))
    np.savez(path, **{f"lab{t}": islands(d[f"uv{t}"], d[f"vid{t}"]) for t in HAND_TILES})


# ---------------------------------------------------------------- rasters
def rasters(tile, out, with_tips=True):
    uv, xyz, vid = palm_with_tips(tile) if with_tips else palm_island(tile)
    s = np.load(os.path.join(WORK, "sculpt.npz"))
    idx = np.searchsorted(s["hv"], vid)
    img = raster(uv, np.stack([s["off8"][idx]], -1), N)[..., 0] * 1e3
    np.save(os.path.join(out, "sculpt.npy"), img)
    np.save(os.path.join(out, "xyz.npy"), raster(uv, xyz, N))
    ok = ~np.isnan(img)
    Image.fromarray(ok.astype(np.uint8) * 255).save(os.path.join(out, "mask.png"))
    lo, hi = np.percentile(img[ok], [1, 99])
    g = np.zeros(img.shape, np.uint8); g[ok] = np.clip((img[ok] - lo) / (hi - lo) * 255, 0, 255)
    Image.fromarray(g).save(os.path.join(out, "sculpt.png"))


def bil(a, p):
    p = np.atleast_2d(p)
    x, y = p[:, 0], p[:, 1]
    x0 = np.clip(np.floor(x).astype(int), 0, N - 2); y0 = np.clip(np.floor(y).astype(int), 0, N - 2)
    fx = x - x0; fy = y - y0
    if a.ndim == 3:
        fx = fx[:, None]; fy = fy[:, None]
    return a[y0, x0] * (1 - fx) * (1 - fy) + a[y0, x0 + 1] * fx * (1 - fy) + a[y0 + 1, x0] * (1 - fx) * fy + a[y0 + 1, x0 + 1] * fx * fy


# ---------------------------------------------------------------- finger landmarks
def fingers(out):
    off = np.load(os.path.join(out, "sculpt.npy"))
    xyz = np.load(os.path.join(out, "xyz.npy"))
    inside = ~np.isnan(off)

    def is_in(p):
        xi, yi = int(round(p[0])), int(round(p[1]))
        return 0 <= xi < N and 0 <= yi < N and inside[yi, xi]

    def edges_at(c, nx, reach=70):
        res = []
        for sgn in (1, -1):
            last = c.copy()
            for w in np.arange(0, reach, 0.5):
                p = c + sgn * nx * w
                if not is_in(p):
                    break
                last = p
            res.append(last)
        return res

    def dist3(p, q, n=40):
        t = np.linspace(0, 1, n)[:, None]
        P = bil(xyz, p[None] * (1 - t) + q[None] * t)
        P = P[~np.isnan(P).any(1)]
        return float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()) * 100

    res = {}
    for name, (tip, base) in ROUGH_FINGERS.items():
        tip = np.array(tip, float); base = np.array(base, float)
        # three passes: midpoints between the island edges across the finger -> axis line
        for _ in range(3):
            L = np.linalg.norm(base - tip); ax = (base - tip) / L; nx = np.array([-ax[1], ax[0]])
            mids = []
            for t in np.arange(15, L - 10, 4.0):
                e1, e2 = edges_at(tip + ax * t, nx)
                if np.linalg.norm(e1 - e2) >= 10:
                    mids.append((e1 + e2) / 2)
            mids = np.array(mids); m0 = mids.mean(0)
            d = np.linalg.svd(mids - m0)[2][0]
            d = d if d @ ax > 0 else -d
            tip = m0 + d * ((tip - m0) @ d); base = m0 + d * ((base - m0) @ d)
        ax = d; nx = np.array([-ax[1], ax[0]])
        t0 = 0                      # slide the tip out to the island edge
        while is_in(tip - ax * (t0 + 1)):
            t0 += 1
        tip = tip - ax * t0
        L = np.linalg.norm(base - tip)
        ts = np.arange(0, L, 0.5)
        prof = []
        for t in ts:
            e1, e2 = edges_at(tip + ax * t, nx)
            half = np.linalg.norm(e1 - e2) / 2; mid = (e1 + e2) / 2
            v = bil(off, mid[None] + nx[None] * np.linspace(-0.5 * half, 0.5 * half, 15)[:, None])
            prof.append(np.nanmean(v) if half > 3 else np.nan)
        prof = np.array(prof)
        ps = np.convolve(np.nan_to_num(prof, nan=np.nanmean(prof)), np.ones(9) / 9, "same")
        mins = [i for i in range(10, len(ps) - 10) if ps[i] == ps[i - 10:i + 11].min() and ps[i] < 0]
        cs = []
        for i in mins:
            e1, e2 = edges_at(tip + ax * ts[i], nx)
            c = (e1 + e2) / 2
            cs.append({"depth_mm": float(ps[i]), "from_tip_cm": dist3(tip, c), "c": c.tolist(),
                       "e_pos": e1.tolist(), "e_neg": e2.tolist()})
        # minima within 1 cm of the tip are pad texture, not creases
        cs = [c for c in cs if c["from_tip_cm"] > 1.0]
        want = 2 if name == "thumb" else 3
        if len(cs) < want:
            sys.exit(f"{name}: found {len(cs)} creases, expected {want}")
        if len(cs) > want:   # keep the deepest ones, in tip-to-base order
            cs = sorted(sorted(cs, key=lambda c: c["depth_mm"])[:want], key=lambda c: c["from_tip_cm"])
        res[name] = {"tip": tip.tolist(), "axis": ax.tolist(), "creases": cs}
        print(f"{name:6s} creases from tip (cm):", [round(c["from_tip_cm"], 2) for c in cs])
    json.dump(res, open(os.path.join(out, "fingers.json"), "w"), indent=1)
    return res


# ---------------------------------------------------------------- crease lines
def densify(p, step=1.5):
    p = np.asarray(p, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    t = np.arange(0, s[-1] + 1e-9, step)
    return np.stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])], 1)


def creases(out, fing):
    raw = np.load(os.path.join(out, "sculpt.npy"))
    inside = ~np.isnan(raw)
    j = ndi.distance_transform_edt(~inside, return_distances=False, return_indices=True)
    o = ndi.gaussian_filter(np.nan_to_num(raw)[j[0], j[1]], 1.5)

    def snap(p, dirs, reach=7):
        moved = p.copy()
        ws = np.arange(-reach, reach + 0.01, 0.5)
        for i, (q, d) in enumerate(zip(p, dirs)):
            cand = q[None] + d[None] * ws[:, None]
            v = ndi.map_coordinates(o, [cand[:, 1], cand[:, 0]], order=1) + 0.002 * np.abs(ws)
            moved[i] = cand[np.argmin(v)]
        sm = moved.copy()
        for i in range(len(moved)):
            sm[i] = moved[max(0, i - 4):i + 5].mean(0)
        sm[0] = (moved[0] + sm[0]) / 2; sm[-1] = (moved[-1] + sm[-1]) / 2
        return sm

    def normals(p):
        t = np.gradient(p, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
        return np.stack([-t[:, 1], t[:, 0]], 1)

    def finger_line(cc, e1, e2, ax, reach=8):
        """One flexion crease across a finger. At every station across the finger the groove
        floor along the finger axis, then one parabola through those floors: deep stations
        count for more and stations off the parabola are dropped, so the line cannot jump to a
        stray dip (snapping each station on its own left jags, mostly at the root creases, whose
        grooves fade out towards the webs and the neighbouring web folds are deeper). The line
        is then cut back to the stretch that has a groove at all (15 % of its depth) plus an
        eighth of the width at either end, where the baked depth profile tapers to nothing: a
        root crease no longer runs on over the web bulge next to it."""
        p = densify([cc + (e1 - cc) * 0.95, cc, cc + (e2 - cc) * 0.95])
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        s = (s - s[-1] / 2) / (s[-1] / 2)                       # -1..1 across the finger
        ws = np.arange(-reach, reach + 0.01, 0.5)
        off = np.empty(len(p)); val = np.empty(len(p))
        for i, q in enumerate(p):
            cand = q[None] + ax[None] * ws[:, None]
            v = ndi.map_coordinates(o, [cand[:, 1], cand[:, 0]], order=1) + 0.002 * np.abs(ws)
            k = int(np.argmin(v)); off[i] = ws[k]; val[i] = v[k]
        deep = np.clip(-val, 0, None) + 1e-3
        w = deep.copy()
        A = np.stack([np.ones_like(s), s, s * s], 1)
        for _ in range(5):
            coef = np.linalg.lstsq(A * w[:, None], off * w, rcond=None)[0]
            fit = np.clip(A @ coef, -reach, reach)
            w = deep / (1 + ((off - fit) / 1.5) ** 2)
        line = p + ax[None] * fit[:, None]
        depth = -ndi.map_coordinates(o, [line[:, 1], line[:, 0]], order=1)
        n = len(line)
        has = depth > 0.15 * np.percentile(depth, 90)
        i0 = i1 = int(np.argmax(np.where(np.abs(s) < 0.5, depth, -np.inf)))
        while i0 > 0 and has[i0 - 1]:
            i0 -= 1
        while i1 < n - 1 and has[i1 + 1]:
            i1 += 1
        taper = max(2, n // 8)
        i0 = max(0, min(i0, n // 4) - taper); i1 = min(n - 1, max(i1, n - 1 - n // 4) + taper)
        return line[i0:i1 + 1], (i1 - i0 + 1) / n

    coarse = json.load(open(os.path.join(DATA, "palm_creases_coarse.json")))
    lines = []
    for L in coarse["lines"]:
        p = densify(L["pts"])
        lines.append({"name": L["name"], "radius_mm": L["radius_mm"], "pts": snap(p, normals(p)).round(2).tolist()})
    fr = coarse["finger_radius_mm"]
    for fname, f in fing.items():
        ax = np.array(f["axis"])
        kinds = ["ip", "base"] if fname == "thumb" else ["distal", "middle", "base"]
        for kind, c in zip(kinds, f["creases"]):
            r = fr[f"thumb_{kind}"] if fname == "thumb" else fr[kind]
            p, kept = finger_line(np.array(c["c"]), np.array(c["e_pos"]), np.array(c["e_neg"]), ax)
            if kept < 0.999:
                print(f"{fname}_{kind}: groove over {kept:.0%} of the finger width")
            # Finger-joint creases only (the palm lines above keep their own radius and full
            # depth). They were reading as wide, deep cuts on the phalanges.
            lines.append({"name": f"{fname}_{kind}", "radius_mm": round(r * 0.55, 3),
                          "depth_scale": 0.42, "pts": p.round(2).tolist()})
    json.dump(lines, open(os.path.join(out, "creases.json"), "w"))
    vis = Image.open(os.path.join(out, "sculpt.png")).convert("RGB"); dr = ImageDraw.Draw(vis)
    for L in lines:
        dr.line([tuple(q) for q in L["pts"]], fill=(255, 40, 40), width=1)
    vis.crop((950, 850, 2000, 2000)).save(os.path.join(out, "creases_check.png"))
    print(len(lines), "crease lines")


# ---------------------------------------------------------------- fingertip fronts
def extend_tips(tile, out, fing):
    """Unfold the dorsum next to each fingertip into palm UV space: every dorsum vertex within
    TIP_EXT_MM (surface distance) of the seam goes to its nearest seam vertex's palm UV plus
    that distance along the island's outward normal. Only the outer part of each distal
    segment gets it (ramping in from 30 % to 70 % of the DIP-to-tip span), so the finger sides
    and the palm keep the model's own seam."""
    puv, pxyz, pvid = palm_island(tile)
    duv, dxyz, dvid = island(tile, "dorsum")
    seam = np.intersect1d(np.unique(pvid), np.unique(dvid))
    px_of = {}
    for q, v in zip(puv.reshape(-1, 2), pvid.ravel()):
        px_of[v] = np.array([q[0] * N - 0.5, (1 - q[1]) * N - 0.5])
    mask = np.array(Image.open(os.path.join(out, "mask.png"))) > 0
    inside = ndi.distance_transform_edt(mask)
    gy, gx = np.gradient(ndi.gaussian_filter(inside, 1.5))
    xyz2 = np.load(os.path.join(out, "xyz.npy"))

    def mm_per_px(p):
        x, y = int(round(p[0])), int(round(p[1]))
        a = xyz2[max(y - 3, 0):y + 4, max(x - 3, 0):x + 4]
        g1 = np.nanmean(np.linalg.norm(np.diff(a, axis=1), axis=-1)); g2 = np.nanmean(np.linalg.norm(np.diff(a, axis=0), axis=-1))
        return float(np.nanmean([g1, g2])) * 1e3

    weight, normal, scale = {}, {}, {}
    for v in seam:
        p = px_of[v]
        w = 0.0
        for f in fing.values():
            c, tip = np.array(f["creases"][0]["c"]), np.array(f["tip"])
            span = tip - c; L2 = span @ span
            t = (p - c) @ span / L2
            lateral = abs(span[0] * (p - c)[1] - span[1] * (p - c)[0]) / np.sqrt(L2)
            if -0.2 < t < 1.6 and lateral < 0.9 * np.sqrt(L2):
                u = np.clip((t - 0.3) / 0.4, 0, 1)
                w = max(w, u * u * (3 - 2 * u))
        if w <= 0:
            continue
        n = -np.array([bil(gx, p)[0], bil(gy, p)[0]])
        if np.linalg.norm(n) < 1e-6:
            continue
        weight[v] = w; normal[v] = n / np.linalg.norm(n); scale[v] = mm_per_px(p)
    # surface distance over the dorsum from the weighted seam vertices, remembering the source
    pos, adj = {}, {}
    for f, q in zip(dvid, dxyz):
        for k in range(4):
            pos[f[k]] = q[k]
    for f in dvid:
        for k in range(4):
            a, b = f[k], f[(k + 1) % 4]
            w = float(np.linalg.norm(pos[a] - pos[b])) * 1e3
            adj.setdefault(a, []).append((b, w)); adj.setdefault(b, []).append((a, w))
    dist = {v: 0.0 for v in weight}; src = {v: v for v in weight}
    heap = [(0.0, v) for v in weight]
    while heap:
        dv, v = heapq.heappop(heap)
        if dv > dist.get(v, 1e9) or dv > TIP_EXT_MM:
            continue
        for u, w in adj.get(v, []):
            if dv + w < dist.get(u, 1e9):
                dist[u] = dv + w; src[u] = src[v]; heapq.heappush(heap, (dv + w, u))
    vpx = {}
    for v, dv in dist.items():
        s0 = src[v]
        if dv <= TIP_EXT_MM * weight[s0]:
            vpx[v] = px_of[s0] + normal[s0] * dv / scale[s0]
    keep = np.array([all(v in vpx for v in f) for f in dvid])
    vuv = np.array([[[(vpx[v][0] + 0.5) / N, 1 - (vpx[v][1] + 0.5) / N] for v in f] for f in dvid[keep]]).reshape(-1, 4, 2)
    np.savez(os.path.join(out, "tip_ext.npz"), uv=duv[keep], vuv=vuv, xyz=dxyz[keep], vid=dvid[keep])
    area = sum(0.5 * np.linalg.norm(np.cross(q[2] - q[0], q[3] - q[1])) for q in dxyz[keep]) * 1e6
    print(f"fingertip fronts: {keep.sum()} dorsum quads, {area:.0f} mm2 added")


if __name__ == "__main__":
    tile = int(sys.argv[1])
    out = tile_dir(tile)
    if "--creases-only" in sys.argv:     # redo creases.json from the rasters and fingers.json already there
        creases(out, json.load(open(os.path.join(out, "fingers.json"))))
        sys.exit(0)
    ensure_islands()
    ext = os.path.join(out, "tip_ext.npz")
    if os.path.exists(ext):
        os.remove(ext)
    rasters(tile, out, with_tips=False)          # palm island alone, to find the distal segments
    extend_tips(tile, out, fingers(out))
    rasters(tile, out)                           # palm island plus the unfolded fingertip fronts
    creases(out, fingers(out))
