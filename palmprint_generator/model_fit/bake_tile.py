"""Bake a generator height map onto a hand tile's palm island: landmark thin-plate warp,
then the model's creases cut in with the depth profile of palm.cpp.
usage: python bake_tile.py <tile> <gen_height.png> <gen_geo.json> <tile_px> <out.png>
The generator output must be a right palm seen from outside (-right) made with -no-creases;
both hand tiles take that orientation (1023's UVs are mirrored like its geometry).
Writes the 16 bit tile (32768 = flat everywhere off the palm island) and, next to it,
<out>_map2048.npy (generator px for every 2048 px, for spacing.py)."""
import json
import os
import sys
import time

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.interpolate import PchipInterpolator

from common import FINGERS, N, WRIST_CORNERS, palm_island, tile_dir, tip_extension
from raster import raster_points

# palm.cpp: kCreaseDepth, kCrossReach, kCrossPoints, kAlongPoints
K_DEPTH, K_REACH = 1.6, 2.5
CROSS = np.array([[0, .93], [.529, .767], [.978, .562], [1.687, .288], [2.5, .095]])
ALONG = np.array([[0, 0], [.497, .6], [1, 0]])
cross_f = PchipInterpolator(CROSS[:, 0], CROSS[:, 1]); along_f = PchipInterpolator(ALONG[:, 0], ALONG[:, 1])
# "free_webs": finger-root crease ends pinned, outline into the four webs left free; the little
#   finger's ulnar root end is an outline anchor where its crease, carried on, leaves the hand
#   (pinned inside, it fought the outline and the fit residual there was 4.7 mm). The thumb's
#   base ends stay outline anchors at the nearest outline point: carrying the radial one out to
#   the outline stretched the thenar (within +-20% fell from 94% to 52%) (default);
# "pins_v1": the 2026-10-26 version: every finger-root end pinned inside, thumb base ends as
#   outline anchors at the nearest outline point;
# "old": the first version, whose root segments came out ~1.1-1.5x coarse
ROOT_MODE = os.environ.get("PALM_ROOT", "free_webs")
# points pinned below each finger root along its axis, cm along the surface ("" turns them off).
# 0.8 gave the best palm overall; adding 1.6 evened out the distal palm (median 1.12 -> 1.0)
# but the left hypothenar fell from 92 % to 61 % within +-20 %.
BELOW_ROOT = [float(v) for v in os.environ.get("PALM_BELOW", "0.8").split(",") if v]


# ---------------------------------------------------------------- outline helpers
def trace(mask):
    """ordered outer boundary of the blob (Moore neighbour tracing), as (x, y)."""
    H, W = mask.shape
    ys, xs = np.nonzero(mask)
    i = np.argmin(ys * W + xs); start = (ys[i], xs[i])
    nb = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]
    out = [start]; cur = start; d = 6
    while True:
        for k in range(8):
            dd = (d + k) % 8
            y, x = cur[0] + nb[dd][0], cur[1] + nb[dd][1]
            if 0 <= y < H and 0 <= x < W and mask[y, x]:
                cur = (y, x); d = (dd + 5) % 8
                break
        if cur == start or len(out) > 200000:
            break
        out.append(cur)
    return np.array([(x, y) for y, x in out], float)


def resample(poly, n):
    P = np.vstack([poly, poly[:1]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    t = np.linspace(0, s[-1], n, endpoint=False)
    return np.stack([np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])], 1)


def area(p):
    return 0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])


def arc(n, i, j):
    return [(i + k) % n for k in range(((j - i) % n) + 1)]


def side(c, tipdir, e):
    return np.sign(tipdir[0] * (e[1] - c[1]) - tipdir[1] * (e[0] - c[0]))


def ray_hit(outline, c, e):
    """Index of the outline point where the line from c through e first leaves the hand beyond
    e's half way mark: the outline at the level of a root crease whose end the generator draws
    inside the hand (the palm bulges past the little finger and the thumb base there)."""
    u = e - c; L = np.linalg.norm(u); u = u / L
    rel = outline - c
    t = rel @ u; d = np.abs(rel[:, 0] * u[1] - rel[:, 1] * u[0])
    step = np.median(np.linalg.norm(np.diff(outline, axis=0), axis=1))
    ok = (t > 0.5 * L) & (d < 1.5 * step)
    if not ok.any():
        return int(np.argmin(np.linalg.norm(outline - e, axis=1)))
    return int(np.nonzero(ok)[0][np.argmin(t[ok])])


# ---------------------------------------------------------------- correspondences
def correspondences(tile, geo):
    """(model 2048-px points, generator px points) for the warp model -> generator."""
    td = tile_dir(tile)
    model = json.load(open(os.path.join(td, "fingers.json")))
    xyz = np.load(os.path.join(td, "xyz.npy"))
    M = resample(trace(np.array(Image.open(os.path.join(td, "mask.png"))) > 0), 3000)
    G = resample(np.array(geo["outline"], float), 3000)
    if np.sign(area(M)) != np.sign(area(G)):
        G = G[::-1].copy()
    pairs_m, pairs_g, am, ag = [], [], {}, {}
    gfing = {f["name"]: f for f in geo["fingers"]}
    # the little finger's ulnar root end, the one farther from the ring finger
    outer_of = {"little": "ring"}
    for name in FINGERS:
        mf = model[name]; gf = gfing[name]
        mc = mf["creases"]                               # tip -> base
        gj = gf["joints"][:len(mc)][::-1]                # DIP, PIP, base (thumb: IP, base)
        mtip, gtip = np.array(mf["tip"]), np.array(gf["tip"])
        for k, (c, j) in enumerate(zip(mc, gj)):
            cm, cg = np.array(c["c"]), np.array(j["c"])
            pairs_m.append(cm); pairs_g.append(cg)
            em = {side(cm, mtip - cm, np.array(c[e])): np.array(c[e]) for e in ("e_pos", "e_neg")}
            eg = {side(cg, gtip - cg, np.array(j[e])): np.array(j[e]) for e in ("a", "b")}
            root = k == len(mc) - 1
            if not root or name == "thumb":
                for s in (1, -1):
                    am[f"{name}{k}{s:+d}"] = em[s]; ag[f"{name}{k}{s:+d}"] = eg[s]
            elif ROOT_MODE != "old":
                # Root crease ends: on the model they are on the island edge; on the generator
                # the webs are filled in above them (and the index's radial one lies past the
                # thumb web on the outline), so they are pinned as interior points, not anchors.
                outer = None
                if ROOT_MODE == "free_webs" and name in outer_of:
                    # Except the little finger's ulnar end. The generator's palm bulges 6 mm past
                    # it, and the outline on both sides is matched point by point, so a point
                    # pinned inside fought those outline points (4.7 mm, the worst residual).
                    # It is an outline anchor where the crease line, carried on, leaves the hand.
                    ref_m = np.array(model[outer_of[name]]["creases"][-1]["c"])
                    outer = max((1, -1), key=lambda s: np.linalg.norm(em[s] - ref_m))
                for s in (1, -1):
                    if s == outer:
                        am[f"{name}{k}{s:+d}"] = em[s]; ag[f"{name}{k}{s:+d}"] = G[ray_hit(G, cg, eg[s])]
                    else:
                        pairs_m.append(em[s]); pairs_g.append(eg[s])
        am[f"tip_{name}"] = mtip; ag[f"tip_{name}"] = gtip
        if name != "thumb" and BELOW_ROOT:
            # below the root crease the palm has no landmark: walk the model axis until the
            # surface distance is d, and step d (physical) down the generator's axis
            cm, cg = np.array(mc[-1]["c"]), np.array(gj[-1]["c"])
            ax_m = np.array(mf["axis"]); ax_g = (cg - gtip) / np.linalg.norm(cg - gtip)
            path = cm[None] + ax_m[None] * np.arange(0, 200, 0.5)[:, None]
            P = np.array([xyz[int(round(y)), int(round(x))] for x, y in path])
            ok = ~np.isnan(P).any(1)
            dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[ok], axis=0), axis=1))] * 100
            for d in BELOW_ROOT:
                if dist[-1] > d:
                    pairs_m.append(path[ok][np.searchsorted(dist, d)]); pairs_g.append(cg + ax_g * d * geo["px_per_cm"])
        pairs_m.append((mtip + np.array(mc[0]["c"])) / 2); pairs_g.append((gtip + np.array(gj[0]["c"])) / 2)
    am["wrist_ulnar"], am["wrist_radial"] = np.array(WRIST_CORNERS[0]), np.array(WRIST_CORNERS[1])
    ag["wrist_ulnar"] = G[np.argmax(G[:, 1] - G[:, 0])]; ag["wrist_radial"] = G[np.argmax(G[:, 1] + 0.6 * G[:, 0])]
    im = {k: int(np.argmin(np.linalg.norm(M - p, axis=1))) for k, p in am.items()}
    ig = {k: int(np.argmin(np.linalg.norm(G - p, axis=1))) for k, p in ag.items()}
    # the web between two fingers lies on the outline between their middle creases (the thumb's
    # base crease, which is its second one), the lowest crease that is an anchor on both sides
    for a, b in (("thumb", "index"), ("index", "middle"), ("middle", "ring"), ("ring", "little")):
        for out, idx in ((M, im), (G, ig)):
            ka = [k for k in idx if k.startswith(a) and k[len(a):len(a) + 1] == "1"]
            kb = [k for k in idx if k.startswith(b) and k[len(b):len(b) + 1] == "1"]
            best = None
            for p in ka:
                for q in kb:
                    i, j = idx[p], idx[q]
                    r = arc(len(out), i, j) if (j - i) % len(out) < len(out) / 2 else arc(len(out), j, i)
                    if best is None or len(r) < len(best):
                        best = r
            idx[f"valley_{a}"] = best[int(np.argmin(np.linalg.norm(out[best] - out.mean(0), axis=1)))]
    keys = sorted(im, key=lambda k: im[k]); kg = sorted(ig, key=lambda k: ig[k])
    r = kg.index(keys[0]); kg = kg[r:] + kg[:r]
    if keys != kg:
        sys.exit(f"anchor order differs:\n model {keys}\n gen   {kg}")
    def skip_arc(a, b):
        ends = (a, b)
        if any(k.startswith("valley_") and k != "valley_thumb" for k in ends):
            return True
        return "valley_thumb" in ends

    src, dst = [], []
    for a, b in zip(keys, keys[1:] + keys[:1]):
        # The outline from the middle crease down into a web is not matched point by point:
        # the generator's filled-in web would stretch the root segment along the finger.
        if ROOT_MODE != "old" and skip_arc(a, b):
            continue
        sm, sg = arc(len(M), im[a], im[b]), arc(len(G), ig[a], ig[b])
        n = max(2, len(sm) // 6)
        for t in np.linspace(0, 1, n, endpoint=False):
            src.append(M[sm[int(round(t * (len(sm) - 1)))]]); dst.append(G[sg[int(round(t * (len(sg) - 1)))]])
    return np.array(src + pairs_m), np.array(dst + pairs_g)


class TPS:
    def __init__(self, src, dst, reg=1e-3):
        self.src = src; n = len(src)
        K = self.U(((src[:, None] - src[None]) ** 2).sum(-1))
        P = np.c_[np.ones(n), src]
        A = np.zeros((n + 3, n + 3)); A[:n, :n] = K + reg * np.eye(n) * K.std(); A[:n, n:] = P; A[n:, :n] = P.T
        self.coef = np.linalg.solve(A, np.r_[dst, np.zeros((3, 2))])

    @staticmethod
    def U(r2):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.nan_to_num(0.5 * r2 * np.log(r2))

    def __call__(self, p):
        n = len(self.src); out = np.empty((len(p), 2))
        for s in range(0, len(p), 20000):
            q = p[s:s + 20000]
            out[s:s + 20000] = self.U(((q[:, None] - self.src[None]) ** 2).sum(-1)) @ self.coef[:n] + np.c_[np.ones(len(q)), q] @ self.coef[n:]
        return out


def main():
    tile, hpath, gpath, T, opath = int(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
    t0 = time.time()
    td = tile_dir(tile)
    geo = json.load(open(gpath))
    src, dst = correspondences(tile, geo)
    tps = TPS(src, dst)
    res = np.linalg.norm(tps(src) - dst, axis=1)
    print(f"{len(src)} control points; fit residual (generator px) median {np.median(res):.2f}, max {res.max():.2f}")

    # warp on a coarse grid (TPS is smooth at this scale), bilinear in between
    C = 4096
    mask_c = ndi.binary_dilation(np.array(Image.open(os.path.join(td, "mask.png")).resize((C, C), Image.NEAREST)) > 0, iterations=3)
    cy, cx = np.nonzero(mask_c)
    g = tps(np.c_[(cx + 0.5) * N / C - 0.5, (cy + 0.5) * N / C - 0.5])
    gmap = np.full((2, C, C), np.nan, np.float32); gmap[0, cy, cx] = g[:, 0]; gmap[1, cy, cx] = g[:, 1]
    np.save(opath.replace(".png", "_map2048.npy"), gmap[:, ::C // N, ::C // N] if C >= N else gmap)
    gxx, gxy = np.gradient(gmap[0], axis=1), np.gradient(gmap[0], axis=0)
    gyx, gyy = np.gradient(gmap[1], axis=1), np.gradient(gmap[1], axis=0)
    det = (gxx * gyy - gxy * gyx)[ndi.binary_erosion(mask_c, iterations=2)]
    det = det[~np.isnan(det)]
    print(f"coarse warp {len(cx)} px in {time.time()-t0:.0f}s; folded (det <= 0) {np.mean(det <= 0):.5f}")

    # island mask at T from the quads
    uv, xyz, vid = palm_island(tile)
    mimg = Image.new("L", (T, T), 0); dr = ImageDraw.Draw(mimg)
    for q in uv:
        dr.polygon([(x * T - 0.5, (1 - y) * T - 0.5) for x, y in q], fill=255)
    mask = np.array(mimg) > 0; del mimg

    h = (np.array(Image.open(hpath)).astype(np.float32) - 32768.0) / np.float32(32767.5)
    H, W = h.shape

    # crease segments in tile px with radius and position along the crease
    xyz2 = np.load(os.path.join(td, "xyz.npy"))
    f = T / N

    def mm_per_px(p):
        x, y = int(round(p[0])), int(round(p[1]))
        a = xyz2[y - 2:y + 3, x - 2:x + 3]
        gx = np.nanmean(np.linalg.norm(np.diff(a, axis=1), axis=-1)); gy = np.nanmean(np.linalg.norm(np.diff(a, axis=0), axis=-1))
        return float(np.nanmean([gx, gy])) * 1e3

    segs = []   # ax, ay, bx, by, ra, rb, ta, tb, depth scale
    for L in json.load(open(os.path.join(td, "creases.json"))):
        p2 = np.array(L["pts"], float)
        s_mm = np.array([mm_per_px(q) for q in p2]); s_mm = np.where(np.isnan(s_mm), np.nanmedian(s_mm), s_mm)
        p = (p2 + 0.5) * f - 0.5
        arc_mm = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p2, axis=0), axis=1) * s_mm[1:])]
        rad = L["radius_mm"] / (s_mm / f) * (1 + 0.22 * np.sin(arc_mm * 0.27 + len(L["name"])))
        tt = arc_mm / max(arc_mm[-1], 1e-6)
        ds = float(L.get("depth_scale", 1.0))
        for i in range(len(p) - 1):
            segs.append((p[i, 0], p[i, 1], p[i + 1, 0], p[i + 1, 1], max(rad[i], 1), max(rad[i + 1], 1), tt[i], tt[i + 1], ds))
    segs = np.array(segs)
    seg_y0 = np.minimum(segs[:, 1], segs[:, 3]) - np.maximum(segs[:, 4], segs[:, 5]) * K_REACH - 2
    seg_y1 = np.maximum(segs[:, 1], segs[:, 3]) + np.maximum(segs[:, 4], segs[:, 5]) * K_REACH + 2

    gx_c, gy_c = np.nan_to_num(gmap[0]), np.nan_to_num(gmap[1])

    def sample(qx, qy):
        """generator relief at palm-UV points (2048-tile px): coarse warp, then bilinear."""
        u = (qx + 0.5) * C / N - 0.5; v = (qy + 0.5) * C / N - 0.5
        gx = ndi.map_coordinates(gx_c, [v, u], order=1); gy = ndi.map_coordinates(gy_c, [v, u], order=1)
        ix = np.floor(gx).astype(int); iy = np.floor(gy).astype(int); fx = (gx - ix).astype(np.float32); fy = (gy - iy).astype(np.float32)
        ok = (ix >= 0) & (iy >= 0) & (ix < W - 1) & (iy < H - 1)
        ix = np.clip(ix, 0, W - 2); iy = np.clip(iy, 0, H - 2)
        r = h[iy, ix] * (1 - fx) * (1 - fy) + h[iy, ix + 1] * fx * (1 - fy) + h[iy + 1, ix] * (1 - fx) * fy + h[iy + 1, ix + 1] * fx * fy
        r[~ok] = 0
        return r

    out = np.full((T, T), 32768, np.uint16)
    B = 512
    rows = np.nonzero(mask.any(1))[0]
    vmin, vmax, depth_max = 0.0, 0.0, 0.0
    for y0 in range(rows.min(), rows.max() + 1, B):
        y1 = min(y0 + B, T)
        mb = mask[y0:y1]
        if not mb.any():
            continue
        cols = np.nonzero(mb.any(0))[0]; x0, x1 = cols.min(), cols.max() + 1
        mb = mb[:, x0:x1]
        ys, xs = np.nonzero(mb); ys += y0; xs += x0
        ridge = sample((xs + 0.5) * N / T - 0.5, (ys + 0.5) * N / T - 0.5)
        # crease depth for this band
        nu = np.full(mb.shape, 1e9, np.float32); nt = np.zeros(mb.shape, np.float32); nd = np.ones(mb.shape, np.float32)
        for ax_, ay_, bx_, by_, ra, rb, ta, tb, ds in segs[(seg_y1 >= y0) & (seg_y0 < y1)]:
            vx, vy = bx_ - ax_, by_ - ay_; vv = max(vx * vx + vy * vy, 1e-9)
            reach = int(np.ceil(max(ra, rb) * K_REACH)) + 1
            xa, xb = max(int(np.floor(min(ax_, bx_))) - reach, x0), min(int(np.ceil(max(ax_, bx_))) + reach, x1 - 1)
            ya, yb = max(int(np.floor(min(ay_, by_))) - reach, y0), min(int(np.ceil(max(ay_, by_))) + reach, y1 - 1)
            if xa > xb or ya > yb:
                continue
            X, Y = np.meshgrid(np.arange(xa, xb + 1, dtype=np.float32), np.arange(ya, yb + 1, dtype=np.float32))
            s = np.clip(((X - ax_) * vx + (Y - ay_) * vy) / vv, 0, 1)
            d = np.hypot(X - (ax_ + vx * s), Y - (ay_ + vy * s)) / (ra + (rb - ra) * s)
            su = nu[ya - y0:yb - y0 + 1, xa - x0:xb - x0 + 1]; st = nt[ya - y0:yb - y0 + 1, xa - x0:xb - x0 + 1]
            sd = nd[ya - y0:yb - y0 + 1, xa - x0:xb - x0 + 1]
            m = d < su
            su[m] = d[m]; st[m] = (ta + (tb - ta) * s)[m]; sd[m] = ds
        uu = nu[ys - y0, xs - x0]; tt = nt[ys - y0, xs - x0]; dd = nd[ys - y0, xs - x0]
        groove = np.zeros(len(ys), np.float32)
        sel = uu < K_REACH
        groove[sel] = dd[sel] * K_DEPTH * cross_f(uu[sel]) * along_f(np.clip(tt[sel], 0, 1))
        val = ridge * (1 - np.minimum(groove, 1)) - groove
        out[ys, xs] = np.clip(np.round(32767.5 + val * 32767.5), 0, 65535).astype(np.uint16)
        vmin, vmax, depth_max = min(vmin, float(val.min())), max(vmax, float(val.max())), max(depth_max, float(groove.max()))
    # fingertip fronts on the dorsum island: real UV positions, palm-UV (unfolded) coordinates
    ext = tip_extension(tile)
    if ext is not None and len(ext["uv"]):
        vpx = np.stack([ext["vuv"][..., 0] * N - 0.5, (1 - ext["vuv"][..., 1]) * N - 0.5], -1)
        ys, xs, q = raster_points(ext["uv"], vpx, T)
        free = out[ys, xs] == 32768
        val = sample(q[:, 0], q[:, 1])
        out[ys[free], xs[free]] = np.clip(np.round(32767.5 + val[free] * 32767.5), 0, 65535).astype(np.uint16)
        print(f"fingertip fronts: {free.sum()} px on the dorsum island")
    Image.fromarray(out).save(opath)
    print(f"relief {vmin:.3f}..{vmax:.3f}, deepest crease {depth_max:.3f}; wrote {opath} in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
