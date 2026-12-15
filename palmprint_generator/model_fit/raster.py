"""Barycentric rasteriser for per-corner values over UV quads (numpy only)."""
import numpy as np


def raster_points(uv, val, N):
    """Like raster(), for a few quads on a large tile: returns (ys, xs, values) of the covered
    pixels instead of a full image."""
    P = np.stack([uv[..., 0] * N - 0.5, (1 - uv[..., 1]) * N - 0.5], -1)
    out_y, out_x, out_v = [], [], []
    for tri in ((0, 1, 2), (0, 2, 3)):
        for f in range(len(P)):
            a, b, c = (P[f, i] for i in tri)
            va, vb, vc = (val[f, i] for i in tri)
            x0, x1 = int(np.floor(min(a[0], b[0], c[0]))), int(np.ceil(max(a[0], b[0], c[0])))
            y0, y1 = int(np.floor(min(a[1], b[1], c[1]))), int(np.ceil(max(a[1], b[1], c[1])))
            X, Y = np.meshgrid(np.arange(max(x0, 0), min(x1, N - 1) + 1), np.arange(max(y0, 0), min(y1, N - 1) + 1))
            v0 = b - a; v1 = c - a
            den = v0[0] * v1[1] - v1[0] * v0[1]
            if abs(den) < 1e-12 or not X.size:
                continue
            dx = X - a[0]; dy = Y - a[1]
            l1 = (dx * v1[1] - v1[0] * dy) / den; l2 = (v0[0] * dy - dx * v0[1]) / den; l0 = 1 - l1 - l2
            m = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6)
            if m.any():
                out_y.append(Y[m]); out_x.append(X[m])
                out_v.append(l0[m, None] * va + l1[m, None] * vb + l2[m, None] * vc)
    if not out_y:
        return np.zeros(0, int), np.zeros(0, int), np.zeros((0, val.shape[2]))
    ys, xs, vs = np.concatenate(out_y), np.concatenate(out_x), np.concatenate(out_v)
    # pixels on a shared edge come twice; keep one
    _, first = np.unique(ys.astype(np.int64) * N + xs, return_index=True)
    return ys[first], xs[first], vs[first]


def raster(uv, val, N, fill=np.nan):
    """uv: (F,4,2) tile-local uv, val: (F,4,C) values; returns (N,N,C) image, row 0 = v=1."""
    C = val.shape[2]
    img = np.full((N, N, C), fill, np.float32)
    P = np.stack([uv[..., 0] * N - 0.5, (1 - uv[..., 1]) * N - 0.5], -1)  # pixel centres at integers
    for tri in ((0, 1, 2), (0, 2, 3)):
        a, b, c = (P[:, i] for i in tri)
        va, vb, vc = (val[:, i] for i in tri)
        x0 = np.floor(np.minimum(np.minimum(a[:, 0], b[:, 0]), c[:, 0])).astype(int)
        x1 = np.ceil(np.maximum(np.maximum(a[:, 0], b[:, 0]), c[:, 0])).astype(int)
        y0 = np.floor(np.minimum(np.minimum(a[:, 1], b[:, 1]), c[:, 1])).astype(int)
        y1 = np.ceil(np.maximum(np.maximum(a[:, 1], b[:, 1]), c[:, 1])).astype(int)
        for f in range(len(a)):
            xs = np.arange(max(x0[f], 0), min(x1[f], N - 1) + 1)
            ys = np.arange(max(y0[f], 0), min(y1[f], N - 1) + 1)
            if not len(xs) or not len(ys):
                continue
            X, Y = np.meshgrid(xs, ys)
            v0 = b[f] - a[f]; v1 = c[f] - a[f]
            den = v0[0] * v1[1] - v1[0] * v0[1]
            if abs(den) < 1e-12:
                continue
            dx = X - a[f, 0]; dy = Y - a[f, 1]
            l1 = (dx * v1[1] - v1[0] * dy) / den
            l2 = (v0[0] * dy - dx * v0[1]) / den
            l0 = 1 - l1 - l2
            m = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6)
            if not m.any():
                continue
            img[Y[m], X[m]] = (l0[m, None] * va[f] + l1[m, None] * vb[f] + l2[m, None] * vc[f])
    return img
