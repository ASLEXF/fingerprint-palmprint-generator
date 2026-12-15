"""Run in Blender (background): export the hand tiles' quads and the sculpted crease relief.
    blender -b --factory-startup --python blender_dump.py
Writes WORK/hand.npz (per hand tile: uv, xyz, vertex ids, face normals of every quad) and
WORK/sculpt.npz (per hand vertex: offset along the normal from a Laplacian-smoothed surface,
metres, negative = groove; 8 iterations keeps the creases, 40 also the broad folds)."""
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import FBX, OBJECT, WORK, HAND_TILES  # noqa: E402

os.makedirs(WORK, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=FBX)
me = bpy.data.objects[OBJECT].data
nl, nf, nv, ne = len(me.loops), len(me.polygons), len(me.vertices), len(me.edges)
uv = np.empty(nl * 2); me.uv_layers[0].data.foreach_get("uv", uv); uv = uv.reshape(-1, 2)
lv = np.empty(nl, int); me.loops.foreach_get("vertex_index", lv)
ls = np.empty(nf, int); me.polygons.foreach_get("loop_start", ls)
lt = np.empty(nf, int); me.polygons.foreach_get("loop_total", lt)
co = np.empty(nv * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
vn = np.empty(nv * 3); me.vertices.foreach_get("normal", vn); vn = vn.reshape(-1, 3)
fn = np.empty(nf * 3); me.polygons.foreach_get("normal", fn); fn = fn.reshape(-1, 3)
ev = np.empty(ne * 2, int); me.edges.foreach_get("vertices", ev); ev = ev.reshape(-1, 2)

fuv = uv[ls]
tile = 1001 + np.floor(fuv[:, 0]).astype(int) + 10 * np.floor(fuv[:, 1]).astype(int)
out = {}
for t in HAND_TILES:
    f = np.where(tile == t)[0]
    assert (lt[f] == 4).all(), "hand tiles are expected to be all quads"
    idx = ls[f][:, None] + np.arange(4)[None, :]
    out[f"uv{t}"] = uv[idx]; out[f"xyz{t}"] = co[lv[idx]]; out[f"n{t}"] = fn[f]; out[f"vid{t}"] = lv[idx]
np.savez(os.path.join(WORK, "hand.npz"), **out)

hv = np.unique(np.concatenate([out[f"vid{t}"].ravel() for t in HAND_TILES]))
mask = np.zeros(nv, bool); mask[hv] = True
e = ev[mask[ev[:, 0]] | mask[ev[:, 1]]]
deg = np.bincount(e.ravel(), minlength=nv).astype(float)
res = {"hv": hv}
for iters in (8, 40):
    p = co.copy()
    for _ in range(iters):
        s = np.zeros_like(p)
        np.add.at(s, e[:, 0], p[e[:, 1]]); np.add.at(s, e[:, 1], p[e[:, 0]])
        nz = deg > 0
        avg = p.copy(); avg[nz] = s[nz] / deg[nz, None]
        p = np.where(mask[:, None], p + 0.5 * (avg - p), p)
    res[f"off{iters}"] = ((co - p) * vn).sum(1)[hv]
np.savez(os.path.join(WORK, "sculpt.npz"), **res)
print("blender_dump: wrote", WORK)
