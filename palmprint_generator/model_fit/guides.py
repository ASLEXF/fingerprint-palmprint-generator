"""Project a tile's crease lines into a generator image, for palmprint -guides.
usage: python guides.py <tile> <geo.json> <out.json>
geo.json is -dump-geometry of this tile's seed and -finger-fit, at any dpi. The lines come out
in that image's pixels (already mirrored, since the geo was made with -right)."""
import json
import os
import sys

import numpy as np

from bake_tile import TPS, correspondences
from common import tile_dir

tile, gpath, opath = int(sys.argv[1]), sys.argv[2], sys.argv[3]
geo = json.load(open(gpath))
src, dst = correspondences(tile, geo)
tps = TPS(src, dst)
ppc = geo["px_per_cm"]
lines = []
for L in json.load(open(os.path.join(tile_dir(tile), "creases.json"))):
    p = tps(np.array(L["pts"], float))
    keep = [0]
    for i in range(1, len(p)):
        if np.linalg.norm(p[i] - p[keep[-1]]) >= 0.08 * ppc:
            keep.append(i)
    if keep[-1] != len(p) - 1:
        keep.append(len(p) - 1)
    # The pull fades over about four crease radii, so a ridge that already runs near the
    # crease turns onto it before the groove; the 45 degree gate is applied by the generator.
    reach = float(np.clip(4 * L["radius_mm"] / 10.0, 0.12, 0.30))
    lines.append({"pts": np.round(p[keep], 2).tolist(), "reach_cm": round(reach, 3), "strength": 1})
json.dump({"px_per_cm": ppc, "width": geo["width"], "right": 1 if geo.get("right") else 0, "lines": lines},
          open(opath, "w"))
print(f"{len(lines)} lines, {sum(len(L['pts']) for L in lines)} points -> {opath}")
