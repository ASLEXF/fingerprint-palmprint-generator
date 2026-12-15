"""Shared paths and tile helpers for fitting the palm print onto GEO_body_male_realistic.fbx.

The model is one mesh with UDIM UVs; each hand has its own tile (1003 right hand, 1023 left
hand) holding three islands: dorsum, palm and a wrist band. Only the palm island gets the
print. All tile-pixel coordinates below are at 2048 px per tile, row 0 = v 1."""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
FBX = os.environ.get("PALM_FBX", os.path.join(REPO, "GEO_body_male_realistic.fbx"))
OBJECT = "GEO-body_male_realistic"
WORK = os.environ.get("PALM_FIT_WORK", os.path.join(HERE, "work"))
DATA = os.path.join(HERE, "data")
EXE = os.path.join(os.path.dirname(HERE), "deployment", "palmprint.exe")
BLENDER = os.environ.get("BLENDER", r"C:\slx\Steam\steamapps\common\Blender\blender.exe")
N = 2048            # working raster per tile
HAND_TILES = (1003, 1023)
FINGERS = ("thumb", "index", "middle", "ring", "little")

# Rough fingertip and finger-base points on the palm island (same layout in both tiles),
# picked by eye; prepare_tile.py refines them on the island outline and the sculpt.
ROUGH_FINGERS = {
    "thumb": ((1953, 1716), (1640, 1590)),
    "index": ((1760, 1024), (1585, 1345)),
    "middle": ((1472, 885), (1466, 1300)),
    "ring": ((1190, 972), (1315, 1335)),
    "little": ((1005, 1190), (1220, 1425)),
}
# Wrist corners of the palm island (ulnar, radial), where its lower seam meets the sides.
WRIST_CORNERS = ((1185.0, 1940.0), (1457.0, 1957.0))
# The palm island ends at the front of each fingertip; the ridged skin goes on over the tip to
# the nail's free edge, about 4-5 mm past the seam on this model. The dorsum within this
# surface distance of the seam is added (over the outer part of each distal segment only).
TIP_EXT_MM = 4.0


def tile_dir(tile):
    d = os.path.join(WORK, f"t{tile}")
    os.makedirs(d, exist_ok=True)
    return d


def tile_origin(tile):
    k = tile - 1001
    return k % 10, k // 10


def island(tile, which="palm"):
    """(uv local to the tile, xyz, vertex ids) of one island's quads: "palm" (lower right),
    "dorsum" (upper half, with the nails)."""
    d = np.load(os.path.join(WORK, "hand.npz"))
    isl = np.load(os.path.join(WORK, "islands.npz"))
    uv = d[f"uv{tile}"] - np.array(tile_origin(tile), float)
    lab = isl[f"lab{tile}"]
    pick = None
    for L in np.unique(lab):
        c = uv[lab == L].reshape(-1, 2).mean(0)
        if (which == "palm" and c[0] > 0.6 and c[1] < 0.4) or (which == "dorsum" and c[1] > 0.4):
            pick = L
    m = lab == pick
    return uv[m], d[f"xyz{tile}"][m], d[f"vid{tile}"][m]


def palm_island(tile):
    return island(tile, "palm")


def tip_extension(tile):
    """The fingertip fronts that lie on the dorsum island, unfolded across the seam into the
    palm island's UV space (prepare_tile.py): dict with uv (real), vuv (unfolded), xyz, vid,
    or None before it exists."""
    path = os.path.join(WORK, f"t{tile}", "tip_ext.npz")
    return dict(np.load(path)) if os.path.exists(path) else None


def palm_with_tips(tile):
    """Palm island quads plus the unfolded fingertip fronts, all in palm UV space."""
    uv, xyz, vid = palm_island(tile)
    ext = tip_extension(tile)
    if ext is None or not len(ext["vuv"]):
        return uv, xyz, vid
    return np.concatenate([uv, ext["vuv"]]), np.concatenate([xyz, ext["xyz"]]), np.concatenate([vid, ext["vid"]])
