"""Fit -finger-fit for one seed to a hand tile: phalanx lengths along the surface (and, with
--palm, the hand width and length too; ridge spacing measured with spacing.py came out worse
with it on this model, so it is off by default).
usage: python fit_seed.py <tile> <seed> [--palm]     -> WORK/t<tile>/fit_s<seed>.json"""
import json
import os
import subprocess
import sys

import numpy as np

from common import EXE, FINGERS, WRIST_CORNERS, tile_dir

tile, seed = int(sys.argv[1]), sys.argv[2]
fit_palm = "--palm" in sys.argv
out_dir = tile_dir(tile)
xyz = np.load(os.path.join(out_dir, "xyz.npy"))
model = json.load(open(os.path.join(out_dir, "fingers.json")))
out = os.path.join(out_dir, f"fit_s{seed}.json")


def d3(a, b, n=120):
    t = np.linspace(0, 1, n)[:, None]
    P = np.asarray(a)[None] * (1 - t) + np.asarray(b)[None] * t
    X = np.array([xyz[int(round(y)), int(round(x))] for x, y in P]); X = X[~np.isnan(X).any(1)]
    return np.linalg.norm(np.diff(X, axis=0), axis=1).sum() * 100


def outer(e1, e2, away):
    e1, e2 = np.array(e1), np.array(e2)
    return e1 if np.linalg.norm(e1 - away) > np.linalg.norm(e2 - away) else e2


def model_lengths(n):
    m = [c["from_tip_cm"] for c in model[n]["creases"]]
    return [m[1] - m[0], m[0]] if n == "thumb" else [m[2] - m[1], m[1] - m[0], m[0]]


mb = {n: model[n]["creases"][-1] for n in ("index", "middle", "ring", "little")}
m_w = d3(outer(mb["little"]["e_pos"], mb["little"]["e_neg"], np.array(mb["ring"]["c"])),
         outer(mb["index"]["e_pos"], mb["index"]["e_neg"], np.array(mb["middle"]["c"])))
m_l = d3(mb["middle"]["c"], (np.array(WRIST_CORNERS[0]) + np.array(WRIST_CORNERS[1])) / 2)
m_f = {n: model_lengths(n) for n in FINGERS}

fit = {"palm": {"width": 1.0, "length": 1.0}}
geo_path = os.path.join(out_dir, f"fit_s{seed}_geo.json")
for it in range(6):
    json.dump(fit, open(out, "w"), indent=1)
    r = subprocess.run([EXE, "-o", os.path.join(out_dir, "fit_iter.png"), "-dpi", "100", "-seed", seed, "-right",
                        "-no-creases", "-finger-fit", out, "-dump-geometry", geo_path], capture_output=True, text=True)
    if r.returncode:
        sys.exit(r.stderr)
    geo = json.load(open(geo_path)); ppc = geo["px_per_cm"]
    F = {f["name"]: f for f in geo["fingers"]}
    worst = 0.0
    msg = [f"iter {it}"]
    if fit_palm:
        G = np.array(geo["outline"], float)
        gb = {n: F[n]["joints"][0] for n in ("index", "middle", "ring", "little")}
        g_w = np.linalg.norm(outer(gb["little"]["a"], gb["little"]["b"], np.array(gb["ring"]["c"])) -
                             outer(gb["index"]["a"], gb["index"]["b"], np.array(gb["middle"]["c"]))) / ppc
        wu = G[np.argmax(G[:, 1] - G[:, 0])]; wr = G[np.argmax(G[:, 1] + 0.6 * G[:, 0])]
        g_l = np.linalg.norm(np.array(gb["middle"]["c"]) - (wu + wr) / 2) / ppc
        fit["palm"]["width"] = round(fit["palm"]["width"] * m_w / g_w, 4)
        fit["palm"]["length"] = round(fit["palm"]["length"] * m_l / g_l, 4)
        worst = abs(np.log(m_w / g_w)) + abs(np.log(m_l / g_l))
        msg.append(f"palm {g_w:.2f}x{g_l:.2f} (model {m_w:.2f}x{m_l:.2f})")
    for n in FINGERS:
        f = F[n]; J = [np.array(j["c"]) for j in f["joints"]]
        seg = [np.linalg.norm(J[k + 1] - J[k]) / ppc for k in range(len(J) - 1)]
        cap = np.linalg.norm(np.array(f["tip"]) - J[-1]) / ppc
        glen = seg[:-1] + [seg[-1] + cap]
        worst = max(worst, max(abs(np.log(a / b)) for a, b in zip(m_f[n], glen)))
        tgt = list(m_f[n]); tgt[-1] -= cap
        old = fit.get(n, {"scale": 1.0})
        fit[n] = {"frac": [round(t / sum(tgt), 4) for t in tgt], "scale": round(old["scale"] * sum(tgt) / sum(seg), 4)}
        msg.append(f"{n} " + "/".join(f"{b:.2f}" for b in glen) + " (model " + "/".join(f"{b:.2f}" for b in m_f[n]) + ")")
    print("; ".join(msg))
    if worst < 0.01:
        break
if not fit_palm:
    fit.pop("palm")
json.dump(fit, open(out, "w"), indent=1)
print("wrote", out, json.dumps(fit))
