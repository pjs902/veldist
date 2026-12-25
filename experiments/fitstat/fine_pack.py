"""Fine-velocity-grid HST pack for one h/2-type test library (docs/row-accuracy-diagnostics.md: certify star rows).

    python fine_pack.py DUMP.pkl PROD_PACK.npz KF OUTDIR

Same stars (the production s = 1 set: coarse-grid kernel mass >= 1e-3), same apertures, same velocity range and
x-East frame as c3_hst_terms.build, on a KF x KF grid (KF odd, DYNAMITE mirrors orbits). Writes
OUTDIR/hst_veldist_pm_2dhist.npz (rows @ sharpen_matrix(KF)) and OUTDIR/hst_veldist_pm_2dhist_unsharpened.npz.
PM_2dhist, PM_2dhist_sigma and PM_lap_h0 are moved to the fine cells by exact area overlap (flat within a coarse
cell): they only set DYNAMITE's histogram shape / scale and the Laplace expansion point, not the exact statistic.
Check: the coarse rows rebuilt here must equal the production unsharpened pack's (first apertures)."""
import pickle
import sys
from pathlib import Path

import numpy as np

from veldist.fitstat import sharpen_matrix
from veldist.veldist2d import precompute_design_matrix_2d, setup_grid_2d

dump, prod, KF, outdir = sys.argv[1], sys.argv[2], int(sys.argv[3]), Path(sys.argv[4])
assert KF % 2 == 1
d = pickle.load(open(dump, "rb"))
P = dict(np.load(prod, allow_pickle=True))
g0 = d["bins"][0]["grid"]
K = g0["shape"][0]
ex, ey = np.asarray(g0["edges_x"]), np.asarray(g0["edges_y"])
gf = setup_grid_2d(((ex[0] + ex[-1]) / 2, (ey[0] + ey[-1]) / 2), (ex[-1] - ex[0], ey[-1] - ey[0]), KF)
fx = np.asarray(gf["edges_x"])
assert np.allclose([fx[0], fx[-1]], [ex[0], ex[-1]])


def overlap(e, f):  # R[i, j] = |coarse i & fine j| / |coarse i|
    lo = np.maximum(e[:-1, None], f[None, :-1])
    hi = np.minimum(e[1:, None], f[None, 1:])
    return np.clip(hi - lo, 0, None) / np.diff(e)[:, None]


R = overlap(ex, fx)
assert np.allclose(R.sum(1), 1)
refine = lambda A: np.einsum("ij,nik,kl->njl", R, A, R)  # noqa: E731  (mass-conserving, flat within coarse cells)
S = sharpen_matrix(KF)
U = dict(indptr=P["PM_star_indptr"], cell=P["PM_star_cell"], mass=P["PM_star_mass"])
out = {k: [] for k in ("us", "sh")}
ptr = {k: [0] for k in out}
cells = {k: [] for k in out}
apert, nst, maxdev = [], [], 0.0
row0 = 0
for a, st in enumerate(d["bins"]):
    cov = st["cov"].copy()
    cov[:, 0, 1] *= -1
    cov[:, 1, 0] *= -1
    Mc = np.asarray(precompute_design_matrix_2d(st["pm1"], -st["pm2"], cov, st["grid"]), np.float64)
    keep = Mc.sum(axis=1) >= 1e-3
    Mc = Mc[keep]
    if a < 20:  # pipeline check against the production unsharpened rows
        for i in range(0, len(Mc), max(1, len(Mc) // 10)):
            r = row0 + i
            s, e = U["indptr"][r], U["indptr"][r + 1]
            ref = np.zeros(K * K)
            ref[U["cell"][s:e]] = U["mass"][s:e]
            maxdev = max(maxdev, float(np.abs(ref - Mc[i]).max() / Mc[i].max()))
    Mf = np.asarray(precompute_design_matrix_2d(st["pm1"][keep], -st["pm2"][keep], cov[keep], gf), np.float64)
    for k, M in (("us", Mf), ("sh", Mf @ S)):
        for row in M:
            ab = np.abs(row)
            nz = np.nonzero(ab >= 1e-6 * ab.max())[0]
            cells[k].append(nz.astype(np.int32))
            out[k].append(row[nz].astype(np.float32))
            ptr[k].append(ptr[k][-1] + len(nz))
    apert.append(np.full(len(Mf), a, np.int32))
    nst.append(len(Mf))
    row0 += len(Mc)
assert np.array_equal(np.asarray(nst), P["n_star_used"]), "star set differs from production"
assert np.array_equal(np.concatenate(apert), P["PM_star_aperture"])
print(f"coarse-row check vs production (first 20 apertures): max rel dev {maxdev:.2e}", flush=True)
assert maxdev < 1e-4
outdir.mkdir(parents=True, exist_ok=True)
base = {k: v for k, v in P.items() if not k.startswith("PM_star_") and k not in ("PM_2dhist", "PM_2dhist_sigma", "PM_lap_h0")}
h0 = refine(P["PM_lap_h0"])
h0 /= h0.sum(axis=(1, 2), keepdims=True)
for k, name in (("sh", "hst_veldist_pm_2dhist.npz"), ("us", "hst_veldist_pm_2dhist_unsharpened.npz")):
    np.savez(outdir / name, **base, PM_2dhist=refine(P["PM_2dhist"]), PM_2dhist_sigma=refine(P["PM_2dhist_sigma"]),
             PM_lap_h0=h0, PM_star_indptr=np.asarray(ptr[k], np.int64), PM_star_cell=np.concatenate(cells[k]),
             PM_star_mass=np.concatenate(out[k]), PM_star_aperture=np.concatenate(apert))
    print(f"wrote {outdir / name}: K {KF}, {sum(nst)} stars, {ptr[k][-1]} nonzeros", flush=True)
