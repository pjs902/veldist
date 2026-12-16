"""Undo the sharpening of per-star rows: rows @ S -> rows (S = veldist.fitstat.sharpen_matrix), for a pack whose
unsharpened rows were never written (Gaia PM pack, MUSE LOS sidecar). Inverse of sharpen_star_rows.py.

usage: python unsharpen_star_rows.py IN.npz OUT.npz PREFIX NDIM [CHECK.npz]
  PREFIX PM (ProperMotions pack, ndim 2) or LOS (BayesLOSVD sidecar, ndim 1).
  CHECK: the true unsharpened file of the same stars (HST has one): rows are compared star by star.
Same sparsification as the writer (entries below 1e-6 of the row maximum dropped). S is well conditioned (1D stencil
eigenvalues in [1, 4/3]), so the dropped 1e-6 tails of the sharpened rows change the result by < ~1e-6 of a row.
"""
import sys

import numpy as np

# veldist/__init__ pulls in numpyro (absent from the node env); fitstat itself needs only numpy/scipy
import importlib.util  # noqa: E402
from pathlib import Path  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "fitstat", Path(__file__).resolve().parents[1] / "veldist/src/veldist/fitstat.py")
_fs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fs)
sharpen_matrix = _fs.sharpen_matrix

src, out, P, ndim = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
z = dict(np.load(src))
assert bool(z[f"{P}_star_sharpened"]), "rows are not sharpened"
K = z[f"{P}_lap_h0"].shape[1]
Sinv = np.linalg.inv(sharpen_matrix(K, ndim=ndim))
nc = Sinv.shape[0]
ptr, cell, mass = z[f"{P}_star_indptr"], z[f"{P}_star_cell"], z[f"{P}_star_mass"]
n = len(ptr) - 1
indptr, cells, masses, worst = [0], [], [], 0.0
for s0 in range(0, n, 8192):
    s1 = min(n, s0 + 8192)
    D = np.zeros((s1 - s0, nc))
    for i in range(s0, s1):
        D[i - s0, cell[ptr[i]:ptr[i + 1]]] = mass[ptr[i]:ptr[i + 1]]
    for row in D @ Sinv:
        mx = row.max()
        worst = min(worst, row.min() / mx)
        nz = np.nonzero(row >= 1e-6 * mx)[0]
        cells.append(nz.astype(np.int32))
        masses.append(row[nz].astype(np.float32))
        indptr.append(indptr[-1] + len(nz))
assert worst > -1e-4, f"unsharpened rows have negative entries down to {worst:.2e} of their maximum"
z.update({f"{P}_star_indptr": np.asarray(indptr, np.int64), f"{P}_star_cell": np.concatenate(cells),
          f"{P}_star_mass": np.concatenate(masses), f"{P}_star_sharpened": np.asarray(False)})
print(f"{n} stars, {z[f'{P}_star_mass'].size} entries (was {mass.size}); most negative dropped entry {worst:.2e} of max")
if len(sys.argv) > 5:
    c = np.load(sys.argv[5])
    cp, cc, cm = c[f"{P}_star_indptr"], c[f"{P}_star_cell"], c[f"{P}_star_mass"]
    ip, ic, im = z[f"{P}_star_indptr"], z[f"{P}_star_cell"], z[f"{P}_star_mass"]
    err = 0.0
    for i in range(0, n, max(1, n // 20000)):  # ~20k stars
        a, b = np.zeros(nc), np.zeros(nc)
        a[cc[cp[i]:cp[i + 1]]] = cm[cp[i]:cp[i + 1]]
        b[ic[ip[i]:ip[i + 1]]] = im[ip[i]:ip[i + 1]]
        err = max(err, np.abs(a - b).max() / a.max())
    print(f"check vs {sys.argv[5].split('/')[-1]}: max |row diff| / row max = {err:.2e}")
    assert err < 1e-4, err
np.savez(out, **z)
