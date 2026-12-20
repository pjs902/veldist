"""Test 3 (b): what selection_hq_astrometry_and_membership removes, and field contamination without it.

Read-only. Inputs: oMEGACat merged.parquet flags, HST astrometry.fits (same file as the node pack input),
node hst_hq_mask.npy and the x-West aperture template (copied into node/). Writes field_contamination.json.
Run: uv run --no-project --with pyarrow --with pandas --with astropy --with numpy --with scipy python field_contamination.py
"""
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from astropy.io import fits
from scipy.optimize import minimize
from scipy.spatial import cKDTree

HERE = Path(__file__).parent
KMS = 4.74047 * 5.494
G = 82.80638794003434 / KMS  # grid half-width per component, mas/yr
RA0, DE0 = 201.696833, -47.479569
PA = np.radians(104.3)

t = pq.read_table("/Users/pesmith/research/omegaCen/dynamite_dataprep/merged.parquet",
                  columns=["ID", "selection_hq_astrometry", "selection_hq_astrometry_and_membership",
                           "F625W_corrected_mag", "F814W_corrected_mag"]).to_pandas()
t = t[t.ID.notna()].reset_index(drop=True)
a = fits.open("/Users/pesmith/research/fast-stars/bella_fitting/astrometry.fits", memmap=True)[1].data
ids = np.asarray(a["ID"])
pid = t.ID.to_numpy(np.int64); o = np.argsort(pid)
k = np.searchsorted(pid, ids, sorter=o).clip(0, len(pid) - 1); hit = pid[o[k]] == ids


def get(c):
    v = np.full(len(ids), np.nan); v[hit] = t[c].to_numpy(float)[o[k[hit]]]; return v


M = get("selection_hq_astrometry_and_membership") == 1
Q = get("selection_hq_astrometry") == 1
assert np.array_equal(M, np.load(HERE / "node/hst_hq_mask.npy")), "membership flag does not reproduce the node mask"
B = Path("/Users/pesmith/research/fast-stars/bella_fitting")


def phot(f):  # HST corrected magnitudes keyed by ID (merged.parquet carries them for only ~37% of rows)
    p = fits.open(B / f"{f}_photometry.fits", memmap=True)[1].data
    q = np.asarray(p["ID"]); oo = np.argsort(q); kk = np.searchsorted(q, ids, sorter=oo).clip(0, len(q) - 1)
    m = np.full(len(ids), np.nan); h = q[oo[kk]] == ids; m[h] = np.asarray(p["corrected_mag"], float)[oo[kk[h]]]
    return m


f625, f814 = phot("F625W"), phot("F814W")
pE = np.asarray(a["pmra_corrected"], float); pN = np.asarray(a["pmdec_corrected"], float)
eE = np.asarray(a["pmra_corrected_err"], float); eN = np.asarray(a["pmdec_corrected_err"], float)
tot = np.hypot(pE, pN)
ux, uy = -np.sin(PA), np.cos(PA)
p1 = ux * (-pE) + uy * pN; p2 = -uy * (-pE) + ux * pN
ong = (np.abs(p1) < G) & (np.abs(p2) < G)
ra, de = np.radians(np.asarray(a["RA"], float)), np.radians(np.asarray(a["DEC"], float))
r0, d0 = np.radians(RA0), np.radians(DE0)
xW = -np.cos(de) * np.sin(ra - r0) * 206264.806
yN = (np.sin(de) * np.cos(d0) - np.cos(de) * np.sin(d0) * np.cos(ra - r0)) * 206264.806
R = np.hypot(xW, yN)
out = {"N_M": int(M.sum()), "N_Q": int(Q.sum()),
       "removed_by_membership": int((Q & ~M).sum()),
       "removed_with_totPM_gt_4p5": int((Q & ~M & (tot > 4.5)).sum()),
       "removed_with_totPM_le_4p5_(=CMD)": int((Q & ~M & (tot <= 4.5)).sum()),
       "on_grid_with_totPM_gt_4p5": int((Q & ong & (tot > 4.5)).sum()),
       "M_on_grid": int((M & ong).sum()), "CMDrej_on_grid": int((Q & ~M & ong).sum())}

# CMD classifier: on Q stars with tot<=4.5, membership == CMD pass exactly. kNN vote in (F625W-F814W, F625W).
good = Q & np.isfinite(f625) & np.isfinite(f814)
train = good & (tot <= 4.5)
Xc = np.c_[(f625 - f814) * 10.0, f625]  # colour stretched x10 so 0.01 mag colour ~ 0.1 mag in magnitude
tree = cKDTree(Xc[train]); lab = M[train].astype(float)
rng = np.random.default_rng(1)
cv = rng.choice(np.nonzero(train)[0], 20000, replace=False)
_, nn = tree.query(Xc[cv], k=16)
out["cmd_knn_cv_accuracy"] = float(np.mean((lab[nn[:, 1:]].mean(1) > 0.5) == M[cv]))  # leave-self-out
fld = good & (tot > 4.5) & (tot < 15)
_, nn = tree.query(Xc[fld], k=15)
cmd_pass_fld = lab[nn].mean(1) > 0.5
out["field_6to15_like_N"] = int(fld.sum())
out["field_cmd_pass_fraction"] = float(cmd_pass_fld.mean())

# Field PM distribution: 2-D Gaussian ML fit to Q stars with 4.5 < tot < 15 mas/yr (truncated region),
# normalised on a fine grid; gives P(in pack box) / P(4.5<tot<15).
v = np.c_[pE, pN][fld]
gx = np.linspace(-15, 15, 601); GX, GY = np.meshgrid(gx, gx); TT = np.hypot(GX, GY)
obs_reg = (TT > 4.5) & (TT < 15)
box = (np.abs(ux * (-GX) + uy * GY) < G) & (np.abs(-uy * (-GX) + ux * GY) < G)


def dens(p):
    mx, my, lsx, lsy, th = p
    sx, sy = np.exp(lsx), np.exp(lsy); c, s = np.cos(th), np.sin(th)
    dx, dy = GX - mx, GY - my; u = c * dx + s * dy; w = -s * dx + c * dy
    return np.exp(-0.5 * (u**2 / sx**2 + w**2 / sy**2)) / (2 * np.pi * sx * sy)


def nll(p):
    mx, my, lsx, lsy, th = p
    sx, sy = np.exp(lsx), np.exp(lsy); c, s = np.cos(th), np.sin(th)
    dx, dy = v[:, 0] - mx, v[:, 1] - my; u = c * dx + s * dy; w = -s * dx + c * dy
    ll = -0.5 * (u**2 / sx**2 + w**2 / sy**2) - np.log(2 * np.pi * sx * sy)
    norm = dens(p)[obs_reg].sum() * (gx[1] - gx[0]) ** 2
    return -(ll.sum() - len(v) * np.log(norm))


res = min((minimize(nll, x0, method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-4, "fatol": 1e-4})
           for x0 in ([0, 0, 1, 1, 0], [-2, 3, 1.2, 0.8, 0.5], [2, 3, 1.5, 1, -0.5])), key=lambda r: r.fun)
d = dens(res.x); dA = (gx[1] - gx[0]) ** 2
p_box, p_obs = d[box].sum() * dA, d[obs_reg].sum() * dA
out["field_pm_gauss"] = {"mean_E_N": res.x[:2].tolist(), "sig": np.exp(res.x[2:4]).tolist(), "theta": float(res.x[4]),
                         "P_box": float(p_box), "P_obs_4p5_15": float(p_obs), "box_over_obs": float(p_box / p_obs)}

# Field surface density from R > 60" (cluster high-velocity tail negligible there), per arcsec^2
hiR = (R > 60) & (R < 300)
area = np.pi * (300**2 - 60**2)
dens_obs_all = float((fld & hiR).sum() / area)
dens_box_all = dens_obs_all * p_box / p_obs
dens_box_cmd = dens_box_all * out["field_cmd_pass_fraction"]
out.update(field_density_obs_4p5_15=dens_obs_all, field_density_in_box_Qonly=dens_box_all,
           field_density_in_box_Q_and_CMD=dens_box_cmd)

# Per-aperture contamination: field_in_box * area_ap / N_ap (stars on grid)
ap = (HERE / "node/hst_veldist_aperture.dat").read_text().splitlines()
x0, y0 = map(float, ap[1].split()); xs, ys = map(float, ap[2].split()); nx, ny = map(int, ap[4].split())
tok = (HERE / "node/hst_veldist_bins.dat").read_text().split()
pix = np.array([int(q) for q in tok[2:]]).reshape(ny, nx)
pix_area = (xs / nx) * (ys / ny)
area_ap = np.bincount(pix.ravel(), minlength=pix.max() + 1)[1:] * pix_area
ix = np.floor((xW - x0) / (xs / nx)).astype(int); iy = np.floor((yN - y0) / (ys / ny)).astype(int)
inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
vb = np.full(len(ids), -1); vb[inside] = pix[iy[inside], ix[inside]] - 1
res_ap = {}
for name, sel, fd in (("M (production)", M, dens_box_cmd), ("Q&CMD (= M on grid)", M, dens_box_cmd),
                      ("Q only", Q, dens_box_all)):
    n_ap = np.bincount(vb[sel & ong & (vb >= 0)], minlength=len(area_ap))
    f = fd * area_ap / np.maximum(n_ap, 1)
    res_ap[name] = {"median": float(np.median(f)), "p90": float(np.percentile(f, 90)), "max": float(f.max()),
                    "n_ap_gt_0p5pct": int((f > 0.005).sum()), "n_ap_gt_1pct": int((f > 0.01).sum()),
                    "N_stars": int(n_ap.sum())}
out["per_aperture_contamination"] = res_ap
out["n_apertures"] = int(len(area_ap))

# Velocity character of the CMD rejects (on grid) vs members, simple ML sigma (pm1,pm2 averaged) per ring
def mlsig(x, e):
    x = x - np.median(x)
    f = lambda p: 0.5 * np.sum(x**2 / (np.exp(2 * p[0]) + e**2) + np.log(np.exp(2 * p[0]) + e**2))
    return float(np.exp(minimize(f, [np.log(np.std(x))], method="Nelder-Mead").x[0]))
e = np.hypot(eE, eN) / np.sqrt(2)
rings = []
for a0, a1 in ((0, 30), (30, 100), (100, 200), (200, 400)):
    r = (R >= a0) & (R < a1) & ong
    row = {"R": f"{a0}-{a1}"}
    for nm, s in (("M", M & r), ("CMDrej", Q & ~M & r)):
        row[nm] = {"N": int(s.sum()), "sig_kms": round(KMS * 0.5 * (mlsig(p1[s], e[s]) + mlsig(p2[s], e[s])), 2),
                   "frac_|v|>3sig": None}
    rings.append(row)
out["sigma_rings"] = rings
FAST = dict(A=532867, B=475236, C=1422379, D=476492, E=509644, F=476467, G=510061)
out["fast_stars"] = {n: {"R": round(float(R[j]), 2), "Q": bool(Q[j]), "M": bool(M[j]), "on_grid": bool(ong[j]),
                         "v2d_kms": round(float(tot[j] * KMS), 1)}
                     for n, i in FAST.items() for j in [int(np.nonzero(ids == i)[0][0])]}
(HERE / "field_contamination.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
