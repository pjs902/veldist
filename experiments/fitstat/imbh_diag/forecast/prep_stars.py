#!/usr/bin/env python3
"""Star table for the IMBH detection-path forecast (08-detection-path-forecast.md).

Reads oMEGACat astrometry.fits + the production HQ mask (selection_hq_astrometry_and_membership) and the
Test-3 quality mask (selection_hq_astrometry only, no CMD/membership), keeps stars with R < 200" (AvdM10 centre),
and writes stars.npz: positions (xE, yN, arcsec), PM (km/s, E/N), corrected and raw PM errors (km/s),
baseline (yr), nused, masks, production HST aperture index (-1 outside map), fast-star flag (Haeberle+24 A-G).
Run on the node: ENV_mkl python prep_stars.py  (reads ~450 MB, < 1 min, 1 core).
"""
import numpy as np
from astropy.io import fits

W = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"
ASTRO = W + "/addback_ell/data/astrometry.fits"
HQ = W + "/addback_ell/data/hst_hq_mask.npy"
QM = W + "/dr4std/imbh_diag/t3_pack_nomember/masks/hst_q_mask.npy"
BINS = W + "/dr4std/pack_v2_gg_floor/hst_veldist_bins.dat"
RA0, DE0 = 201.696833, -47.479569  # AvdM10 (pack_v2_scripts/centre.py)
KMS = 4.74047 * 5.494
FAST = dict(A=532867, B=475236, C=1422379, D=476492, E=509644, F=476467, G=510061)

a = fits.open(ASTRO, memmap=True)[1].data
col = lambda c: np.asarray(a[c], dtype=np.float64)
ra, de = np.radians(col("RA")), np.radians(col("DEC"))
r0, d0 = np.radians(RA0), np.radians(DE0)
xE = np.cos(de) * np.sin(ra - r0) * 206264.806
yN = (np.sin(de) * np.cos(d0) - np.cos(de) * np.sin(d0) * np.cos(ra - r0)) * 206264.806
hq, q = np.load(HQ), np.load(QM)
assert hq.shape == q.shape == xE.shape
assert not np.any(hq & ~q), "HQ must be a subset of quality"
ids = np.asarray(a["ID"])
R = np.hypot(xE, yN)
pmE, pmN = col("pmra_corrected") * KMS, col("pmdec_corrected") * KMS
# Haeberle+24 fast-star astrometric quality cuts, no CMD (doc 01 py6 "qa"): the "all well-measured stars" sample
pmx, pmy, ex, ey = (col(c) for c in ("pmra", "pmdec", "pmra_err", "pmdec_err"))
nf, nu_, base = col("nfound"), col("nused"), col("baseline")
with np.errstate(invalid="ignore", divide="ignore"):
    qa = ((nu_ >= 20) & (base >= 20) & ((nf - nu_) / nf < 0.15) & (ex < 0.194) & (ey < 0.194)
          & (col("chi2x") < 10) & (col("chi2y") < 10) & np.isfinite(pmx) & np.isfinite(pmy))
ok = (R < 200) & (q | qa) & np.isfinite(pmE) & np.isfinite(pmN) & np.isfinite(col("pmra_corrected_err"))
# production aperture map (same as doc 01 py3: 5" pixels, origin (-300,-275), 117 x 118)
tok = open(BINS).read().split()
grid = np.array(tok[2:], int).reshape(117, 118)
known = {9: 519, 4: 455, 67: 426, 24: 376}
AP = None
for sgn in (1, -1):
    ix = np.floor((sgn * xE - -300.0) / 5).astype(int)
    iy = np.floor((yN - -275.0) / 5).astype(int)
    inn = (ix >= 0) & (ix < 118) & (iy >= 0) & (iy < 117)
    ap = np.full(len(xE), -1)
    ap[inn] = grid[iy[inn], ix[inn]] - 1
    if all(abs(int(((ap == k) & hq).sum()) - v) <= 2 for k, v in known.items()):
        AP = ap
assert AP is not None, "aperture map did not reproduce the production inner aperture counts"
fast = np.isin(ids, list(FAST.values()))
out = dict(ids=ids[ok], xE=xE[ok], yN=yN[ok], pmE=pmE[ok], pmN=pmN[ok],
           eE=col("pmra_corrected_err")[ok] * KMS, eN=col("pmdec_corrected_err")[ok] * KMS,
           eE_raw=col("pmra_err")[ok] * KMS, eN_raw=col("pmdec_err")[ok] * KMS,
           baseline=col("baseline")[ok], nused=col("nused")[ok], hq=hq[ok], q=q[ok], qa=qa[ok], ap=AP[ok], fast=fast[ok])
np.savez_compressed("stars.npz", **out)
Rk = np.hypot(out["xE"], out["yN"])
for lim in (1, 3, 5, 10, 20):
    m = Rk < lim
    print(f"R<{lim}\": hq {int((out['hq'] & m).sum())}, quality {int((out['q'] & m).sum())}, qa {int((out['qa'] & m).sum())}")
print("fast stars: kept", int(out["fast"].sum()), "HQ", int((out["fast"] & out["hq"]).sum()), "q", int((out["fast"] & out["q"]).sum()), "qa", int((out["fast"] & out["qa"]).sum()))
print("baseline yr median (R<5):", np.median(out["baseline"][Rk < 5]), "nused:", np.median(out["nused"][Rk < 5]))
