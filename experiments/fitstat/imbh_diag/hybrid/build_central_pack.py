#!/usr/bin/env python3
"""Central per-star pack for the hybrid likelihood (doc 17). Unsharpened per-star kernels on the DYNAMITE
grid of the central set, x-East frame, plus per-star field and bad-measurement densities.

Selection (doc 16): HQ (selection_hq_astrometry = Test-3 'quality' mask) AND Haeberle+24 qa AND F814W < 20
(F814W_photometry.fits corrected_mag; f814w_phot.npz from make_f814w_phot.py). Position + quality only;
eps(v) is constant below 60 km/s for this cut, so it cancels (no efficiency term). The 7 Haeberle+24 stars
are stored with flag 'haeberle'; those outside the selection (A, B, E, G) are used only in the
'plus_haeberle' sensitivity run of hybrid_solve.py.

Layouts:
  prod7   the 7 innermost production HST apertures (set hst_pm, 23x23, +-82.8 km/s): first test on the
          Test-2 libraries (decoupled_sbh), which already contain these apertures. Open border cells
          (DYNAMITE piles out-of-range velocities into them), so A and C (|pm2| > 82.8) are scored
          against the border cells: a resolution limit of this test only.
  core23  the core_tail set (hst_core, 23 bins, 41x41, +-147.6 km/s) for libraries integrated with the
          core_tail pack (doc 11). Needs work_avdm10/bins.pkl.
Run with PYTHONPATH="$W/veldist/src:$W/pylib:$W/dr4std/pack_v2_scripts:$W/dr4std/imbh_diag/t3_pack_nomember:$W/dr4std/imbh_diag/core_tail".
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from astropy.table import Table

import build_core_tail as CT  # core_geometry, qa_mask, field_model, gauss2, CORE_APS, H
import build_t3_pack as T3  # ASTRO, MASKS, FAST_IDS, load_hst_stars

HERE = Path(__file__).resolve().parent
PROD_PACK = CT.PROD_PACK


def x_east(pm1, pm2, cov):
    """x-West -> x-East (dynamite_frame._convert_pm): pm1 invariant, pm2 flips, so cov[0,1] flips."""
    c = np.array(cov, dtype=np.float64, copy=True)
    c[:, 0, 1] *= -1.0
    c[:, 1, 0] *= -1.0
    return np.asarray(pm1, float), -np.asarray(pm2, float), c


def select(mag_cut: float):
    a = Table.read(T3.ASTRO, memmap=True)
    ids = np.asarray(a["ID"])
    ph = np.load(HERE / "f814w_phot.npz")
    real = ids < 999999
    assert np.array_equal(ph["ID"][real], ids[real]), "photometry not row-aligned with astrometry"
    q = np.load(T3.MASKS["quality"])
    qa = CT.qa_mask(a)
    mag = ph["mag"]
    with np.errstate(invalid="ignore"):
        sel = q & qa & (mag < mag_cut)
    fast = np.isin(ids, T3.FAST_IDS)
    cand = sel | fast
    return cand, sel[cand], fast[cand], ids[cand], mag[cand], q[cand], qa[cand]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--layout", choices=("prod7", "core23"), default="prod7")
    p.add_argument("--mag-cut", type=float, default=20.0)
    p.add_argument("--sigma-bad", type=float, default=60.0, help="km/s, isotropic bad-measurement Gaussian about 0")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from veldist.veldist2d import precompute_design_matrix_2d, setup_grid_2d

    g = CT.core_geometry()
    cand, sel, fast, ids, mag, q, qa = select(a.mag_cut)
    st = T3.load_hst_stars(cand)  # x-West positions, pm1/pm2 km/s, cov
    ix = np.floor((st["x"] - g["x0"]) / g["ps"]).astype(int)
    iy = np.floor((st["y"] - g["y0"]) / g["ps"]).astype(int)
    ok = (ix >= 0) & (ix < g["nx"]) & (iy >= 0) & (iy < g["ny"])
    prod_ap = np.full(len(ix), -1)
    prod_ap[ok] = g["pix"][iy[ok], ix[ok]] - 1
    keep = np.isin(prod_ap, CT.CORE_APS)
    if a.layout == "prod7":
        z = np.load(PROD_PACK / "hst_veldist_pm_2dhist.npz")
        kk = int(z["PM_2dhist"].shape[1])
        h = 2.0 * float(z["vxrange"]) / kk
        set_name, central = "hst_pm", sorted(CT.CORE_APS)
        ap = prod_ap
        area = {c: float((g["pix"] == c + 1).sum() * g["ps"] ** 2) for c in central}
    else:
        with (CT.HERE / "work_avdm10" / "bins.pkl").open("rb") as f:
            pix_bin = pickle.load(f)["pix_bin"]
        kk, h = CT.K, CT.H
        jx = np.floor((st["x"] - g["fx0"]) / g["fps"]).astype(int)
        jy = np.floor((st["y"] - g["fy0"]) / g["fps"]).astype(int)
        inb = keep & (jx >= 0) & (jx < g["fnx"]) & (jy >= 0) & (jy < g["fny"])
        ap = np.full(len(ix), -1)
        ap[inb] = pix_bin[jy[inb], jx[inb]] - 1
        keep &= ap >= 0
        set_name, central = "hst_core", list(range(int(pix_bin.max())))
        area = {c: float((pix_bin == c + 1).sum() * g["fps"] ** 2) for c in central}
    pm1, pm2, cov = x_east(st["pm1"][keep], st["pm2"][keep], st["cov"][keep])
    ap = ap[keep]
    order = np.argsort(ap, kind="stable")
    pm1, pm2, cov, ap = pm1[order], pm2[order], cov[order], ap[order]
    sel, fast, ids, mag, q, qa = (x[keep][order] for x in (sel, fast, ids, mag, q, qa))
    xs, ys = st["x"][keep][order], st["y"][keep][order]

    grid = setup_grid_2d((0.0, 0.0), (kk * h, kk * h), kk)
    m = np.asarray(precompute_design_matrix_2d(pm1, pm2, cov, grid, open_edges=True), dtype=np.float64)
    m[m < 1e-12] = 0.0  # kernel support; dropped mass < 1e-12 * n_cells per star
    csr = [np.flatnonzero(r) for r in m]
    indptr = np.r_[0, np.cumsum([len(c) for c in csr])].astype(np.int64)
    cell = np.concatenate(csr).astype(np.int64)
    mass = np.concatenate([m[i, c] for i, c in enumerate(csr)]).astype(np.float32)
    assert np.allclose(m.sum(1), 1.0, atol=1e-6), "open-edge kernels must sum to 1"

    mu_f, c_f, sig_tot = CT.field_model()  # x-West km/s frame
    mu_f = np.array([mu_f[0], -mu_f[1]])
    c_f = np.array([[c_f[0, 0], -c_f[0, 1]], [-c_f[1, 0], c_f[1, 1]]])
    v = np.c_[pm1, pm2]
    field_h2 = CT.gauss2(v, mu_f, c_f[None] + cov) * h * h
    bad_h2 = CT.gauss2(v, np.zeros(2), (a.sigma_bad**2) * np.eye(2)[None] + cov) * h * h
    # shortcut: field surface density from the doc-11 Q sample (all magnitudes), scaled by the fraction of the
    # core Q-or-qa sample that passes this selection; ~5 field stars in the region, so a factor 2 error moves
    # eps by ~1e-3. Upgrade with a magnitude-resolved field density if the f_bad sensitivity says it matters.
    n_sel_ap = np.bincount(ap[sel], minlength=max(central) + 1)
    frac = float(sel.sum()) / 3386.0  # doc 11 hybrid core sample size
    n_field_ap = [float(sig_tot * area[c] * frac) for c in central]
    letters = dict(zip(T3.FAST_IDS, "ABCDEFG"))
    out = dict(
        layout=a.layout, set_name=set_name, central_aps=np.array(central), K=kk, h=h, mag_cut=a.mag_cut,
        sigma_bad=a.sigma_bad, ap=ap, ids=ids, mag=mag, q=q, qa=qa, selected=sel, haeberle=fast,
        haeberle_letter=np.array([letters.get(int(i), "") for i in ids]), x_west=xs, y_west=ys,
        pm1=pm1, pm2=pm2, cov=cov, indptr=indptr, cell=cell, mass=mass, field_h2=field_h2, bad_h2=bad_h2,
        n_field_ap=np.array(n_field_ap),
    )
    np.savez(a.out, **out)
    rep = dict(layout=a.layout, K=kk, h=round(h, 4), n_candidates=int(len(ids)), n_selected=int(sel.sum()),
               n_haeberle=int(fast.sum()), haeberle_selected="".join(sorted(letters[int(i)] for i in ids[fast & sel])),
               stars_per_ap={int(c): int(n_sel_ap[c]) for c in central}, n_field_total=float(sum(n_field_ap)),
               speed_gt60_selected=int((np.hypot(pm1, pm2)[sel] > 60).sum()),
               off_grid=int(((np.abs(pm1) > kk * h / 2) | (np.abs(pm2) > kk * h / 2)).sum()),
               kernel_nnz_median=float(np.median(np.diff(indptr))))
    Path(a.out).with_suffix(".json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
