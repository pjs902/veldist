#!/usr/bin/env python3
"""Central per-star pack for the hybrid likelihood (doc 17). Unsharpened per-star kernels on the DYNAMITE
grid of the central set, x-East frame, plus per-star field and bad-measurement terms.

Selection (user decision 2026-12-21): Haeberle+24 astrometric quality cuts (qa: nused >= 20, baseline >= 20 yr,
rejected < 15%, PM error < 0.194 mas/yr, chi2x,y < 10), no magnitude limit (they state none; their Besancon
range 16 <= F606W <= 24 would drop star D, F606W = 24.14). Stars without F606W photometry keep their astrometric
metrics and get the calibration-mean value for the missing ones. Position + quality only: no velocity, CMD or membership
cut, so their CMD requirement is not applied and field stars go into the field mixture. All 7 Haeberle+24 stars
pass (asserted).
Selection model: qa efficiency is taken as velocity-independent for REAL stars at fixed magnitude and position. The
measured-fast excess of failures and outliers is assigned to bad measurements, with per-star rates from
calibrate_fbad.py:
  kernel  K_s = (1 - f_infl,s) K(S_s) + f_infl,s K(S_s + s_infl^2 I)     (error underestimation)
  C_s     uses f_cat,s and N(0, s_cat^2 I + S_s)                          (catastrophic)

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

import build_core_tail as CT  # core_geometry, field_model, gauss2, CORE_APS, H
import build_t3_pack as T3  # FAST_IDS, load_hst_stars
import calibrate_fbad as CF  # load_metrics (qa & F606W range), features, rates_from_calib

HERE = Path(__file__).resolve().parent
PROD_PACK = CT.PROD_PACK


def x_east(pm1, pm2, cov):
    """x-West -> x-East (dynamite_frame._convert_pm): pm1 invariant, pm2 flips, so cov[0,1] flips."""
    c = np.array(cov, dtype=np.float64, copy=True)
    c[:, 0, 1] *= -1.0
    c[:, 1, 0] *= -1.0
    return np.asarray(pm1, float), -np.asarray(pm2, float), c


def select():
    """Base selection (qa, no magnitude limit) plus the 7 Haeberle stars (flagged; expected to be in the base already)."""
    a, ph, ids, qa, base = CF.load_metrics()
    fast = np.isin(ids, T3.FAST_IDS)
    cand = base | fast
    rows = np.flatnonzero(cand)
    return a, ph, rows, base[cand], fast[cand], ids[cand], ph["mag606"][cand], qa[cand]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--layout", choices=("prod7", "core23"), default="prod7")
    p.add_argument("--sigma-bad", type=float, default=60.0, help="km/s, global-f_bad sensitivity Gaussian about 0")
    p.add_argument("--out", required=True)
    p.add_argument("--haeberle-member", action="store_true",
                   help="treat the 7 Haeberle+24 fast stars as confirmed members with correct errors (f_infl = f_cat = 0), as HB26")
    a = p.parse_args()
    from veldist.veldist2d import precompute_design_matrix_2d, setup_grid_2d

    g = CT.core_geometry()
    am, ph, rows, sel, fast, ids, mag, qa = select()
    cand = np.zeros(len(am), bool)
    cand[rows] = True
    st = T3.load_hst_stars(cand)  # x-West positions, pm1/pm2 km/s, cov (row order of cand)
    zq = CF.features(am, ph, rows)
    cal = json.loads((HERE / "fbad_calib.json").read_text())
    f_infl, f_cat = CF.rates_from_calib(zq, cal)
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
    sel, fast, ids, mag, qa, f_infl, f_cat, zq = (x[keep][order] for x in (sel, fast, ids, mag, qa, f_infl, f_cat, zq))
    xs, ys = st["x"][keep][order], st["y"][keep][order]
    if a.haeberle_member:
        f_infl, f_cat = np.where(fast, 0.0, f_infl), np.where(fast, 0.0, f_cat)

    grid = setup_grid_2d((0.0, 0.0), (kk * h, kk * h), kk)
    si2 = cal["sigma_infl"] ** 2 * np.eye(2)[None]
    m0 = np.asarray(precompute_design_matrix_2d(pm1, pm2, cov, grid, open_edges=True), dtype=np.float64)
    mi = np.asarray(precompute_design_matrix_2d(pm1, pm2, cov + si2, grid, open_edges=True), dtype=np.float64)
    m = (1.0 - f_infl)[:, None] * m0 + f_infl[:, None] * mi  # cell masses (mixture of two integrated kernels)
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
    cat_h2 = CT.gauss2(v, np.zeros(2), (cal["sigma_cat"] ** 2) * np.eye(2)[None] + cov) * h * h
    # shortcut: field surface density from the doc-11 Q sample (all magnitudes), scaled by the fraction of the
    # doc-11 core Q-or-qa sample (3,386) that passes this selection; a few field stars in the region, so a factor 2
    # error moves eps by ~1e-3. Upgrade with a magnitude-resolved field density if the sensitivity runs say it matters.
    n_sel_ap = np.bincount(ap[sel], minlength=max(central) + 1)
    frac = float(sel.sum()) / 3386.0
    n_field_ap = [float(sig_tot * area[c] * frac) for c in central]
    letters = dict(zip(T3.FAST_IDS, "ABCDEFG"))
    out = dict(
        layout=a.layout, set_name=set_name, central_aps=np.array(central), K=kk, h=h, mag606=mag,
        sigma_bad=a.sigma_bad, sigma_cat=cal["sigma_cat"], sigma_infl=cal["sigma_infl"], f_infl=f_infl, f_cat=f_cat,
        cat_h2=cat_h2, quality_z=zq, ap=ap, ids=ids, qa=qa, selected=sel, haeberle=fast,
        haeberle_letter=np.array([letters.get(int(i), "") for i in ids]), x_west=xs, y_west=ys,
        pm1=pm1, pm2=pm2, cov=cov, indptr=indptr, cell=cell, mass=mass, field_h2=field_h2, bad_h2=bad_h2,
        n_field_ap=np.array(n_field_ap),
    )
    np.savez(a.out, **out)
    sp = np.hypot(pm1, pm2)
    rep = dict(layout=a.layout, K=kk, h=round(h, 4), n_candidates=int(len(ids)), n_selected=int(sel.sum()),
               n_haeberle=int(fast.sum()), haeberle_selected="".join(sorted(letters[int(i)] for i in ids[fast & sel])),
               stars_per_ap={int(c): int(n_sel_ap[c]) for c in central}, n_field_total=float(sum(n_field_ap)),
               speed_gt={t: int((sp[sel] > t).sum()) for t in (50, 60, 70, 80)},
               expected_cat_total=float(f_cat[sel].sum()), f_infl_mean=float(f_infl[sel].mean()),
               f_cat_fast={t: float(np.median(f_cat[sel & (sp > t)])) if (sel & (sp > t)).any() else None for t in (60,)},
               f_cat_slow_median=float(np.median(f_cat[sel & (sp < 40)])),
               haeberle_f_cat={letters[int(i)]: round(float(fc), 4) for i, fc in zip(ids[fast], f_cat[fast])},
               haeberle_f_infl={letters[int(i)]: round(float(fi), 4) for i, fi in zip(ids[fast], f_infl[fast])},
               haeberle_speed={letters[int(i)]: round(float(s), 1) for i, s in zip(ids[fast], sp[fast])},
               off_grid=int(((np.abs(pm1) > kk * h / 2) | (np.abs(pm2) > kk * h / 2)).sum()),
               kernel_nnz_median=float(np.median(np.diff(indptr))))
    rep["haeberle_mag606"] = {letters[int(i)]: round(float(m), 2) for i, m in zip(ids[fast], mag[fast])}
    rep["n_selected_no_f606w"] = int((sel & ~np.isfinite(mag)).sum())
    rep["haeberle_qa"] = {letters[int(i)]: bool(q) for i, q in zip(ids[fast], qa[fast])}
    Path(a.out).with_suffix(".json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    assert fast.sum() == 7 and (fast & sel).sum() == 7, "all 7 Haeberle stars must pass the selection"


if __name__ == "__main__":
    main()
