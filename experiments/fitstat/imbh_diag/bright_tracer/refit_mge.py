#!/usr/bin/env python3
"""Doc 21, test D2: refit the omega Cen number-density MGE with HST star counts at 20-300" (used for BOTH mge_pot and
mge_lum), and a segregation tracer (mge_lum only) = refit x the measured bright/all ratio.

Why (D1, gaia_dr4_check.json): the current MGE reproduces DR4 G < 18 member counts divided by the numdens completeness
curve c_s(R), and inside the HST footprint that corrected DR4 profile rises against the HST bright counts by 1.25x from
175" to 337" (normalised 150-200"): c_s (1.0 -> 0.60 over 224 -> 355") falls faster than the measured DR4 detection
fraction of HST stars (0.85 -> 0.76).

Data (units: HST F814W < 22 counts):
  JWST   R < 20"   completeness-corrected profile (numdens), scaled to HST at 20-60" (HST < 22 follows JWST within 4%);
  HST    20-300"   oMEGACat F814W < 22, PM members, F814W footprint (measure_bright_density machinery); Poisson + 1%;
  Gaia   350-1500" DR4 G < 18 sum P / (c_s x k), k(R) = the D1 corr/HST ratio at 225-350" (k = 1 at <= 225"), decaying
                   log-linearly from k(337") to 1 at 900"; scaled to HST at 200-300" through the current MGE; Poisson + 3%;
  outer  1500-5000" the current MGE (Gaia G < 20 / S8, unchanged), scaled at 1200-1500"; 5%.
Fit: NNLS amplitudes of the candidate Gaussians (current 14 sigma/q + 6 added, as the bright MGE); total luminosity
set equal to the current MGE (so the frozen Grid v3 ml values mean the same total stellar mass).
Segregation tracer: F814W < 18.5 counts at 0-350" + (scale x refit) beyond 300" (measure_bright_density.fit_bright_mge
with the refit as reference); S(R) = tracer / refit is reported.
Outputs (HERE): mge/mge_refit.ecsv, mge/mge_refit_seg.ecsv, refit_results.json.
Run: run_bright_tracer.sh refit (ENV_mkl, PYTHONPATH as measure; 1 core, < 12 GB, a few minutes).
"""
from __future__ import annotations

import json

import numpy as np
from astropy.table import Table
from scipy.optimize import nnls

import measure_bright_density as MB

HERE = MB.HERE
HST_LIM, SEG_LIM = 22.0, MB.TRACER
HST_RANGE, JW_RMAX, TIE_JW = (20.0, 300.0), 20.0, (20.0, 60.0)
G_EDGES = np.array(json.loads((HERE / "gaia_dr4_check.json").read_text())["edges"], float)
OUTER_R = np.geomspace(1600.0, 5000.0, 8)


def annulus_unit_integrals(rin, rout, sig, q):
    """Full-annulus integrals of unit Gaussians [arcsec^2], numerical in R (circ_sb is the azimuthal mean)."""
    out = np.zeros((len(rin), len(sig)))
    for i, (a, b) in enumerate(zip(rin, rout)):
        rr = np.linspace(a, b, 120)
        out[i] = np.trapz(MB.circ_sb(rr, sig, q) * 2 * np.pi * rr[:, None], rr, axis=0)
    return out


def k_correction(R, d1):
    """Completeness correction factor for c_s: measured D1 corr/HST at 225-350", log-linear decay to 1 at 900"."""
    mid, kk = np.array(d1["R_mid"]), np.array(d1["G18"]["dr4_corr_over_hst_norm"], float)
    use = (mid > 225) & (mid < 350) & np.isfinite(kk)
    rm, km = mid[use], kk[use]
    k = np.ones_like(R)
    inside = (R > 225) & (R <= rm.max())
    k[inside] = np.interp(R[inside], np.r_[225.0, rm], np.r_[1.0, km])
    out = R > rm.max()
    frac = np.clip(np.log(R[out] / rm.max()) / np.log(900.0 / rm.max()), 0, 1)
    k[out] = km[-1] ** (1 - frac)
    return k


def main() -> None:
    i_cur, s_cur, q_cur = MB.read_mge(MB.MGE_FILE)
    sig, q = MB.candidate_gaussians(s_cur, q_cur)
    nc = len(i_cur)
    d = MB.load_catalogue()
    f814 = d["ok"] & np.isfinite(d["m814"])
    fp = MB.footprint(d["x"][f814], d["y"][f814])
    core = d["ok"] & MB.in_core(fp, d["x"], d["y"])
    base = core & d["member"]
    ai = MB.area_integrals(fp, sig, q, i_cur)
    E = MB.REDGES
    lo, hi = E[:-1], E[1:]
    n22 = MB.ann_counts(d["r"], base & (d["m814"] < HST_LIM))
    nb = MB.ann_counts(d["r"], base & (d["m814"] < SEG_LIM))
    m_cur = ai["B"][:, :nc] @ i_cur
    res: dict = {"hst_lim": HST_LIM, "seg_lim": SEG_LIM}
    # HST rows
    hu = (lo >= HST_RANGE[0]) & (hi <= HST_RANGE[1]) & (ai["area"] > 0)
    eh = np.sqrt(n22 + (0.01 * n22) ** 2)
    rows_A, rows_b, tag = [ai["B"][hu] / eh[hu, None]], [n22[hu] / eh[hu]], ["hst"] * int(hu.sum())
    # JWST rows, scaled to HST density at 20-60"
    jt = Table.read(MB.JWST)
    jr, jd, je = (np.asarray(jt[c], float) for c in ("r_mean", "density", "e_density"))
    tie = (lo >= TIE_JW[0]) & (hi <= TIE_JW[1])
    jw_ann = np.array([np.mean(jd[(jr >= a) & (jr < b)]) if ((jr >= a) & (jr < b)).any() else np.nan for a, b in zip(lo, hi)])
    s_j = np.sum(n22[tie]) / np.sum(jw_ann[tie] * ai["area"][tie])
    ju = jr < JW_RMAX
    ej = np.hypot(je[ju], 0.01 * jd[ju]) * s_j
    rows_A.append(MB.circ_sb(jr[ju], sig, q) / ej[:, None])
    rows_b.append(jd[ju] * s_j / ej)
    tag += ["jwst"] * int(ju.sum())
    # Gaia rows (full annuli)
    d1 = json.loads((HERE / "gaia_dr4_check.json").read_text())
    gl, gh = G_EDGES[:-1], G_EDGES[1:]
    gm = np.sqrt(gl * gh)
    S, mfull, cs = (np.array(d1[k], float) for k in ("full_sum_P_G18", "full_mge_integral", "full_c_s"))
    kc = k_correction(gm, d1)
    C = S / (cs * kc)
    t2 = (gl >= 200) & (gh <= 300)
    h2 = (lo >= 200) & (hi <= 300)
    s_g = (np.sum(n22[h2]) / np.sum(m_cur[h2])) / (np.sum(C[t2]) / np.sum(mfull[t2]))
    gu = (gl >= 350) & (gh <= 1500)
    U = annulus_unit_integrals(gl[gu], gh[gu], sig, q)
    eg = np.hypot(np.sqrt(S[gu]) / (cs[gu] * kc[gu]), 0.03 * C[gu]) * s_g
    rows_A.append(U / eg[:, None])
    rows_b.append(C[gu] * s_g / eg)
    tag += ["gaia"] * int(gu.sum())
    # outer pseudo rows from the current MGE
    last = (gl >= 1200) & (gh <= 1500)
    s_o = float(C[last].sum() * s_g / mfull[last].sum())
    co = MB.circ_sb(OUTER_R, sig, q)
    tgt = s_o * (co[:, :nc] @ i_cur)
    rows_A.append(co / (0.05 * tgt)[:, None])
    rows_b.append(np.full(len(OUTER_R), 1 / 0.05))
    tag += ["outer"] * len(OUTER_R)
    A, b = np.vstack(rows_A), np.concatenate(rows_b)
    a, _ = nnls(A, b, maxiter=100 * len(sig))
    pull = A @ a - b
    tag = np.array(tag)
    res["fit"] = {t: {"chi2": float(np.sum(pull[tag == t] ** 2)), "n": int(np.sum(tag == t)),
                      "max_abs_pull": float(np.max(np.abs(pull[tag == t])))} for t in ("hst", "jwst", "gaia", "outer")}
    res["pulls"] = {t: pull[tag == t].tolist() for t in ("hst", "jwst", "gaia", "outer")}
    res["scales"] = {"s_jwst": float(s_j), "s_gaia": float(s_g), "s_outer": float(s_o)}
    res["k_correction"] = {"R": gm.tolist(), "k": kc.tolist(), "c_s": cs.tolist()}
    l_cur = np.sum(2 * np.pi * i_cur * q_cur * s_cur**2)
    I_r = a * l_cur / np.sum(2 * np.pi * a * q * sig**2)
    MB.write_mge(HERE / "mge" / "mge_refit.ecsv", I_r, sig, q,
                 "Refit number-density MGE (doc 21 D2): JWST < 20 arcsec, HST F814W < 22 counts 20-300 arcsec, Gaia DR4 "
                 "G < 18 with corrected completeness 350-1500 arcsec, current MGE beyond. For mge_pot AND mge_lum.")
    # segregation tracer relative to the refit
    m_ref = ai["B"] @ I_r
    w = (lo >= 150) & (hi <= 250)
    cnorm = float(nb[w].sum() / m_ref[w].sum())
    I_s, diag = MB.fit_bright_mge(nb, ai, I_r, sig, q, cnorm)
    MB.write_mge(HERE / "mge" / "mge_refit_seg.ecsv", I_s, sig, q,
                 f"Segregation tracer (doc 21 D2): F814W < {SEG_LIM:g} counts inside 350 arcsec, refit MGE shape beyond 300 "
                 "arcsec. For mge_lum only, with mge_pot = mge_refit.ecsv.")
    res["seg_fit"] = {k: v for k, v in diag.items() if k not in ("pull",)}
    res["seg_fit"]["pull"] = diag["pull"]
    # comparisons
    rc = np.geomspace(1.0, 3000.0, 80)
    cur_c = MB.circ_sb(rc, s_cur, q_cur) @ i_cur
    ref_c = MB.circ_sb(rc, sig, q) @ I_r
    seg_c = MB.circ_sb(rc, sig, q) @ I_s
    res["R_circ"] = rc.tolist()
    res["refit_over_current_circ"] = (ref_c / cur_c).tolist()
    res["seg_over_refit_circ"] = (seg_c / ref_c / np.mean((seg_c / ref_c)[(rc > 300) & (rc < 1000)])).tolist()
    rr = np.array([1, 2, 5, 10, 20, 50, 100, 200, 300, 500, 1000, 2000, 5000.0])
    lc, lr = MB.sph(i_cur, s_cur, q_cur), MB.sph(I_r, sig, q)
    res["M3d_ratio_refit_over_current"] = {"r_arcsec": rr.tolist(),
                                          "ratio": (MB.m_within(*lr, rr * MB.A2PC) / MB.m_within(*lc, rr * MB.A2PC)).tolist()}
    with np.errstate(invalid="ignore", divide="ignore"):
        res["hst_data_over_refit"] = (n22 / m_ref / (n22[w].sum() / m_ref[w].sum())).tolist()
        res["hst_data_over_current"] = (n22 / m_cur / (n22[w].sum() / m_cur[w].sum())).tolist()
        res["bright_data_over_refit"] = (nb / m_ref / cnorm).tolist()
    res["redges"] = E.tolist()
    res["total_L_check"] = float(np.sum(2 * np.pi * I_r * q * sig**2) / l_cur)
    (HERE / "refit_results.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res["fit"]), "\nscales", res["scales"], "\nM3d ratio", np.round(res["M3d_ratio_refit_over_current"]["ratio"], 3),
          "\n=== REFIT_MGE COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
