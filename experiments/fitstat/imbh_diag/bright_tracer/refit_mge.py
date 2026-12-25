#!/usr/bin/env python3
"""Doc 21, test D2: refit the omega Cen number-density MGE with HST star counts at 20-300" (used for BOTH mge_pot and
mge_lum), and a segregation tracer (mge_lum only) = refit x the measured bright/all ratio.

Why: the HST F814W < 22 counts and the current MGE differ in shape (HST / MGE 1.13 inside 100", 0.9 at 300-350";
doc 21 section 1). The refit takes the HST shape at 20-300". It does NOT assume a cause: the D1 verdict (DR4 completeness
curve too steep) is pending, so the default uses the numdens c_s as it is. --kcorr d1 adds the D1-based correction as a
bracket only (outputs with suffix _kd1).

Data (units: HST F814W < 22 counts):
  JWST   R < 20"   completeness-corrected profile (numdens), scaled to HST at 20-60" (HST < 22 follows JWST within 4%);
  HST    20-300"   oMEGACat F814W < 22, PM members, F814W footprint (measure_bright_density machinery); Poisson + 1%;
  Gaia   350-1500" DR4 G < 18 sum P / (c_s x k), k = 1 (default) or, with --kcorr d1, the D1 corr/HST ratio at
                   225-350" decaying log-linearly from k(337") to 1 at 900"; scaled to HST at 200-300" through the current MGE; Poisson + 3%;
         --gaia sea: unique DR4 counts incl. SEA sources / HST-matched completeness (gaia_dr4_unique.json) instead;
  outer  1500-5000" the current MGE (Gaia G < 20 / S8, unchanged), scaled at 1200-1500"; 5%.
Fit: NNLS amplitudes of the candidate Gaussians (current 14 sigma/q + 6 added, as the bright MGE); total luminosity
set equal to the current MGE. The refit is more concentrated, so at fixed ml the inner mass rises (v1: +11-24% inside
200") and every frozen model would be too hot whatever the tracer; ml_rescale therefore gives one factor per frozen
model that keeps its isotropic-Jeans dispersion profile (weights: F814W < 18.5 annuli errors) as close as possible.
Segregation tracer: F814W < 18.5 counts at 0-350" + (scale x refit) beyond 300" (measure_bright_density.fit_bright_mge
with the refit as reference); S(R) = tracer / refit is reported.
Outputs (HERE): mge/mge_refit.ecsv, mge/mge_refit_seg.ecsv, refit_results.json (suffix _kd1, _sea, _sea<G>).
Run: run_bright_tracer.sh refit (ENV_mkl, PYTHONPATH as measure; 1 core, < 12 GB, a few minutes).
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from astropy.table import Table
from scipy.optimize import minimize_scalar, nnls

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


def ml_rescale(lum_cur, lum_new):
    """Per frozen model: factor f on ml minimising sum ((sigma_new(f) - sigma_cur) / e)^2, isotropic Jeans."""
    kin = json.loads((HERE / "bright_results.json").read_text())["kin"]["lt18.5"]
    R = np.array([k["R_med"] for k in kin]) * MB.A2PC
    e = np.array([k["e_sigma_iso"] for k in kin])
    snap = Table.read(MB.T3.HERE / "grid_v3_selected_rows.ecsv")
    out = {}
    for row in snap:
        ml, m_cur = float(row["ml"]), MB.potential_mass(row, lum_cur)
        s_cur = MB.sigma_p(lum_cur, m_cur, R)
        star = ml * MB.m_within(*lum_new, MB.RR)
        a2 = MB.sigma_p(lum_new, star, R) ** 2  # sigma^2 is linear in the mass
        b2 = MB.sigma_p(lum_new, m_cur - ml * MB.m_within(*lum_cur, MB.RR), R) ** 2
        cost = lambda f: float(np.sum(((np.sqrt(f * a2 + b2) - s_cur) / e) ** 2))  # noqa: E731, B023
        f = float(minimize_scalar(cost, bounds=(0.5, 1.5), method="bounded").x)
        assert 0.51 < f < 1.49, f"ml factor at its bound: {f}"
        out[str(row["directory"]).strip()] = {"f": f, "ml_grid_v3": ml, "ml_new": f * ml, "chi2_f1": cost(1.0), "chi2_best": cost(f),
                                              "sigma_ratio": (np.sqrt(f * a2 + b2) / s_cur).tolist()}
    return {"R_arcsec": (R / MB.A2PC).tolist(), "models": out}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kcorr", choices=("none", "d1"), default="none")
    ap.add_argument("--gaia", choices=("cs", "sea"), default="cs")
    ap.add_argument("--glim", default="best", help="with --gaia sea: G limit in gaia_dr4_unique.json, or 'best'")
    args = ap.parse_args()
    kcorr, use_sea = args.kcorr, args.gaia == "sea"
    assert not (use_sea and kcorr == "d1"), "the D1 k(R) corrects c_s; it does not apply to the SEA counts"
    tag_k = "" if kcorr == "none" else "_kd1"
    if use_sea:
        uq = json.loads((HERE / "gaia_dr4_unique.json").read_text())
        glim = uq["glim_best"] if args.glim == "best" else args.glim
        assert np.allclose(uq["edges"], G_EDGES)
        tag_k = "_sea" if args.glim == "best" else f"_sea{glim}"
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
    res: dict = {"kcorr": kcorr, "gaia": args.gaia, "glim": glim if use_sea else "18", "hst_lim": HST_LIM, "seg_lim": SEG_LIM}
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
    kc = k_correction(gm, d1) if kcorr == "d1" else np.ones_like(gm)
    if use_sea:
        S, cs = np.array(uq["limits"][glim]["N"], float), np.array(uq["limits"][glim]["c"], float)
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
    with np.errstate(invalid="ignore"):
        res["gaia_data_over_fit"] = {"R": gm[gu].tolist(), "ratio": (C[gu] * s_g / (U @ a)).tolist()}
    # level of the Gaia rows if it is tied at another radius (the junction systematic)
    res["gaia_tie_alternatives"] = {}
    for r1, r2 in ((150, 250), (250, 350)):
        tg, th = (gl >= r1) & (gh <= r2), (lo >= r1) & (hi <= r2)
        res["gaia_tie_alternatives"][f"{r1}-{r2}"] = float((np.sum(n22[th]) / np.sum(m_cur[th])) / (np.sum(C[tg]) / np.sum(mfull[tg])) / s_g)
    res["scales"] = {"s_jwst": float(s_j), "s_gaia": float(s_g), "s_outer": float(s_o)}
    res["k_correction"] = {"R": gm.tolist(), "k": kc.tolist(), "c_s": cs.tolist()}
    l_cur = np.sum(2 * np.pi * i_cur * q_cur * s_cur**2)
    I_r = a * l_cur / np.sum(2 * np.pi * a * q * sig**2)
    MB.write_mge(HERE / "mge" / f"mge_refit{tag_k}.ecsv", I_r, sig, q,
                 "Refit number-density MGE (doc 21 D2): JWST < 20 arcsec, HST F814W < 22 counts 20-300 arcsec, Gaia DR4 "
                 f"G < {res['glim']} ({'incl. SEA / HST-matched c' if use_sea else f'/ c_s, kcorr={kcorr}'}) 350-1500 arcsec, current MGE beyond.", "Use as mge_pot AND mge_lum.")
    # DYNAMITE takes the viewing angles from the flattest mge_pot Gaussian: it must survive the NNLS (write_mge drops I ~ 0)
    q_kept = q[I_r > 1e-6 * I_r.max()].min()
    assert np.isclose(q_kept, q_cur.min()), f"flattest Gaussian lost ({q_kept} vs {q_cur.min()}): viewing angles would change"
    # segregation tracer relative to the refit
    m_ref = ai["B"] @ I_r
    w = (lo >= 150) & (hi <= 250)
    cnorm = float(nb[w].sum() / m_ref[w].sum())
    I_s, diag = MB.fit_bright_mge(nb, ai, I_r, sig, q, cnorm)
    MB.write_mge(HERE / "mge" / f"mge_refit_seg{tag_k}.ecsv", I_s, sig, q,
                 f"Segregation tracer (doc 21 D2): F814W < {SEG_LIM:g} counts inside 350 arcsec, refit MGE shape beyond 300 "
                 "arcsec.", f"Use as mge_lum only, with mge_pot = mge_refit{tag_k}.ecsv.")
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
    res["ml_rescale"] = ml_rescale(lc, lr)
    with np.errstate(invalid="ignore", divide="ignore"):
        res["hst_data_over_refit"] = (n22 / m_ref / (n22[w].sum() / m_ref[w].sum())).tolist()
        res["hst_data_over_current"] = (n22 / m_cur / (n22[w].sum() / m_cur[w].sum())).tolist()
        res["bright_data_over_refit"] = (nb / m_ref / cnorm).tolist()
    res["redges"] = E.tolist()
    res["total_L_check"] = float(np.sum(2 * np.pi * I_r * q * sig**2) / l_cur)
    (HERE / f"refit_results{tag_k}.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res["fit"]), "\nscales", res["scales"], "\nM3d ratio", np.round(res["M3d_ratio_refit_over_current"]["ratio"], 3),
          "\nml factors", [round(m["f"], 3) for m in res["ml_rescale"]["models"].values()],
          f"\n=== REFIT_MGE COMPLETE (gaia={args.gaia} G<{res['glim']} kcorr={kcorr}) ===", flush=True)


if __name__ == "__main__":
    main()
