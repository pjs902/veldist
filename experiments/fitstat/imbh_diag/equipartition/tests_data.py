#!/usr/bin/env python3
"""Doc 20, data-level tests T1-T3 (no dynamical model) and the pre-registered bias predictions for T4-T6.

Node only, one process (< 12 GB). PYTHONPATH as run_equipartition.sh. Writes tests_data.json and figs/fig20_t{1,2,3}.*.

T1  above-turnoff null: F814W < 16 (RGB) vs 16-17.5 (SGB/turnoff), both ~0.78 Msun; per annulus the dispersion ratio
    (same profile-scaled ML fit as measure_equipartition). Prediction: 1 within errors (isochrone: 0.999).
T2  aperture level: veldist moments of the production all-magnitude HST pack minus the cut18.5 pack (sigma_R, sigma_T,
    mean rotation, from the built PM_2dhist histograms; no new fits) against the shift predicted from eta_R(R),
    eta_T(R), the measured faint-star rotation excess and each aperture's star list. Radial-bin means + residual chi2.
T3  cross-dataset: profile-scaled ML dispersion of HST all-magnitude, HST F814W < 18.5 and Gaia DR4 (the production Gaia
    PM input, same transform as rebuild_gaia_pm_gg, star level) in annuli where both exist (300-450").
    Prediction: HST cut18.5 / Gaia = 1, HST all / Gaia = 1 + delta_all (~3%).
P   predicted bias chi2 (as doc 20 section 4) for the model-level test packs: faint19.5, nmatch18.5 (all-star
    dispersion bias at cut18.5 star counts), rescale (eta uncertainty only).
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

import measure_equipartition as ME
import rebuild_gaia_pm_gg as RG

T3 = ME.T3
HERE = ME.HERE
PROD_NPZ = ME.W / "dr4std/pack_v2_gg_floor/hst_veldist_pm_2dhist.npz"
CUT_NPZ = T3.HERE / "cut18.5/pack/hst_veldist_pm_2dhist.npz"
CUT = 18.5
RB = [0, 10, 20, 30, 50, 75, 100, 150, 200, 300, 1e4]


def group_ratio(d, prof, sel_a, sel_b, redges):
    out = []
    pr = prof(d["r"])
    for lo, hi in zip(redges[:-1], redges[1:]):
        inr = (d["r"] >= lo) & (d["r"] < hi)
        a, b = inr & sel_a, inr & sel_b
        if a.sum() < 100 or b.sum() < 100:
            continue
        fa, fb = ME.fit(d["v"][a], d["c"][a], pr[a]), ME.fit(d["v"][b], d["c"][b], pr[b])
        out.append({"R": [lo, hi], "n_a": int(a.sum()), "n_b": int(b.sum()),
                    **{f"lnratio_{k}": float(fa[f"ln_a{k}"] - fb[f"ln_a{k}"]) for k in ("R", "T")},
                    **{f"e_lnratio_{k}": float(np.hypot(fa[f"e_ln_a{k}"], fb[f"e_ln_a{k}"])) for k in ("R", "T")}})
    return out


def t1(d, prof, mass):
    rows = group_ratio(d, prof, d["m814"] < 16.0, (d["m814"] >= 16.0) & (d["m814"] < 17.5), ME.REDGES)
    pred = float(np.log((np.median(mass(d["m814"][d["m814"] < 16])) / np.median(mass(d["m814"][(d["m814"] >= 16) & (d["m814"] < 17.5)])))) * -0.09)
    y = np.array([r[f"lnratio_{k}"] for r in rows for k in ("R", "T")])
    e = np.array([r[f"e_lnratio_{k}"] for r in rows for k in ("R", "T")])
    w = 1 / e**2
    mean = float(np.sum(w * y) / np.sum(w))
    return {"annuli": rows, "pred_lnratio_eta0.09": pred, "weighted_mean_lnratio": mean, "e_weighted_mean": float(1 / np.sqrt(w.sum())),
            "chi2_vs_pred": float(np.sum(((y - pred) / e) ** 2)), "dof": int(len(y))}


def pack_moments(npz):
    """Per aperture: sigma_R, sigma_T, mean v_T from the histogram (x-East pack frame, as R0's rotation-sign check)."""
    z = np.load(npz, allow_pickle=True)
    h = np.asarray(z["PM_2dhist"], float)
    w = h / h.sum(axis=(1, 2), keepdims=True)
    k = h.shape[1]
    c1 = np.linspace(-float(z["vxrange"]), float(z["vxrange"]), 2 * k + 1)[1::2]
    c2 = np.linspace(-float(z["vyrange"]), float(z["vyrange"]), 2 * k + 1)[1::2]
    m1, m2 = np.sum(w * c1[None, :, None], (1, 2)), np.sum(w * c2[None, None, :], (1, 2))
    d1, d2 = c1[None, :, None] - m1[:, None, None], c2[None, None, :] - m2[:, None, None]
    c11, c22, c12 = np.sum(w * d1 * d1, (1, 2)), np.sum(w * d2 * d2, (1, 2)), np.sum(w * d1 * d2, (1, 2))
    pa = np.radians(ME.R0.PA_KIN)
    mm = np.array([[np.sin(pa), -np.cos(pa)], [np.cos(pa), np.sin(pa)]])  # (m1, m2) -> (v_x, v_y), as R0's check
    xb, yb = np.asarray(z["xbin"], float), np.asarray(z["ybin"], float)
    rb = np.hypot(xb, yb)
    cx, cy = xb / rb, yb / rb
    p = np.stack([np.stack([cx, cy], -1), np.stack([-cy, cx], -1)], 1)
    a = p @ mm[None]
    cov = np.stack([np.stack([c11, c12], -1), np.stack([c12, c22], -1)], 1)
    crt = a @ cov @ np.transpose(a, (0, 2, 1))
    mrt = np.einsum("nij,nj->ni", a, np.c_[m1, m2])
    return {"R": rb, "sR": np.sqrt(crt[:, 0, 0]), "sT": np.sqrt(crt[:, 1, 1]), "vT": mrt[:, 1],
            "n": np.asarray(z["nstarbin"], float)}


def predicted_aperture(d, mass, m_ref, eq, tp):
    ap = ME.aperture_of(tp, d["x"], d["y"])
    ms = mass(d["m814"])
    out = {}
    for comp in ("R", "T"):
        e = eq["eta_prod"][f"eta_R_{comp}"]
        lnr2 = -2 * ME.eta_of_r(d["r"], e["e0"], e["e1"]) * np.log(np.minimum(ms, m_ref) / m_ref)
        lnr2 = np.where(np.isfinite(lnr2), lnr2, 0.0)
        r2 = np.exp(lnr2)
        keep = d["m814"] < CUT
        s_all = np.bincount(ap, r2, tp["n_ap"]) / np.bincount(ap, minlength=tp["n_ap"])
        s_cut = np.bincount(ap[keep], r2[keep], tp["n_ap"]) / np.maximum(np.bincount(ap[keep], minlength=tp["n_ap"]), 1)
        out[f"dln_s{comp}"] = 0.5 * np.log(s_all / s_cut)
    # rotation: faint (F814W >= 18.5) minus reference mean v_T per annulus (sign: along the rotation), x aperture fraction
    drot = []
    for a in eq["ratios_prod_base"]:
        sgn = np.sign(a["ref"]["mu_T"])
        b = [q for q in a["bins"] if q["bin"][0] >= CUT]
        if not b:
            continue
        w = np.array([1 / q["e_d_mu_T"] ** 2 for q in b])
        drot.append((0.5 * (a["R"][0] + min(a["R"][1], 600)), sgn * float(np.sum(w * [q["d_mu_T"] for q in b]) / w.sum())))
    drot = np.array(drot)
    rap = np.hypot(tp["xc"], tp["yc"])
    f_faint = np.bincount(ap[d["m814"] >= CUT], minlength=tp["n_ap"]) / np.bincount(ap, minlength=tp["n_ap"])
    out["d_vrot"] = f_faint * np.interp(rap, drot[:, 0], drot[:, 1])
    out["n_all"] = np.bincount(ap, minlength=tp["n_ap"]).astype(float)
    out["n_cut"] = np.bincount(ap[d["m814"] < CUT], minlength=tp["n_ap"]).astype(float)
    return out


def t2(d, mass, m_ref, eq, tp):
    pa, pc = pack_moments(PROD_NPZ), pack_moments(CUT_NPZ)
    assert np.allclose(pa["R"], pc["R"]), "aperture geometry differs between packs"
    pr = predicted_aperture(d, mass, m_ref, eq, tp)
    dr = np.abs(np.hypot(tp["xc"], tp["yc"]) - pa["R"])
    assert np.median(dr) < 2.0, f"template / pack aperture order mismatch (median |dR| = {np.median(dr):.2f})"
    rot_sign = np.sign(np.median(pa["vT"][pa["R"] > 150]))
    real = {"dln_sR": np.log(pa["sR"] / pc["sR"]), "dln_sT": np.log(pa["sT"] / pc["sT"]),
            "d_vrot": rot_sign * (pa["vT"] - pc["vT"])}
    out = {"per_aperture": {"R": pa["R"].tolist(), **{f"real_{k}": v.tolist() for k, v in real.items()},
                            **{f"pred_{k}": pr[k].tolist() for k in real}, "n_all": pr["n_all"].tolist(),
                            "n_cut": pr["n_cut"].tolist()}}
    rows = []
    for lo, hi in zip(RB[:-1], RB[1:]):
        s = (pa["R"] >= lo) & (pa["R"] < hi)
        if s.sum() < 3:
            continue
        row = {"R": [lo, hi], "n_ap": int(s.sum())}
        for k in real:
            r_, p_ = real[k][s], pr[k][s]
            row[k] = {"real": float(r_.mean()), "e_real": float(r_.std(ddof=1) / np.sqrt(s.sum())), "pred": float(p_.mean())}
        rows.append(row)
    out["radial"] = rows
    for k in real:
        z = np.array([(q[k]["real"] - q[k]["pred"]) / q[k]["e_real"] for q in rows])
        x, y, e = (np.array([q[k][f] for q in rows]) for f in ("pred", "real", "e_real"))
        out[f"chi2_{k}"] = {"chi2": float(np.sum(z**2)), "dof": int(len(z)),
                            "slope_real_on_pred": float(np.sum(x * y / e**2) / np.sum(x * x / e**2)),
                            "e_slope": float(1 / np.sqrt(np.sum(x * x / e**2)))}
    return out


def gaia_stars():
    from veldist.calibration2d import KMS_PER_MASYR

    cat = pd.read_csv(ME.GAIA)
    m = np.isfinite(cat["pmra"]) & np.isfinite(cat["pmdec"]) & np.isfinite(cat["g_mag"]) & (cat["pmrae"] > 0) & (cat["pmdece"] > 0)
    cat = cat.loc[m].reset_index(drop=True)
    ra, dec = np.radians(cat["ra"].to_numpy(float)), np.radians(cat["dec"].to_numpy(float))
    ra0, dec0 = np.radians(RG.RA0_DEG), np.radians(RG.DEC0_DEG)
    r0 = (10800.0 / np.pi) * 60.0
    xc = -r0 * np.cos(dec) * np.sin(ra - ra0)
    yc = r0 * (np.sin(dec) * np.cos(dec0) - np.cos(dec) * np.sin(dec0) * np.cos(ra - ra0))
    j00, j01 = -np.cos(ra0 - ra), -np.sin(dec) * np.sin(ra0 - ra)
    j10 = np.sin(dec0) * np.sin(ra - ra0)
    j11 = np.cos(dec) * np.cos(dec0) + np.sin(dec) * np.sin(dec0) * np.cos(ra0 - ra)
    pmra, pmdec = cat["pmra"].to_numpy(float), cat["pmdec"].to_numpy(float)
    pmx = j00 * pmra + j01 * pmdec - (-RG.MU_RA0) + RG.V_SYS_LOS * (xc / r0) / KMS_PER_MASYR
    pmy = j10 * pmra + j11 * pmdec - RG.MU_DEC0 + RG.V_SYS_LOS * (yc / r0) / KMS_PER_MASYR
    sxx, syy = cat["pmrae"].to_numpy(float) ** 2, cat["pmdece"].to_numpy(float) ** 2
    sxy = cat["pmcorr"].to_numpy(float) * np.sqrt(sxx * syy)
    cxx = j00**2 * sxx + 2 * j00 * j01 * sxy + j01**2 * syy
    cyy = j10**2 * sxx + 2 * j10 * j11 * sxy + j11**2 * syy
    cxy = j00 * j10 * sxx + (j00 * j11 + j01 * j10) * sxy + j01 * j11 * syy
    pa = np.radians(RG.PA_KIN)
    ux, uy = -np.sin(pa), np.cos(pa)
    k2 = KMS_PER_MASYR**2
    cov = np.zeros((len(pmx), 2, 2))
    cov[:, 0, 0] = (ux**2 * cxx + 2 * ux * uy * cxy + uy**2 * cyy) * k2
    cov[:, 1, 1] = (uy**2 * cxx - 2 * ux * uy * cxy + ux**2 * cyy) * k2
    cov[:, 0, 1] = cov[:, 1, 0] = (-ux * uy * cxx + (ux**2 - uy**2) * cxy + ux * uy * cyy) * k2
    st = {"x": xc, "y": yc, "pm1": (ux * pmx + uy * pmy) * KMS_PER_MASYR, "pm2": (-uy * pmx + ux * pmy) * KMS_PER_MASYR, "cov": cov}
    r, v, c = ME.polar(st)
    return {"r": r, "v": v, "c": c, "G": cat["g_mag"].to_numpy(float)}


def t3(d, prof, annuli=((300, 340), (340, 380), (380, 450), (450, 600)), groups=(("hst_all", None), ("hst_cut18.5", CUT))):
    g = gaia_stars()
    pr_h, pr_g = prof(d["r"]), prof(g["r"])
    rows = []
    for lo, hi in annuli:
        sh, sg = (d["r"] >= lo) & (d["r"] < hi), (g["r"] >= lo) & (g["r"] < hi)
        if sh.sum() < 100 or sg.sum() < 100:
            continue
        fits = {"gaia": ME.fit(g["v"][sg], g["c"][sg], pr_g[sg])}
        for name, lim in groups:
            s = sh if lim is None else sh & (d["m814"] < lim)
            fits[name] = ME.fit(d["v"][s], d["c"][s], pr_h[s])
        row = {"R": [lo, hi], "n": {k: f["n"] for k, f in fits.items()},
               "gaia_G_median": float(np.median(g["G"][sg])),
               "gaia_err_median_kms": float(np.median(np.sqrt(g["c"][sg][:, 0, 0] + g["c"][sg][:, 1, 1]) / np.sqrt(2)))}
        for name, _ in groups:
            for k in ("R", "T"):
                row[f"lnratio_{name}_gaia_{k}"] = float(fits[name][f"ln_a{k}"] - fits["gaia"][f"ln_a{k}"])
                row[f"e_{name}_gaia_{k}"] = float(np.hypot(fits[name][f"e_ln_a{k}"], fits["gaia"][f"e_ln_a{k}"]))
        rows.append(row)
    return rows


def predictions(d, mass, m_ref, eq, tp):
    """Bias chi2 (doc 20 section 4 machinery) for the T4-T6 packs, before any re-solve."""
    ap = ME.aperture_of(tp, d["x"], d["y"])
    rap = np.hypot(tp["xc"], tp["yc"])
    ms = mass(d["m814"])
    e = eq["eta_prod"]["eta_R_RT"]
    out = {}
    # faint19.5: stars >= 19.5 only (fallback to all stars if < 10)
    fmag = np.where(d["m814"] >= 19.5, d["m814"], np.inf)
    keep_mag = np.where(np.isfinite(fmag), 0.0, np.inf)  # kept stars get mag 0 < cut
    delta, n, fb = ME.aperture_bias(ap, d["r"], keep_mag, ms, m_ref, tp["n_ap"], e["e0"], e["e1"], 1.0)
    out["faint19.5"] = {"n_stars": int(np.isfinite(fmag).sum()), "n_fallback": int(fb.sum()), **ME.chi2_of(delta, n, rap)}
    da, na, _ = ME.aperture_bias(ap, d["r"], d["m814"], ms, m_ref, tp["n_ap"], e["e0"], e["e1"], np.inf)
    nc = np.bincount(ap[d["m814"] < CUT], minlength=tp["n_ap"])
    out["nmatch18.5"] = {"n_stars": int(nc.sum()), **ME.chi2_of(da, nc.astype(float), rap)}
    out["prod"] = {"n_stars": int(na.sum()), **ME.chi2_of(da, na, rap)}
    out["rescale_eta_uncertainty_chi2_shape_16_50_84"] = eq["rescale_residual_chi2_shape_pct_16_50_84"]
    return out


def figures(res):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = HERE / "figs"
    out.mkdir(exist_ok=True)

    def save(fig, name):
        fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
        fig.savefig(out / f"{name}.png", bbox_inches="tight")
        plt.close(fig)

    # T1
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    rows = res["T1"]["annuli"]
    rr = np.array([np.sqrt(max(r["R"][0], 3) * min(r["R"][1], 600)) for r in rows])
    for k, col, mk, dx in (("R", "#1b76d2", "o", 0.96), ("T", "#dc8969", "s", 1.04)):
        y = np.exp([r[f"lnratio_{k}"] for r in rows])
        ax.errorbar(rr * dx, y, y * np.array([r[f"e_lnratio_{k}"] for r in rows]), color=col, marker=mk, ls="none", ms=6,
                    label={"R": "radial", "T": "tangential"}[k])
    ax.axhline(1, color="0.5", ls=":", lw=1)
    ax.set_xscale("log")
    ax.set_xticks([10, 30, 100, 300])
    ax.set_xticklabels(["10", "30", "100", "300"])
    ax.set_xlabel(r"$R$ (arcsec)")
    ax.set_ylabel(r"$\sigma(F814W<16)/\sigma(16\le F814W<17.5)$")
    ax.grid(ls="--", alpha=0.3)
    ax.legend(fontsize=14)
    save(fig, "fig20_t1_turnoff_null")
    # T2
    pa = res["T2"]["per_aperture"]
    fig, axs = plt.subplots(1, 3, figsize=(18, 5.4))
    for i, (k, lab, scale) in enumerate((("dln_sR", r"$\Delta\ln\sigma_R$ (\%)", 100), ("dln_sT", r"$\Delta\ln\sigma_T$ (\%)", 100),
                                         ("d_vrot", r"$\Delta v_{\rm rot}$ (km\,s$^{-1}$)", 1))):
        ax = axs[i]
        ax.plot(pa["R"], scale * np.array(pa[f"real_{k}"]), ".", color="0.6", ms=3, mew=0, alpha=0.5, label="aperture")
        rows = res["T2"]["radial"]
        rr = np.array([np.sqrt(max(r["R"][0], 3) * min(r["R"][1], 600)) for r in rows])
        ax.errorbar(rr, [scale * r[k]["real"] for r in rows], [scale * r[k]["e_real"] for r in rows], color="k", marker="o",
                    ls="none", ms=6, label="realised (bin mean)")
        ax.plot(rr, [scale * r[k]["pred"] for r in rows], "s-", color="#1b76d2", ms=6, label="predicted")
        ax.axhline(0, color="0.5", ls=":", lw=1)
        ax.set_xscale("log")
        ax.set_xticks([10, 30, 100, 300])
        ax.set_xticklabels(["10", "30", "100", "300"])
        ax.set_xlabel(r"aperture $R$ (arcsec)")
        ax.set_ylabel(lab)
        ax.grid(ls="--", alpha=0.3)
        ax.text(0.04, 0.93, f"({'abc'[i]})", transform=ax.transAxes)
        lo, hi = np.percentile(scale * np.array(pa[f"real_{k}"]), [2, 98])
        ax.set_ylim(min(lo, -0.5 * abs(hi)), hi)
    axs[2].legend(fontsize=12, loc="lower right")
    save(fig, "fig20_t2_aperture_shift")
    # T3
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    rows = res["T3"]
    rr = np.array([0.5 * (r["R"][0] + r["R"][1]) for r in rows])
    for name, col, mk, dx in (("hst_all", "#dc8969", "s", 0.99), ("hst_cut18.5", "k", "o", 1.01)):
        for k, fill in (("R", "full"), ("T", "none")):
            y = np.exp([r[f"lnratio_{name}_gaia_{k}"] for r in rows])
            lab = {"hst_all": "HST all", "hst_cut18.5": r"HST $F814W<18.5$"}[name] + {"R": " (radial)", "T": " (tangential)"}[k]
            ax.errorbar(rr * dx * (1.0 if k == "R" else 1.02), y, y * np.array([r[f"e_{name}_gaia_{k}"] for r in rows]),
                        color=col, marker=mk, fillstyle=fill, ls="none", ms=7, label=lab)
    ax.axhline(1, color="0.5", ls=":", lw=1)
    ax.set_xlabel(r"$R$ (arcsec)")
    ax.set_ylabel(r"$\sigma_{\rm HST}/\sigma_{\rm Gaia}$")
    ax.grid(ls="--", alpha=0.3)
    ax.legend(fontsize=12, ncol=2)
    save(fig, "fig20_t3_hst_vs_gaia")


def ridge_mask(d, width=0.08):
    """Stars within +-width mag of the median F606W-F814W ridge (0.25-mag bins) among F814W < 17.5: drops HB stars,
    blends and most field stars from the above-turnoff groups."""
    col = d["m606"] - d["m814"]
    keep = np.zeros(len(col), bool)
    for lo in np.arange(12.0, 17.5, 0.25):
        s = (d["m814"] >= lo) & (d["m814"] < lo + 0.25) & np.isfinite(col)
        if s.sum() >= 20:
            keep[s] = np.abs(col[s] - np.median(col[s])) < width
    return keep


def t1b_t3b(d, prof, mass):
    """Follow-ups (2026-12-21): T1b = T1 on the colour ridge only; T3b = HST vs Gaia at 30-340", where the Gaia PM input
    (veldist_input_dr4, not the R > 300" production Gaia pack) has ~3,500 stars, adding the mass-matched HST F814W < 17.5."""
    rg = ridge_mask(d)
    rows = group_ratio(d, prof, rg & (d["m814"] < 16.0), rg & (d["m814"] >= 16.0) & (d["m814"] < 17.5), ME.REDGES)
    y = np.array([r[f"lnratio_{k}"] for r in rows for k in ("R", "T")])
    e = np.array([r[f"e_lnratio_{k}"] for r in rows for k in ("R", "T")])
    w = 1 / e**2
    out = {"T1b": {"annuli": rows, "n_ridge_lt17.5": int((rg & (d["m814"] < 17.5)).sum()),
                   "n_all_lt17.5": int((d["m814"] < 17.5).sum()),
                   "weighted_mean_lnratio": float(np.sum(w * y) / w.sum()), "e_weighted_mean": float(1 / np.sqrt(w.sum())),
                   "chi2_vs_0": float(np.sum(y**2 * w)), "dof": int(len(y)),
                   "median_mag": [float(np.median(d["m814"][rg & (d["m814"] < 16)])),
                                  float(np.median(d["m814"][rg & (d["m814"] >= 16) & (d["m814"] < 17.5)]))]}}
    out["T3b"] = t3(d, prof, annuli=((30, 100), (100, 200), (200, 340)),
                    groups=(("hst_all", None), ("hst_cut18.5", CUT), ("hst_lt17.5", ME.REF_MAG)))
    return out


def followup_figure(res):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    fig, axs = plt.subplots(1, 2, figsize=(14, 5.4))
    rows = res["T1b"]["annuli"]
    rr = np.array([np.sqrt(max(r["R"][0], 3) * min(r["R"][1], 600)) for r in rows])
    for k, col, mk, dx in (("R", "#1b76d2", "o", 0.96), ("T", "#dc8969", "s", 1.04)):
        y = np.exp([r[f"lnratio_{k}"] for r in rows])
        axs[0].errorbar(rr * dx, y, y * np.array([r[f"e_lnratio_{k}"] for r in rows]), color=col, marker=mk, ls="none", ms=6,
                        label={"R": "radial", "T": "tangential"}[k])
    axs[0].set_ylabel(r"$\sigma_{\rm RGB}/\sigma_{\rm SGB}$ (colour ridge)")
    rows = res["T3b"]
    rr = np.array([np.sqrt(r["R"][0] * r["R"][1]) for r in rows])
    for name, col, mk, dx, lab in (("hst_lt17.5", "k", "o", 0.95, r"HST $F814W<17.5$"), ("hst_cut18.5", "#1b76d2", "D", 1.0,
                                   r"HST $F814W<18.5$"), ("hst_all", "#dc8969", "s", 1.05, "HST all")):
        y = np.array([0.5 * (r[f"lnratio_{name}_gaia_R"] + r[f"lnratio_{name}_gaia_T"]) for r in rows])
        e = np.array([0.5 * np.hypot(r[f"e_{name}_gaia_R"], r[f"e_{name}_gaia_T"]) for r in rows])
        axs[1].errorbar(rr * dx, np.exp(y), np.exp(y) * e, color=col, marker=mk, ls="none", ms=7, label=lab)
    axs[1].set_ylabel(r"$\sigma_{\rm HST}/\sigma_{\rm Gaia}$ (mean of R, T)")
    for i, ax in enumerate(axs):
        ax.axhline(1, color="0.5", ls=":", lw=1)
        ax.set_xscale("log")
        ax.set_xticks([30, 100, 300])
        ax.set_xticklabels(["30", "100", "300"])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel(r"$R$ (arcsec)")
        ax.grid(ls="--", alpha=0.3)
        ax.text(0.04, 0.05, f"({'ab'[i]})", transform=ax.transAxes)
    axs[0].legend(fontsize=13, loc="upper center", ncol=2)
    axs[0].set_ylim(0.88, 1.18)
    axs[1].legend(fontsize=13, loc="upper center", ncol=3, handletextpad=0.2)
    axs[1].set_ylim(0.955, 1.08)
    axs[1].set_yticks([0.96, 0.98, 1.0, 1.02, 1.04, 1.06])
    out = HERE / "figs"
    fig.savefig(out / "fig20_t1b_t3b.pdf", bbox_inches="tight")
    fig.savefig(out / "fig20_t1b_t3b.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    eq = json.loads((HERE / "equip_results.json").read_text())
    if "--followup-plot" in sys.argv:
        followup_figure(json.loads((HERE / "tests_followup.json").read_text()))
        return
    if "--followup" in sys.argv:
        ph = np.load(ME.PHOT)
        d = ME.load("prod", ph, np.load(T3.F814W_NPZ)["mag"])
        mass, _ = ME.mass_model(d["m606"], d["m814"], d["r"])
        prof, _ = ME.profile(d["r"], d["v"], d["c"])
        res = t1b_t3b(d, prof, mass)
        print(json.dumps(res, indent=1, default=float), flush=True)
        (HERE / "tests_followup.json").write_text(json.dumps(res, indent=1, default=float))
        followup_figure(res)
        print("=== TESTS_FOLLOWUP COMPLETE ===", flush=True)
        return
    ph = np.load(ME.PHOT)
    tp = ME.template()
    d = ME.load("prod", ph, np.load(T3.F814W_NPZ)["mag"])
    mass, _ = ME.mass_model(d["m606"], d["m814"], d["r"])
    m_ref = float(mass(ME.REF_MAG))
    prof, _ = ME.profile(d["r"], d["v"], d["c"])
    res = {"P": predictions(d, mass, m_ref, eq, tp)}
    print("predictions:", json.dumps(res["P"], indent=1), flush=True)
    res["T1"] = t1(d, prof, mass)
    print("T1:", json.dumps({k: v for k, v in res["T1"].items() if k != "annuli"}), flush=True)
    res["T2"] = t2(d, mass, m_ref, eq, tp)
    print("T2:", json.dumps({k: v for k, v in res["T2"].items() if k.startswith("chi2")}), flush=True)
    res["T3"] = t3(d, prof)
    print("T3:", json.dumps(res["T3"], indent=1), flush=True)
    (HERE / "tests_data.json").write_text(json.dumps(res, indent=1, default=float))
    figures(res)
    print("=== TESTS_DATA COMPLETE ===", flush=True)


if __name__ == "__main__":
    sys.exit(main())
