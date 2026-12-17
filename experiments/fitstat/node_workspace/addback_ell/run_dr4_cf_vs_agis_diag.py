"""Phase 1b diagnostic: AGIS vs CF systematics, DR4 vs DR3/FPR, and truncation-free fits.

Purpose:
  Diagnose the ~10 deg PA_k and ~10% V(300") discrepancy found in Phase 1a between
  DR4 AGIS (q_k=0.81, PA_k=103.6 deg), DR3/FPR (q=0.84, PA=104.2 deg), and DR4 CF
  (q_k=0.865, PA_k=114.2 deg), and remove the |dmu| < 3 mas/yr truncation artifact.

Inputs (on node):
  - $W/addback_ell/out/xmatch_hst_dr4.parquet (from Phase 1a)
  - $W/addback_ell/data/astrometry.fits (for DR3/FPR gaia_pmra, gaia_pmdec)
  - $W/dr4std/grid/input/NGC5139_dr4grid_xeast/gaia_veldist_pm_2dhist.npz (for 300-400" check)

Outputs:
  - $W/addback_ell/out/phase1b_diag.json
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from astropy.table import Table

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import elliptical_addback as ea  # noqa: E402

W_ROOT = Path(os.environ.get("W", "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"))
OUT_DIR = W_ROOT / "addback_ell" / "out"
XM_PATH = OUT_DIR / "xmatch_hst_dr4.parquet"
ASTRO_FITS = W_ROOT / "addback_ell" / "data" / "astrometry.fits"
GAIA_PACK_NPZ = W_ROOT / "dr4std" / "grid" / "input" / "NGC5139_dr4grid_xeast" / "gaia_veldist_pm_2dhist.npz"


def poly_vals(coeffs_scaled: np.ndarray, ms: list[float]) -> list[float]:
    """Evaluate V(m) at reference elliptical radii."""
    return [round(float(v), 4) for v in ea.poly_v(np.asarray(ms, float), coeffs_scaled)]


def build_cov(df: pd.DataFrame, s_cf_scale: float = 1.0) -> np.ndarray:
    """Assemble C_DR4 + C_HST per star."""
    scale = np.where((df["astrometry_origin"] == "crowded_field_source").to_numpy(), s_cf_scale**2, 1.0)
    cov = np.zeros((len(df), 2, 2), dtype=np.float64)
    cov[:, 0, 0] = scale * df["cov_dr4_ee"].to_numpy(float) + df["cov_hst_ee"].to_numpy(float)
    cov[:, 1, 1] = scale * df["cov_dr4_nn"].to_numpy(float) + df["cov_hst_nn"].to_numpy(float)
    cov[:, 0, 1] = scale * df["cov_dr4_en"].to_numpy(float)
    cov[:, 1, 0] = cov[:, 0, 1]
    return cov


def fit_clean(
    df: pd.DataFrame,
    name: str,
    col_e: str = "dmu_e_cfcorr",
    col_n: str = "dmu_n_cfcorr",
    *,
    s_cf_scale: float = 1.0,
    clip_sigma: float = 5.0,
    run_cv: bool = False,
) -> dict[str, Any]:
    """Fit elliptical + circular with NO fixed |dmu|<3 truncation (only Mahalanobis clip)."""
    t0 = time.time()
    xe = df["x_east"].to_numpy(float)
    yn = df["y_north"].to_numpy(float)
    de = df[col_e].to_numpy(float)
    dn = df[col_n].to_numpy(float)
    cov = build_cov(df, s_cf_scale=s_cf_scale)

    # Very wide initial guard scaled to per-star error: >15 sigma_err + 3 mas/yr only catches catastrophic mismatches
    sig_star = np.sqrt(np.maximum(cov[:, 0, 0], cov[:, 1, 1]))
    keep = np.hypot(de, dn) < np.maximum(3.0, 10.0 * sig_star)
    n_init_rm = int((~keep).sum())

    fit_ell = ea.fit_addback_ml(xe[keep], yn[keep], de[keep], dn[keep], cov[keep], circular=False)
    for _ in range(3):
        pe, pn = ea.eval_field_with_nuisance_east(xe, yn, fit_ell.popt, circular=False)
        d2 = ea.mahalanobis_sq_2d(de, dn, pe, pn, cov, fit_ell.jitter_s)
        new_keep = d2 <= clip_sigma**2
        if np.array_equal(new_keep, keep):
            break
        keep = new_keep
        fit_ell = ea.fit_addback_ml(xe[keep], yn[keep], de[keep], dn[keep], cov[keep], circular=False)
    n_clip_rm = int((~keep).sum())

    fit_circ = ea.fit_addback_ml(xe[keep], yn[keep], de[keep], dn[keep], cov[keep], circular=True)
    pe, pn = ea.eval_field_with_nuisance_east(xe[keep], yn[keep], fit_ell.popt, circular=False)
    d2_fin = ea.mahalanobis_sq_2d(de[keep], dn[keep], pe, pn, cov[keep], fit_ell.jitter_s)
    err_ell = np.sqrt(np.clip(np.diag(fit_ell.pcov), 0.0, None))
    r_used = np.hypot(xe[keep], yn[keep])
    ms = [30.0, 60.0, 100.0, 150.0, 200.0, 250.0, 300.0, 350.0]

    res: dict[str, Any] = {
        "name": name,
        "n_in": int(len(df)),
        "n_used": int(keep.sum()),
        "n_init_rm": n_init_rm,
        "n_clip_rm": n_clip_rm,
        "r_p5_p50_p95": [round(float(x), 1) for x in np.percentile(r_used, [5, 50, 95])],
        "r_lt60_count": int((r_used < 60.0).sum()),
        "q_k": float(fit_ell.q_k),
        "e_q_k": float(err_ell[5]),
        "pa_k_deg": float(fit_ell.pa_k_deg),
        "e_pa_k_deg": float(err_ell[6]),
        "jitter_s": float(fit_ell.jitter_s),
        "bulk_e": float(fit_ell.popt[7]),
        "bulk_n": float(fit_ell.popt[8]),
        "red_chi2_2dof": float(np.mean(d2_fin) / 2.0),
        "delta_2lnL": float(2.0 * (fit_circ.nll - fit_ell.nll)),
        "V_ell": poly_vals(fit_ell.coeffs_scaled, ms),
        "V_circ": poly_vals(fit_circ.coeffs_scaled, ms),
        "popt_ell": [float(v) for v in fit_ell.popt],
        "popt_circ": [float(v) for v in fit_circ.popt],
    }
    if run_cv:
        res["cv8"] = ea.spatial_kfold_cv(
            xe[keep], yn[keep], de[keep], dn[keep], cov[keep], n_folds=8, p0_ell=fit_ell.popt, p0_circ=fit_circ.popt
        )
    cv_s = f" | CV8={res['cv8']['delta_2lnL_total']:+.1f} ({res['cv8']['folds_ell_wins']}/8)" if run_cv else ""
    print(
        f"[{name:28s}] N={res['n_used']:6,d} (rm {n_clip_rm:4d}, r<60\":{res['r_lt60_count']:4d}) | "
        f"q={res['q_k']:.4f}+-{res['e_q_k']:.4f} PA={res['pa_k_deg']:.2f}+-{res['e_pa_k_deg']:.2f} "
        f"s={res['jitter_s']:.4f} rchi2={res['red_chi2_2dof']:.3f} | "
        f"d2lnL={res['delta_2lnL']:+.1f}{cv_s} | "
        f"V300_ell={res['V_ell'][6]:.4f} V300_c={res['V_circ'][6]:.4f} ({time.time() - t0:.1f}s)",
        flush=True,
    )
    return res


def check_dr4_vs_dr3(xm: pd.DataFrame) -> dict[str, Any]:
    """Compare DR4 PM directly against DR3/FPR PM (astrometry.fits) for the exact same stars."""
    t_ast = Table.read(ASTRO_FITS, memmap=True)
    hidx = xm["hst_row_idx"].to_numpy(int)
    dr3_ra = np.asarray(t_ast["gaia_pmra"][hidx], float)
    dr3_de = np.asarray(t_ast["gaia_pmdec"][hidx], float)
    has_dr3 = np.isfinite(dr3_ra) & np.isfinite(dr3_de) & (xm["gaia_hq_flag"].to_numpy() == 1)

    sub = xm.loc[has_dr3].copy()
    sub["dr3_pmra"] = dr3_ra[has_dr3]
    sub["dr3_pmdec"] = dr3_de[has_dr3]
    cf = (sub["astrometry_origin"] == "crowded_field_source").to_numpy()
    g = sub["phot_g_mean_mag"].to_numpy(float)
    sub["dr4_pmra_cfcorr"] = sub["pmra"].to_numpy(float) + np.where(cf, -0.097 * g + 1.093, 0.0)
    sub["dr4_pmdec_cfcorr"] = sub["pmdec"].to_numpy(float) + np.where(cf, -0.038 * g + 0.453, 0.0)
    sub["diff_e"] = sub["dr4_pmra_cfcorr"] - sub["dr3_pmra"]
    sub["diff_n"] = sub["dr4_pmdec_cfcorr"] - sub["dr3_pmdec"]
    xe, yn, r = sub["x_east"].to_numpy(float), sub["y_north"].to_numpy(float), sub["r_arcsec"].to_numpy(float)
    sub["diff_R"] = (xe * sub["diff_e"] + yn * sub["diff_n"]) / np.maximum(r, 1e-6)
    sub["diff_Tw"] = (yn * sub["diff_e"] - xe * sub["diff_n"]) / np.maximum(r, 1e-6)

    rows = []
    for orig_name, orig_val in [("AGIS", "all_source_astrometry"), ("CF_tableC1", "crowded_field_source")]:
        sel_o = (sub["astrometry_origin"] == orig_val).to_numpy()
        for r0, r1 in [(0, 60), (60, 120), (120, 180), (180, 240), (240, 300), (300, 380)]:
            m = sel_o & (r >= r0) & (r < r1)
            if int(m.sum()) < 20:
                continue
            rows.append(
                {
                    "origin": orig_name,
                    "R_bin": f"{r0}-{r1}",
                    "n": int(m.sum()),
                    "med_dE": round(float(np.median(sub.loc[m, "diff_e"])), 4),
                    "med_dN": round(float(np.median(sub.loc[m, "diff_n"])), 4),
                    "med_dR": round(float(np.median(sub.loc[m, "diff_R"])), 4),
                    "med_dTw": round(float(np.median(sub.loc[m, "diff_Tw"])), 4),
                }
            )
    print("\n=== Direct star-by-star DR4 - DR3/FPR (gaia_hq_flag==1) by R ===", flush=True)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)

    # Also fit linear gradient of (DR4 - DR3/FPR) across sky for AGIS and CF separately!
    grads: dict[str, Any] = {}
    for orig_name, orig_val in [("AGIS", "all_source_astrometry"), ("CF_tableC1", "crowded_field_source")]:
        m = (sub["astrometry_origin"] == orig_val).to_numpy() & (np.hypot(sub["diff_e"], sub["diff_n"]) < 2.0)
        if int(m.sum()) < 50:
            continue
        x_s = sub.loc[m, "x_east"].to_numpy(float) / 300.0
        y_s = sub.loc[m, "y_north"].to_numpy(float) / 300.0
        a_mat = np.column_stack([np.ones(int(m.sum())), x_s, y_s])
        ce, *_ = np.linalg.lstsq(a_mat, sub.loc[m, "diff_e"].to_numpy(float), rcond=None)
        cn, *_ = np.linalg.lstsq(a_mat, sub.loc[m, "diff_n"].to_numpy(float), rcond=None)
        # Linear velocity gradient tensor:
        #   solid-body rotation (CCW in x-West = CW in x-East): dTw = 0.5 * (d(dE)/dy - d(dN)/dx)
        #   expansion: div = 0.5 * (d(dE)/dx + d(dN)/dy)
        #   shear+: 0.5 * (d(dE)/dx - d(dN)/dy), shearx: 0.5 * (d(dE)/dy + d(dN)/dx)
        grads[orig_name] = {
            "n": int(m.sum()),
            "const_e_n": [round(float(ce[0]), 4), round(float(cn[0]), 4)],
            "grad_dE_dx_dy_per300": [round(float(ce[1]), 4), round(float(ce[2]), 4)],
            "grad_dN_dx_dy_per300": [round(float(cn[1]), 4), round(float(cn[2]), 4)],
            "fake_rot_Tw_at300": round(float(0.5 * (ce[2] - cn[1])), 4),
            "fake_div_at300": round(float(0.5 * (ce[1] + cn[2])), 4),
            "fake_shear_plus_at300": round(float(0.5 * (ce[1] - cn[2])), 4),
            "fake_shear_cross_at300": round(float(0.5 * (ce[2] + cn[1])), 4),
        }
    print('\n=== Linear gradient of (DR4 - DR3/FPR) [mas/yr per 300"] ===', flush=True)
    print(json.dumps(grads, indent=2), flush=True)
    return {"by_R": rows, "linear_gradients": grads}


def check_gaia_pack_300_400() -> dict[str, Any]:
    """Measure mean v_T and v_R of the production gaia_pm pack at 300-400\"."""
    z = np.load(GAIA_PACK_NPZ, allow_pickle=True)
    h = np.asarray(z["PM_2dhist"], float)
    k = h.shape[1]
    vxr, vyr = float(z["vxrange"]), float(z["vyrange"])
    cx = np.linspace(-vxr, vxr, 2 * k + 1)[1::2]
    cy = np.linspace(-vyr, vyr, 2 * k + 1)[1::2]
    w = h / h.sum(axis=(1, 2), keepdims=True)
    m1 = np.sum(w * cx[None, :, None], axis=(1, 2))
    m2 = np.sum(w * cy[None, None, :], axis=(1, 2))
    xb, yb = np.asarray(z["xbin"], float), np.asarray(z["ybin"], float)
    rb = np.hypot(xb, yb)
    pa = np.radians(ea.PA_KIN_DEG)
    mu_e = (m1 * np.sin(pa) - m2 * np.cos(pa)) / ea.KMS_PER_MASYR
    mu_n = (m1 * np.cos(pa) + m2 * np.sin(pa)) / ea.KMS_PER_MASYR
    mu_r = (xb * mu_e + yb * mu_n) / rb
    mu_tw = -(xb * mu_n - yb * mu_e) / rb  # x-West CCW positive
    sel = (rb >= 300.0) & (rb <= 420.0)
    out = {
        "n_bins_300_420": int(sel.sum()),
        "r_range": [round(float(rb[sel].min()), 1), round(float(rb[sel].max()), 1)] if sel.any() else [],
        "med_mu_Tw_masyr": round(float(np.median(mu_tw[sel])), 4) if sel.any() else None,
        "mean_mu_Tw_masyr": round(float(np.mean(mu_tw[sel])), 4) if sel.any() else None,
        "med_mu_R_masyr": round(float(np.median(mu_r[sel])), 4) if sel.any() else None,
    }
    print('\n=== Production gaia_pm pack at 300-420" ===', flush=True)
    print(json.dumps(out, indent=2), flush=True)
    return out


def main() -> None:
    """Run Phase 1b diagnostics."""
    xm = pd.read_parquet(XM_PATH)
    diag: dict[str, Any] = {}
    diag["dr4_vs_dr3"] = check_dr4_vs_dr3(xm)
    diag["gaia_pack_300_420"] = check_gaia_pack_300_400()

    # Radial/magnitude breakdown of AGIS (relaxed IPD, hst_pm_hq_flag==1) vs CF
    e_dr4 = np.sqrt(np.maximum(xm["cov_dr4_ee"].to_numpy(float), xm["cov_dr4_nn"].to_numpy(float)))
    xm["e_dr4_max"] = e_dr4

    # Clean HST astrometry: check both selection_hq_astrometry_and_membership==1 and hst_pm_hq_flag==1
    agis_all_hq = xm.loc[
        (xm["astrometry_origin"] == "all_source_astrometry")
        & (xm["hst_pm_hq_flag"] == 1)
        & (xm["unreliable_astrometry"] != 1)
        & ~(xm["ruwe"] >= 1.4)
        & ~(xm["visibility_periods_used"] < 10)
    ].reset_index(drop=True)

    agis_sel_hq_noipd = xm.loc[
        (xm["astrometry_origin"] == "all_source_astrometry")
        & (xm["q_hst_hq"])
        & (xm["unreliable_astrometry"] != 1)
        & ~(xm["ruwe"] >= 1.4)
        & ~(xm["visibility_periods_used"] < 10)
    ].reset_index(drop=True)

    agis_strict_ipd_hsthq = agis_all_hq.loc[~(agis_all_hq["ipd_frac_multi_peak"] > 10)].reset_index(drop=True)

    cf_hq = xm.loc[(xm["astrometry_origin"] == "crowded_field_source") & (xm["q_hst_hq"])].reset_index(drop=True)
    cf_hq_e05 = cf_hq.loc[cf_hq["e_dr4_max"] < 0.5].reset_index(drop=True)
    cf_hq_e03 = cf_hq.loc[cf_hq["e_dr4_max"] < 0.3].reset_index(drop=True)
    cf_hq_g18 = cf_hq.loc[cf_hq["phot_g_mean_mag"] < 18.0].reset_index(drop=True)

    # Combined: AGIS (no-IPD-kill, reliable + ruwe<1.4 + vis>=10) + CF (table C.1, s_CF=1.12)
    comb_noipd = xm.loc[
        (xm["hst_pm_hq_flag"] == 1)
        & (
            (
                (xm["astrometry_origin"] == "all_source_astrometry")
                & (xm["unreliable_astrometry"] != 1)
                & ~(xm["ruwe"] >= 1.4)
                & ~(xm["visibility_periods_used"] < 10)
            )
            | ((xm["astrometry_origin"] == "crowded_field_source") & (xm["e_dr4_max"] < 0.5))
        )
    ].reset_index(drop=True)

    comb_all_notrunc = xm.loc[xm["q_base"]].reset_index(drop=True)

    # Also fit DR3/FPR (astrometry.fits gaia_hq_flag==1) with our exact elliptical model for comparison
    t_ast = Table.read(ASTRO_FITS, memmap=True)
    m_ghq = np.asarray(t_ast["gaia_hq_flag"]) == 1
    ra_g = np.asarray(t_ast["RA"][m_ghq], float)
    de_g = np.asarray(t_ast["DEC"][m_ghq], float)
    xe_g, yn_g = ea.radec_to_east_north(ra_g, de_g)
    pe_g, pn_g = ea.perspective_pm_east_north(xe_g, yn_g)
    g_pma = (
        np.asarray(t_ast["gaia_pmra"][m_ghq], float)
        - ea.MU_BULK_EAST
        - pe_g
        - np.asarray(t_ast["pmra_corrected"][m_ghq], float)
    )
    g_pmd = (
        np.asarray(t_ast["gaia_pmdec"][m_ghq], float)
        - ea.MU_BULK_NORTH
        - pn_g
        - np.asarray(t_ast["pmdec_corrected"][m_ghq], float)
    )
    dr3_df = pd.DataFrame(
        {
            "x_east": xe_g,
            "y_north": yn_g,
            "dmu_e_cfcorr": g_pma,
            "dmu_n_cfcorr": g_pmd,
            "astrometry_origin": "all_source_astrometry",
            "cov_dr4_ee": np.asarray(t_ast["gaia_pmra_err"][m_ghq], float) ** 2,
            "cov_dr4_nn": np.asarray(t_ast["gaia_pmdec_err"][m_ghq], float) ** 2,
            "cov_dr4_en": np.zeros(int(m_ghq.sum()), float),
            "cov_hst_ee": np.asarray(t_ast["pmra_corrected_err"][m_ghq], float) ** 2,
            "cov_hst_nn": np.asarray(t_ast["pmdec_corrected_err"][m_ghq], float) ** 2,
        }
    )

    print("\n=== Truncation-free fits (AGIS vs CF vs Combined vs DR3/FPR) ===", flush=True)
    fits: dict[str, Any] = {}
    fits["dr3_fpr_gaia_hq"] = fit_clean(dr3_df, "dr3_fpr_gaia_hq", run_cv=True)
    fits["agis_hsthq_noipd"] = fit_clean(agis_all_hq, "agis_hsthq_noipd", "dmu_e_raw", "dmu_n_raw", run_cv=True)
    fits["agis_selhq_noipd"] = fit_clean(agis_sel_hq_noipd, "agis_selhq_noipd", "dmu_e_raw", "dmu_n_raw", run_cv=True)
    fits["agis_hsthq_ipd10"] = fit_clean(agis_strict_ipd_hsthq, "agis_hsthq_ipd10", "dmu_e_raw", "dmu_n_raw")
    fits["cf_e03_s112"] = fit_clean(cf_hq_e03, "cf_e03_s112", s_cf_scale=1.12, run_cv=True)
    fits["cf_e05_s112"] = fit_clean(cf_hq_e05, "cf_e05_s112", s_cf_scale=1.12, run_cv=True)
    fits["cf_g18_s112"] = fit_clean(cf_hq_g18, "cf_g18_s112", s_cf_scale=1.12)
    fits["comb_agis_cf_e05_s112"] = fit_clean(comb_noipd, "comb_agis_cf_e05_s112", s_cf_scale=1.12, run_cv=True)
    fits["comb_all_notrunc_s112"] = fit_clean(comb_all_notrunc, "comb_all_notrunc_s112", s_cf_scale=1.12)
    diag["fits"] = fits

    out_path = OUT_DIR / "phase1b_diag.json"
    out_path.write_text(json.dumps(diag, indent=2))
    print(f"\nWrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
