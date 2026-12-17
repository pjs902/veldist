"""Phase 2: Final DR4 elliptical add-back fit, 100-mock recovery, pinwheel test, FITS export, and §4 uncertainty.

Purpose:
  Execute Gates 2, 3, 4, 5, 7 (star-level), §4 uncertainty propagation, and generate
  addback_ell_dr4.fits (row-aligned with merged.parquet) on the compute node.

Sample definition (root-cause diagnosed in Phase 1b):
  - Gaia DR4 AGIS (all_source_astrometry) across the full HST footprint (R <= 420"):
    hst_pm_hq_flag == 1, unreliable_astrometry != 1, ruwe < 1.4, visibility_periods_used >= 10
    (no blending cut, no IPD cut).
  - Gaia DR4 CF (crowded_field_source) in the crowded core where AGIS is sparse (R < R_CF_MAX,
    default 180"): hst_pm_hq_flag == 1, Table C.1 magnitude bias applied, e_dr4 < 0.5 mas/yr,
    s_CF = 1.12, with a dedicated 2-parameter CF zero-point nuisance (cf_de, cf_dn) relative to
    AGIS (never added back). Outside 180", direct DR4 - DR3/FPR comparison showed CF carries a
    +0.034 to +0.080 mas/yr spurious rotation bias relative to both DR4 AGIS and DR3/FPR, while
    inside 180" it agrees with DR3/FPR to <= 0.012 mas/yr.

Inputs (on node):
  - $W/addback_ell/out/xmatch_hst_dr4.parquet
  - $W/addback_ell/data/astrometry.fits
  - $W/addback_ell/data/rotation_corrected_proper_motions.fits
  - $W/dr4std/grid/input/NGC5139_dr4grid_xeast/hst_veldist_pm_2dhist.npz

Outputs (under $W/addback_ell/out/):
  - phase2_final_summary.json (all fit results, sensitivity sweep, 100-mock recovery, CV, Gate 7, §4 unc)
  - pinwheel_maps.json (binned ellipticity-aware maps & m=2 Fourier stats for plotting; no raw DR4 stars)
  - addback_ell_dr4.fits (1,482,835 rows aligned with merged.parquet)
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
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
LEGACY_ROT_FITS = W_ROOT / "addback_ell" / "data" / "rotation_corrected_proper_motions.fits"
PROD_HST_NPZ = W_ROOT / "dr4std" / "grid" / "input" / "NGC5139_dr4grid_xeast" / "hst_veldist_pm_2dhist.npz"

R_CF_MAX_PRIMARY = 180.0
S_CF = 1.12
N_MOCKS = 100
N_JOBS = int(os.environ.get("ADDBACK_NJOBS", "8"))


def build_sample(xm: pd.DataFrame, r_cf_max: float, *, blended0: bool = False) -> pd.DataFrame:
    """Select DR4 AGIS (R <= 420\") + inner DR4 CF (R < r_cf_max, e_dr4 < 0.5)."""
    e_dr4 = np.sqrt(np.maximum(xm["cov_dr4_ee"].to_numpy(float), xm["cov_dr4_nn"].to_numpy(float)))
    is_agis = (
        (xm["astrometry_origin"] == "all_source_astrometry")
        & (xm["hst_pm_hq_flag"] == 1)
        & (xm["unreliable_astrometry"] != 1)
        & ~(xm["ruwe"] >= 1.4)
        & ~(xm["visibility_periods_used"] < 10)
    )
    is_cf = (
        (xm["astrometry_origin"] == "crowded_field_source")
        & (xm["hst_pm_hq_flag"] == 1)
        & (xm["r_arcsec"] < r_cf_max)
        & (e_dr4 < 0.5)
    )
    sel = is_agis | is_cf
    if blended0:
        sel = sel & ~(xm["blended"] > 0)
    df = xm.loc[sel].reset_index(drop=True)
    return df


def extract_arrays(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (x_east, y_north, dmu_e, dmu_n, cov_tot, is_cf) with s_CF=1.12 on CF stars."""
    is_cf = (df["astrometry_origin"] == "crowded_field_source").to_numpy(dtype=bool)
    xe = df["x_east"].to_numpy(float)
    yn = df["y_north"].to_numpy(float)
    de = df["dmu_e_cfcorr"].to_numpy(float)
    dn = df["dmu_n_cfcorr"].to_numpy(float)
    scale2 = np.where(is_cf, S_CF**2, 1.0)
    cov = np.zeros((len(df), 2, 2), dtype=np.float64)
    cov[:, 0, 0] = scale2 * df["cov_dr4_ee"].to_numpy(float) + df["cov_hst_ee"].to_numpy(float)
    cov[:, 1, 1] = scale2 * df["cov_dr4_nn"].to_numpy(float) + df["cov_hst_nn"].to_numpy(float)
    cov[:, 0, 1] = scale2 * df["cov_dr4_en"].to_numpy(float)
    cov[:, 1, 0] = cov[:, 0, 1]
    return xe, yn, de, dn, cov, is_cf


def clip_and_fit(
    df: pd.DataFrame,
    *,
    use_cf_offset: bool = True,
    clip_sigma: float = 5.0,
) -> tuple[ea.FitResult, ea.FitResult, np.ndarray]:
    """Iterative 5-sigma Mahalanobis clip + elliptical and circular ML fits."""
    xe, yn, de, dn, cov, is_cf = extract_arrays(df)
    cf_arg = is_cf if (use_cf_offset and is_cf.any() and (~is_cf).any()) else None
    sig = np.sqrt(np.maximum(cov[:, 0, 0], cov[:, 1, 1]))
    keep = np.hypot(de, dn) < np.maximum(3.0, 10.0 * sig)
    fit_ell = ea.fit_addback_ml(
        xe[keep],
        yn[keep],
        de[keep],
        dn[keep],
        cov[keep],
        circular=False,
        is_cf=None if cf_arg is None else cf_arg[keep],
    )
    for _ in range(3):
        pe, pn = ea.eval_field_with_nuisance_east(xe, yn, fit_ell.popt, circular=False, is_cf=cf_arg)
        d2 = ea.mahalanobis_sq_2d(de, dn, pe, pn, cov, fit_ell.jitter_s)
        new_keep = d2 <= clip_sigma**2
        if np.array_equal(new_keep, keep):
            break
        keep = new_keep
        fit_ell = ea.fit_addback_ml(
            xe[keep],
            yn[keep],
            de[keep],
            dn[keep],
            cov[keep],
            circular=False,
            is_cf=None if cf_arg is None else cf_arg[keep],
        )
    fit_circ = ea.fit_addback_ml(
        xe[keep],
        yn[keep],
        de[keep],
        dn[keep],
        cov[keep],
        circular=True,
        is_cf=None if cf_arg is None else cf_arg[keep],
    )
    return fit_ell, fit_circ, keep


def _mock_worker(args: tuple[Any, ...]) -> tuple[np.ndarray, bool]:
    """Run one synthetic injection + ML refit."""
    seed, xe, yn, cov, is_cf, p_true, s_true, circular_true, circular_fit = args
    rng = np.random.default_rng(seed)
    mu_e, mu_n = ea.eval_field_with_nuisance_east(xe, yn, p_true, circular=circular_true, is_cf=is_cf)
    # Sample correlated 2D Gaussian noise per star from cov + s_true^2 I via analytical 2x2 Cholesky
    a = cov[:, 0, 0] + s_true**2
    d = cov[:, 1, 1] + s_true**2
    b = cov[:, 0, 1]
    l00 = np.sqrt(a)
    l10 = b / l00
    l11 = np.sqrt(np.maximum(d - l10**2, 1e-18))
    z = rng.standard_normal((len(xe), 2))
    ne = l00 * z[:, 0]
    nn = l10 * z[:, 0] + l11 * z[:, 1]
    fit = ea.fit_addback_ml(
        xe,
        yn,
        mu_e + ne,
        mu_n + nn,
        cov,
        circular=circular_fit,
        is_cf=is_cf,
        p0_override=p_true if circular_true == circular_fit else None,
    )
    return fit.popt, fit.success


def run_mock_recovery(
    xe: np.ndarray,
    yn: np.ndarray,
    cov: np.ndarray,
    is_cf: np.ndarray,
    fit_ell: ea.FitResult,
    fit_circ: ea.FitResult,
) -> dict[str, Any]:
    """Gate 2: 100 refits injecting fitted elliptical field + 100 injecting circular field."""
    t0 = time.time()
    out: dict[str, Any] = {}
    ms = np.array([60.0, 150.0, 250.0, 300.0])
    for label, f_true, c_true, c_fit in [
        ("elliptical_injected", fit_ell, False, False),
        ("circular_injected_fit_circ", fit_circ, True, True),
        ("circular_injected_fit_ell", fit_circ, True, False),
    ]:
        n_m = N_MOCKS if label != "circular_injected_fit_ell" else 40
        tasks = [
            (
                10000 * (1 if label == "elliptical_injected" else (2 if c_fit else 3)) + k,
                xe,
                yn,
                cov,
                is_cf,
                f_true.popt,
                f_true.jitter_s,
                c_true,
                c_fit,
            )
            for k in range(n_m)
        ]
        with ProcessPoolExecutor(max_workers=N_JOBS) as ex:
            results = list(ex.map(_mock_worker, tasks))
        popts = np.array([r[0] for r in results])
        ok = np.array([r[1] for r in results], dtype=bool)
        popts = popts[ok]
        if c_true == c_fit:
            perr = np.sqrt(np.clip(np.diag(f_true.pcov), 1e-18, None))
            bias = np.mean(popts, axis=0) - f_true.popt
            emp_sd = np.std(popts, axis=0, ddof=1)
            cov68 = np.mean(np.abs(popts - f_true.popt[None, :]) <= perr[None, :], axis=0)
            v_true = ea.poly_v(ms, f_true.coeffs_scaled)
            v_mocks = np.array([ea.poly_v(ms, p[:5]) for p in popts])
            v_bias = np.mean(v_mocks, axis=0) - v_true
            v_sd = np.std(v_mocks, axis=0, ddof=1)
            out[label] = {
                "n_mocks": int(len(popts)),
                "names": f_true.names,
                "true": [float(x) for x in f_true.popt],
                "mean_bias": [float(x) for x in bias],
                "emp_sd": [float(x) for x in emp_sd],
                "pcov_sd": [float(x) for x in perr],
                "sd_ratio_emp_over_pcov": [float(a / b) for a, b in zip(emp_sd, perr, strict=True)],
                "coverage_68pct": [float(x) for x in cov68],
                "v_m_arcsec": ms.tolist(),
                "v_true": v_true.tolist(),
                "v_bias": v_bias.tolist(),
                "v_emp_sd": v_sd.tolist(),
            }
        else:
            # Null test: injecting circular field (q_k = 1) and fitting elliptical
            q_rec = popts[:, 5]
            out[label] = {
                "n_mocks": int(len(popts)),
                "q_k_mean": float(np.mean(q_rec)),
                "q_k_sd": float(np.std(q_rec, ddof=1)),
                "q_k_p16_p50_p84": [float(x) for x in np.percentile(q_rec, [16, 50, 84])],
            }
    out["wall_s"] = round(time.time() - t0, 1)
    print(f"[Gate 2 Mocks done in {out['wall_s']}s]", flush=True)
    e_m = out["elliptical_injected"]
    print(
        f"  Elliptical 100 mocks: q_k bias={e_m['mean_bias'][5]:+.5f} (cov68={e_m['coverage_68pct'][5]:.2f}), "
        f"PA_k bias={e_m['mean_bias'][6]:+.3f} deg (cov68={e_m['coverage_68pct'][6]:.2f}), "
        f"median cov68 across all params={np.median(e_m['coverage_68pct']):.2f}",
        flush=True,
    )
    print(
        f"  Circular-injected null test (fit ell): q_k={out['circular_injected_fit_ell']['q_k_mean']:.4f} "
        f"+- {out['circular_injected_fit_ell']['q_k_sd']:.4f}",
        flush=True,
    )
    return out


def run_pinwheel_test(
    df: pd.DataFrame,
    keep: np.ndarray,
    fit_ell: ea.FitResult,
    fit_circ: ea.FitResult,
) -> dict[str, Any]:
    """Gate 4: Ellipticity-aware residual maps and m=2 Fourier test (circular vs elliptical vs legacy)."""
    xe, yn, de, dn, cov, is_cf = extract_arrays(df.loc[keep].reset_index(drop=True))
    # Subtract the fitted nuisance bulk + CF offset from data so maps show pure rotation + residuals
    be_i, bn_i = fit_ell.names.index("bulk_e"), fit_ell.names.index("bulk_n")
    cf_e_i, cf_n_i = fit_ell.names.index("cf_de"), fit_ell.names.index("cf_dn")
    de_clean = de - fit_ell.popt[be_i] - np.where(is_cf, fit_ell.popt[cf_e_i], 0.0)
    dn_clean = dn - fit_ell.popt[bn_i] - np.where(is_cf, fit_ell.popt[cf_n_i], 0.0)
    sig_star = np.sqrt(0.5 * (cov[:, 0, 0] + cov[:, 1, 1]) + fit_ell.jitter_s**2)

    # Evaluate the three models (pure rotation fields, no bulk)
    m_ell_e, m_ell_n, _ = ea.eval_elliptical_field_east(xe, yn, fit_ell.coeffs_scaled, fit_ell.q_k, fit_ell.pa_k_deg)
    m_cir_e, m_cir_n, _ = ea.eval_elliptical_field_east(xe, yn, fit_circ.coeffs_scaled, 1.0, ea.PA_KIN_DEG)
    c_leg = ea.legacy_to_scaled_coeffs(ea.LEGACY_POLY_COEFFS)
    m_leg_e, m_leg_n, _ = ea.eval_elliptical_field_east(xe, yn, c_leg, 1.0, ea.PA_KIN_DEG)

    # Polar elliptical grid: 5 elliptical rings (60-360") x 8 sectors in elliptical azimuth psi
    # (also 1 inner ring 0-60" for maps; Fourier m=2 evaluated on 60-360" where rotation is strong)
    comp_data = ea.elliptical_coords_and_components(xe, yn, de_clean, dn_clean, fit_ell.q_k, fit_ell.pa_k_deg)
    m_coord = comp_data["m"]
    psi_coord = comp_data["psi"]
    phi_circ = np.arctan2(yn, -xe)  # x-West azimuth

    models = {
        "legacy_1d": (m_leg_e, m_leg_n),
        "dr4_circular": (m_cir_e, m_cir_n),
        "dr4_elliptical": (m_ell_e, m_ell_n),
    }
    fourier_summary: dict[str, Any] = {}
    sector_maps: dict[str, list[dict[str, Any]]] = {}

    r_edges = [0.0, 60.0, 120.0, 180.0, 240.0, 300.0, 380.0]
    n_sec = 8
    psi_edges = np.linspace(-np.pi, np.pi, n_sec + 1)

    for mname, (me, mn) in models.items():
        re, rn = de_clean - me, dn_clean - mn
        res_comp = ea.elliptical_coords_and_components(xe, yn, re, rn, fit_ell.q_k, fit_ell.pa_k_deg)
        # Star-level inverse-variance-weighted m=2 Fourier test on 60" <= R <= 360"
        sel_f = (np.hypot(xe, yn) >= 60.0) & (np.hypot(xe, yn) <= 360.0)
        fourier_summary[mname] = {
            "mu_R_circ_m2": ea.fourier_m2_amplitude(phi_circ[sel_f], res_comp["mu_R_circ"][sel_f], sig_star[sel_f]),
            "mu_T_circ_m2": ea.fourier_m2_amplitude(phi_circ[sel_f], res_comp["mu_T_circ"][sel_f], sig_star[sel_f]),
            "mu_R_ell_m2": ea.fourier_m2_amplitude(psi_coord[sel_f], res_comp["mu_R_ell"][sel_f], sig_star[sel_f]),
            "mu_T_ell_m2": ea.fourier_m2_amplitude(psi_coord[sel_f], res_comp["mu_T_ell"][sel_f], sig_star[sel_f]),
        }
        # Binned sector map (for ellipticity-aware 2D plots)
        rows = []
        for ir in range(len(r_edges) - 1):
            for isec in range(n_sec):
                sel = (
                    (m_coord >= r_edges[ir])
                    & (m_coord < r_edges[ir + 1])
                    & (psi_coord >= psi_edges[isec])
                    & (psi_coord < psi_edges[isec + 1])
                )
                if int(sel.sum()) < 10:
                    continue
                w = 1.0 / (sig_star[sel] ** 2)
                wsum = float(np.sum(w))
                rows.append(
                    {
                        "ring": ir,
                        "sector": isec,
                        "n": int(sel.sum()),
                        "x_east": float(np.sum(w * xe[sel]) / wsum),
                        "y_north": float(np.sum(w * yn[sel]) / wsum),
                        "m_mid": float(0.5 * (r_edges[ir] + r_edges[ir + 1])),
                        "psi_mid": float(0.5 * (psi_edges[isec] + psi_edges[isec + 1])),
                        "data_e": float(np.sum(w * de_clean[sel]) / wsum),
                        "data_n": float(np.sum(w * dn_clean[sel]) / wsum),
                        "res_e": float(np.sum(w * re[sel]) / wsum),
                        "res_n": float(np.sum(w * rn[sel]) / wsum),
                        "res_R_ell": float(np.sum(w * res_comp["mu_R_ell"][sel]) / wsum),
                        "res_T_ell": float(np.sum(w * res_comp["mu_T_ell"][sel]) / wsum),
                        "res_R_circ": float(np.sum(w * res_comp["mu_R_circ"][sel]) / wsum),
                        "res_T_circ": float(np.sum(w * res_comp["mu_T_circ"][sel]) / wsum),
                        "err": float(1.0 / np.sqrt(wsum)),
                    }
                )
        sector_maps[mname] = rows

    print('\n=== Gate 4: Pinwheel m=2 Fourier Amplitude (R=60-360", mas/yr) ===', flush=True)
    for mname, fs in fourier_summary.items():
        rc = fs["mu_R_circ_m2"]
        re_ = fs["mu_R_ell_m2"]
        te_ = fs["mu_T_ell_m2"]
        print(
            f"  {mname:15s} | mu_R_circ m=2: {rc['amp2']:.4f}+-{rc['e_amp2']:.4f} ({rc['snr_m2']:.1f} sig) | "
            f"mu_R_ell m=2: {re_['amp2']:.4f}+-{re_['e_amp2']:.4f} ({re_['snr_m2']:.1f} sig) | "
            f"mu_T_ell m=2: {te_['amp2']:.4f}+-{te_['e_amp2']:.4f} ({te_['snr_m2']:.1f} sig)",
            flush=True,
        )
    return {"fourier_m2": fourier_summary, "sector_maps": sector_maps, "r_edges": r_edges}


def run_gate7_crosspack(xm: pd.DataFrame, fit_ell: ea.FitResult, fit_circ: ea.FitResult) -> dict[str, Any]:
    """Gate 7 (doc 16 amendment): Star-level cross-pack consistency at 250-347\" vs DR4 AGIS."""
    agis_ov = xm.loc[
        (xm["astrometry_origin"] == "all_source_astrometry")
        & (xm["hst_pm_hq_flag"] == 1)
        & (xm["unreliable_astrometry"] != 1)
        & ~(xm["ruwe"] >= 1.4)
        & ~(xm["visibility_periods_used"] < 10)
        & (xm["r_arcsec"] >= 250.0)
        & (xm["r_arcsec"] <= 347.0)
    ].reset_index(drop=True)
    xe = agis_ov["x_east"].to_numpy(float)
    yn = agis_ov["y_north"].to_numpy(float)
    r = np.hypot(xe, yn)
    de = agis_ov["dmu_e_raw"].to_numpy(float)
    dn = agis_ov["dmu_n_raw"].to_numpy(float)
    sig = np.sqrt(
        0.5 * (agis_ov["cov_dr4_ee"].to_numpy(float) + agis_ov["cov_dr4_nn"].to_numpy(float))
        + agis_ov["cov_hst_ee"].to_numpy(float)
        + fit_ell.jitter_s**2
    )
    w = 1.0 / (sig**2)
    # 5-sigma clip outliers
    me_ell, mn_ell, _ = ea.eval_elliptical_field_east(xe, yn, fit_ell.coeffs_scaled, fit_ell.q_k, fit_ell.pa_k_deg)
    me_cir, mn_cir, _ = ea.eval_elliptical_field_east(xe, yn, fit_circ.coeffs_scaled, 1.0, ea.PA_KIN_DEG)
    me_leg, mn_leg, _ = ea.eval_elliptical_field_east(
        xe, yn, ea.legacy_to_scaled_coeffs(ea.LEGACY_POLY_COEFFS), 1.0, ea.PA_KIN_DEG
    )
    ok = np.hypot(de - me_ell, dn - mn_ell) < 5.0 * sig
    xe, yn, r, de, dn, w = xe[ok], yn[ok], r[ok], de[ok], dn[ok], w[ok]
    wsum = float(np.sum(w))
    e_mean = float(1.0 / np.sqrt(wsum))

    out: dict[str, Any] = {"n_agis_stars_250_347": int(ok.sum()), "err_mean_masyr": e_mean}
    for label, me, mn in [
        ("dr4_elliptical", me_ell[ok], mn_ell[ok]),
        ("dr4_circular", me_cir[ok], mn_cir[ok]),
        ("legacy_1d", me_leg[ok], mn_leg[ok]),
    ]:
        re, rn = de - me, dn - mn
        d_r = (xe * re + yn * rn) / r
        d_tw = (yn * re - xe * rn) / r
        out[label] = {
            "wmean_dE": float(np.sum(w * re) / wsum),
            "wmean_dN": float(np.sum(w * rn) / wsum),
            "wmean_dR": float(np.sum(w * d_r) / wsum),
            "wmean_dTw": float(np.sum(w * d_tw) / wsum),
            "wmean_dR_kms": float(np.sum(w * d_r) / wsum * ea.KMS_PER_MASYR),
            "wmean_dTw_kms": float(np.sum(w * d_tw) / wsum * ea.KMS_PER_MASYR),
            "rms_res_masyr": float(np.sqrt(np.sum(w * (re**2 + rn**2)) / (2.0 * wsum))),
        }
    print('\n=== Gate 7: Star-level DR4 AGIS vs add-back at 250-347" ===', flush=True)
    print(json.dumps(out, indent=2), flush=True)
    return out


def propagate_uncertainty_sec4(fit_adopted: ea.FitResult, adopted_circular: bool) -> dict[str, Any]:
    """§4 uncertainty propagation onto the 1,406 production HST apertures (610,822 stars)."""
    z = np.load(PROD_HST_NPZ, allow_pickle=True)
    xb_e = np.asarray(z["xbin"], float)  # x-East in production pack
    yb_n = np.asarray(z["ybin"], float)
    nb = np.asarray(z["nstarbin"], float)
    rb = np.hypot(xb_e, yb_n)
    # Observed per-aperture dispersion from PM_2dhist (with Sheppard correction)
    h = np.asarray(z["PM_2dhist"], float)
    k = h.shape[1]
    vxr = float(z["vxrange"])
    hx = 2.0 * vxr / k
    cx = np.linspace(-vxr, vxr, 2 * k + 1)[1::2]
    w = h / h.sum(axis=(1, 2), keepdims=True)
    m1 = np.sum(w * cx[None, :, None], axis=(1, 2))
    m2 = np.sum(w * cx[None, None, :], axis=(1, 2))
    v1 = np.sum(w * (cx[None, :, None] - m1[:, None, None]) ** 2, axis=(1, 2)) + hx**2 / 12.0
    v2 = np.sum(w * (cx[None, None, :] - m2[:, None, None]) ** 2, axis=(1, 2)) + hx**2 / 12.0
    sig_b = np.sqrt(0.5 * (v1 + v2))  # per-axis 1D dispersion per bin [km/s]
    stat_b = sig_b / np.sqrt(nb)

    # Parameter indices entering the add-back field (c1..c5 [, q_k, pa_k_deg])
    n_field = 5 if adopted_circular else 7
    p_field = fit_adopted.popt[:n_field].copy()
    pcov_field = fit_adopted.pcov[:n_field, :n_field].copy()

    def eval_vec_kms(p: np.ndarray) -> np.ndarray:
        q = 1.0 if adopted_circular else float(p[5])
        pa = ea.PA_KIN_DEG if adopted_circular else float(p[6])
        me, mn, _ = ea.eval_elliptical_field_east(xb_e, yb_n, p[:5], q, pa)
        return np.concatenate([me, mn]) * ea.KMS_PER_MASYR  # length 2 * 1406

    # Finite-difference Jacobian J of shape (2*N_bins, n_field)
    jac = np.zeros((2 * len(xb_e), n_field), dtype=np.float64)
    for j in range(n_field):
        dp = max(1e-5 * abs(p_field[j]), 1e-6)
        p_hi, p_lo = p_field.copy(), p_field.copy()
        p_hi[j] += dp
        p_lo[j] -= dp
        jac[:, j] = (eval_vec_kms(p_hi) - eval_vec_kms(p_lo)) / (2.0 * dp)

    cov_v = jac @ pcov_field @ jac.T  # (2*1406, 2*1406) [km^2/s^2]
    n_b = len(xb_e)
    # Per-aperture 1D RMS uncertainty: sqrt(0.5 * (var_E + var_N))
    sd_e = np.sqrt(np.clip(np.diag(cov_v)[:n_b], 0.0, None))
    sd_n = np.sqrt(np.clip(np.diag(cov_v)[n_b:], 0.0, None))
    sd_1d = np.sqrt(0.5 * (sd_e**2 + sd_n**2))

    # Information matrix W = diag(N_b / sig_b^2) over both components (2 * 1406)
    w_vec = np.concatenate([nb / sig_b**2, nb / sig_b**2])
    sqrt_w = np.sqrt(w_vec)
    # Use low-rank factor F = sqrt(W) @ J @ L_pcov (2*1406 x n_field), so eigenvalues of M = F F^T equal F^T F!
    eig_p, vec_p = np.linalg.eigh(pcov_field)
    l_p = vec_p @ np.diag(np.sqrt(np.clip(eig_p, 0.0, None)))
    f_all = sqrt_w[:, None] * (jac @ l_p)
    ev_all = np.sort(np.linalg.eigvalsh(f_all.T @ f_all))[::-1]
    m30 = rb < 30.0
    m30_2 = np.concatenate([m30, m30])
    f_30 = f_all[m30_2, :]
    ev_30 = np.sort(np.linalg.eigvalsh(f_30.T @ f_30))[::-1]

    # Systematic envelope S3/S4: common-mode scale uncertainty +/-0.026 / +/-0.010 mas/yr (= 0.677 / 0.260 km/s)
    # Modeled as a coherent fractional shift of the rotation curve at R_ref=300": delta_v = (sys_masyr / V(300)) * v_add
    v0 = eval_vec_kms(p_field)
    v300_kms = float(ea.poly_v(np.array([300.0]), p_field[:5])[0] * ea.KMS_PER_MASYR)
    env: dict[str, Any] = {}
    for sname, sys_mas in [("S4_0p010_common", 0.010), ("S3_0p026_common", 0.026)]:
        dv = (sys_mas * ea.KMS_PER_MASYR / max(v300_kms, 1e-6)) * v0
        cost_all = float(np.sum(w_vec * dv**2))
        cost_30 = float(np.sum(w_vec[m30_2] * dv[m30_2] ** 2))
        env[sname] = {
            "sys_masyr": sys_mas,
            "cost_all_add_to_S1": cost_all,
            "total_trace_all": float(np.sum(ev_all) + cost_all),
            "cost_Rlt30_add_to_S1": cost_30,
            "total_trace_Rlt30": float(np.sum(ev_30) + cost_30),
        }

    ranges = [(0, 30), (30, 100), (100, 200), (200, 300), (300, 400)]
    out = {
        "n_apertures": int(n_b),
        "n_stars_total": int(nb.sum()),
        "n_apertures_Rlt30": int(m30.sum()),
        "n_stars_Rlt30": int(nb[m30].sum()),
        "S1_stat_sd_1d_kms_by_R": [
            {"r_lo": lo, "r_hi": hi, "med_sd_kms": round(float(np.median(sd_1d[(rb >= lo) & (rb < hi)])), 4)}
            for lo, hi in ranges
        ],
        "per_aperture_stat_err_kms_by_R": [
            {"r_lo": lo, "r_hi": hi, "med_stat_kms": round(float(np.median(stat_b[(rb >= lo) & (rb < hi)])), 4)}
            for lo, hi in ranges
        ],
        "S1_trace_all": float(np.sum(ev_all)),
        "S1_top3_modes_all": [float(x) for x in ev_all[:3]],
        "S1_trace_Rlt30": float(np.sum(ev_30)),
        "S1_top3_modes_Rlt30": [float(x) for x in ev_30[:3]],
        "S1_Rlt30_pct_of_IMBH_200": float(100.0 * np.sum(ev_30) / 200.0),
        "systematic_envelope": env,
    }
    print("\n=== §4 Uncertainty propagation (1,406 HST apertures, 610,822 stars) ===", flush=True)
    print(json.dumps(out, indent=2), flush=True)
    return out


def write_addback_fits(fit_adopted: ea.FitResult, adopted_circular: bool, cv8_d2lnl: float) -> Path:
    """Write addback_ell_dr4.fits row-aligned with astrometry.fits / merged.parquet."""
    t_ast = Table.read(ASTRO_FITS, memmap=True)
    x_w = ea.PIXEL_SCALE_ARCSEC * (np.asarray(t_ast["x"], float) - ea.PIXEL_CENTER)
    y_n = ea.PIXEL_SCALE_ARCSEC * (np.asarray(t_ast["y"], float) - ea.PIXEL_CENTER)
    fin = np.isfinite(x_w) & np.isfinite(y_n)

    q_k = 1.0 if adopted_circular else fit_adopted.q_k
    pa_k = ea.PA_KIN_DEG if adopted_circular else fit_adopted.pa_k_deg
    d_pmx_west = np.full(len(t_ast), np.nan, dtype=np.float64)
    d_pmy_north = np.full(len(t_ast), np.nan, dtype=np.float64)
    m_arr = np.full(len(t_ast), np.nan, dtype=np.float64)

    dxw, dyn, m_fin = ea.eval_elliptical_field_west(x_w[fin], y_n[fin], fit_adopted.coeffs_scaled, q_k, pa_k)
    d_pmx_west[fin] = dxw
    d_pmy_north[fin] = dyn
    m_arr[fin] = m_fin

    # §5 sign check: mu_T,west > 0 beyond 150"
    r_fin = np.hypot(x_w[fin], y_n[fin])
    mu_t_west = (x_w[fin] * dyn - y_n[fin] * dxw) / np.maximum(r_fin, 1e-6)
    med_mut_w = float(np.median(mu_t_west[r_fin > 150.0]))
    assert med_mut_w > 0.20, f'Unexpected mu_T,west beyond 150": {med_mut_w}'

    out_tab = Table()
    out_tab["d_pmx_west"] = d_pmx_west
    out_tab["d_pmy_north"] = d_pmy_north
    out_tab["d_pmra_east"] = -d_pmx_west
    out_tab["d_pmdec_north"] = d_pmy_north
    out_tab["m"] = m_arr
    model_ver = "dr4_circular_v1" if adopted_circular else "dr4_elliptical_v1"
    out_tab.meta["MODELVER"] = model_ver
    out_tab.meta["CODEHASH"] = ea.code_sha256()
    out_tab.meta["QK"] = float(q_k)
    out_tab.meta["PAKDEG"] = float(pa_k)
    out_tab.meta["JITTER_S"] = float(fit_adopted.jitter_s)
    out_tab.meta["NFITSTAR"] = int(fit_adopted.n_stars)
    out_tab.meta["CV8D2LNL"] = float(cv8_d2lnl)
    out_tab.meta["MUTWGT15"] = med_mut_w
    out_tab.meta["COMMENT"] = [
        f"model_version={model_ver}",
        f"param_names={json.dumps(fit_adopted.names)}",
        f"popt={json.dumps([float(v) for v in fit_adopted.popt])}",
        f"pcov_diag={json.dumps([float(v) for v in np.diag(fit_adopted.pcov)])}",
    ]
    out_path = OUT_DIR / "addback_ell_dr4.fits"
    out_tab.write(out_path, overwrite=True)
    print(
        f'Wrote {out_path} ({len(out_tab):,} rows, model={model_ver}, median mu_T,west(r>150")={med_mut_w:.4f} mas/yr)',
        flush=True,
    )
    return out_path


def main() -> None:
    """Run Phase 2 complete validation, mocks, pinwheel, FITS export, and uncertainty propagation."""
    mocks_only = "--mocks-only" in sys.argv
    xm = pd.read_parquet(XM_PATH)
    if mocks_only:
        out_json = OUT_DIR / "phase2_final_summary.json"
        summary = json.loads(out_json.read_text())
        df_p = build_sample(xm, R_CF_MAX_PRIMARY, blended0=False)
        fit_ell, fit_circ, keep = clip_and_fit(df_p, use_cf_offset=True)
        xe, yn, _de, _dn, cov, is_cf = extract_arrays(df_p.loc[keep].reset_index(drop=True))
        summary["gate2_mocks"] = run_mock_recovery(xe, yn, cov, is_cf, fit_ell, fit_circ)
        out_json.write_text(json.dumps(summary, indent=2))
        print(f"Updated Gate 2 mocks in {out_json}", flush=True)
        return
    summary: dict[str, Any] = {"code_hash": ea.code_sha256(), "r_cf_max_primary": R_CF_MAX_PRIMARY, "s_cf": S_CF}

    # 1. R_CF_MAX sensitivity sweep + blended==0 sensitivity
    print("=== Sensitivity sweep over R_CF_MAX and blended==0 ===", flush=True)
    sweep: dict[str, Any] = {}
    ms = [30.0, 60.0, 100.0, 150.0, 200.0, 250.0, 300.0, 350.0]
    for label, rmax, bl0, cf_off in [
        ("r_cf_120", 120.0, False, True),
        ("r_cf_150", 150.0, False, True),
        ("r_cf_180_primary", 180.0, False, True),
        ("r_cf_180_no_cfoff", 180.0, False, False),
        ("r_cf_180_blended0", 180.0, True, True),
        ("r_cf_210", 210.0, False, True),
        ("r_cf_all_cfoff", 420.0, False, True),
    ]:
        df_s = build_sample(xm, rmax, blended0=bl0)
        fe, fc, kp = clip_and_fit(df_s, use_cf_offset=cf_off)
        er = np.sqrt(np.clip(np.diag(fe.pcov), 0.0, None))
        is_cf_s = (df_s["astrometry_origin"] == "crowded_field_source").to_numpy()
        sweep[label] = {
            "n_used": int(kp.sum()),
            "n_agis": int((kp & ~is_cf_s).sum()),
            "n_cf": int((kp & is_cf_s).sum()),
            "q_k": float(fe.q_k),
            "e_q_k": float(er[5]),
            "pa_k_deg": float(fe.pa_k_deg),
            "e_pa_k_deg": float(er[6]),
            "jitter_s": float(fe.jitter_s),
            "bulk_agis_e_n": [float(fe.popt[7]), float(fe.popt[8])],
            "cf_offset_e_n": [float(fe.popt[10]), float(fe.popt[11])] if cf_off and len(fe.popt) >= 12 else None,
            "delta_2lnL": float(2.0 * (fc.nll - fe.nll)),
            "V_ell": [round(float(v), 4) for v in ea.poly_v(np.asarray(ms), fe.coeffs_scaled)],
            "V_circ": [round(float(v), 4) for v in ea.poly_v(np.asarray(ms), fc.coeffs_scaled)],
        }
        sw = sweep[label]
        print(
            f"  [{label:20s}] N={sw['n_used']:5,d} (AGIS {sw['n_agis']:4d}, CF {sw['n_cf']:5d}) | "
            f"q={fe.q_k:.4f}+-{er[5]:.4f} PA={fe.pa_k_deg:.2f}+-{er[6]:.2f} s={fe.jitter_s:.4f} | "
            f"d2lnL={sw['delta_2lnL']:+.1f} | V_ell={sw['V_ell']}",
            flush=True,
        )
    summary["sensitivity_sweep"] = sweep

    # 2. Primary fit + extras (radial nuisance, q_slope, B-spline, 8-fold spatial CV)
    df_p = build_sample(xm, R_CF_MAX_PRIMARY, blended0=False)
    fit_ell, fit_circ, keep = clip_and_fit(df_p, use_cf_offset=True)
    xe, yn, de, dn, cov, is_cf = extract_arrays(df_p.loc[keep].reset_index(drop=True))

    cv8 = ea.spatial_kfold_cv(xe, yn, de, dn, cov, n_folds=8, is_cf=is_cf, p0_ell=fit_ell.popt, p0_circ=fit_circ.popt)
    fit_rad = ea.fit_addback_ml(xe, yn, de, dn, cov, circular=False, include_radial=True, is_cf=is_cf)
    er_rad = np.sqrt(np.clip(np.diag(fit_rad.pcov), 0.0, None))
    rad_i = fit_rad.names.index("alpha_rad")
    fit_qs = ea.fit_addback_ml(xe, yn, de, dn, cov, circular=False, include_q_slope=True, is_cf=is_cf)
    er_qs = np.sqrt(np.clip(np.diag(fit_qs.pcov), 0.0, None))
    qs_i = fit_qs.names.index("q_slope")

    # B-spline check (adjust CF by fitted cf_de, cf_dn for clean B-spline comparison)
    de_adj = de - np.where(is_cf, fit_ell.popt[fit_ell.names.index("cf_de")], 0.0)
    dn_adj = dn - np.where(is_cf, fit_ell.popt[fit_ell.names.index("cf_dn")], 0.0)
    bs_ell = ea.fit_bspline_ml(xe, yn, de_adj, dn_adj, cov, circular=False)

    adopted_circular = not (cv8["delta_2lnL_total"] > 0.0)
    fit_adopted = fit_circ if adopted_circular else fit_ell
    er_ell = np.sqrt(np.clip(np.diag(fit_ell.pcov), 0.0, None))
    er_cir = np.sqrt(np.clip(np.diag(fit_circ.pcov), 0.0, None))

    summary["primary_fit"] = {
        "adopted_model": "circular" if adopted_circular else "elliptical",
        "n_input": int(len(df_p)),
        "n_used": int(keep.sum()),
        "n_clipped": int((~keep).sum()),
        "n_agis": int((~is_cf).sum()),
        "n_cf": int(is_cf.sum()),
        "elliptical": {
            "names": fit_ell.names,
            "popt": [float(v) for v in fit_ell.popt],
            "perr": [float(v) for v in er_ell],
            "pcov": fit_ell.pcov.tolist(),
            "q_k": float(fit_ell.q_k),
            "pa_k_deg": float(fit_ell.pa_k_deg),
            "jitter_s": float(fit_ell.jitter_s),
            "nll": float(fit_ell.nll),
        },
        "circular": {
            "names": fit_circ.names,
            "popt": [float(v) for v in fit_circ.popt],
            "perr": [float(v) for v in er_cir],
            "pcov": fit_circ.pcov.tolist(),
            "jitter_s": float(fit_circ.jitter_s),
            "nll": float(fit_circ.nll),
        },
        "delta_2lnL_insample": float(2.0 * (fit_circ.nll - fit_ell.nll)),
        "spatial_kfold_cv8": cv8,
        "radial_nuisance": {
            "alpha_rad_at_300": float(fit_rad.popt[rad_i]),
            "e_alpha_rad": float(er_rad[rad_i]),
            "delta_2lnL": float(2.0 * (fit_ell.nll - fit_rad.nll)),
        },
        "q_slope_check": {
            "q0": float(fit_qs.popt[5]),
            "q_slope_per_300": float(fit_qs.popt[qs_i]),
            "e_q_slope": float(er_qs[qs_i]),
            "delta_2lnL": float(2.0 * (fit_ell.nll - fit_qs.nll)),
        },
        "bspline_check": {
            "n_params_ell": bs_ell["n_params"],
            "nll_ell": bs_ell["nll"],
            "delta_2lnL_bspline_vs_poly": float(2.0 * (fit_ell.nll - bs_ell["nll"])),
            "q_k_bspline": float(bs_ell["popt"][-5]),
            "pa_k_bspline": float(bs_ell["popt"][-4] % 180.0),
        },
        "physical_sanity_gate5": {
            "q_k": float(fit_ell.q_k),
            "e_q_k": float(er_ell[5]),
            "cos_i_43p9": float(np.cos(np.radians(43.9))),
            "photometric_q_prime": 0.77,
            "pa_k_deg": float(fit_ell.pa_k_deg),
            "e_pa_k_deg": float(er_ell[6]),
            "pa_kin_deg": ea.PA_KIN_DEG,
        },
    }
    print(
        f"\n[Gate 3 Verdict] Adopted={'CIRCULAR' if adopted_circular else 'ELLIPTICAL'} | "
        f"in-sample d2lnL={summary['primary_fit']['delta_2lnL_insample']:+.1f} | "
        f"8-fold CV d2lnL={cv8['delta_2lnL_total']:+.1f} ({cv8['folds_ell_wins']}/8 folds)",
        flush=True,
    )

    # 3. Gate 2: 100-mock recovery
    summary["gate2_mocks"] = run_mock_recovery(xe, yn, cov, is_cf, fit_ell, fit_circ)

    # 4. Gate 4: Pinwheel residual maps & m=2 Fourier test
    pinwheel = run_pinwheel_test(df_p, keep, fit_ell, fit_circ)
    summary["gate4_fourier_m2"] = pinwheel["fourier_m2"]
    (OUT_DIR / "pinwheel_maps.json").write_text(json.dumps(pinwheel, indent=2))

    # 5. Gate 7: Star-level cross-pack consistency at 250-347"
    summary["gate7_crosspack_250_347"] = run_gate7_crosspack(xm, fit_ell, fit_circ)

    # 6. §4 Uncertainty propagation
    summary["sec4_uncertainty"] = propagate_uncertainty_sec4(fit_adopted, adopted_circular)

    # 7. Write addback_ell_dr4.fits
    fits_path = write_addback_fits(fit_adopted, adopted_circular, cv8["delta_2lnL_total"])
    summary["addback_fits_path"] = str(fits_path)

    out_json = OUT_DIR / "phase2_final_summary.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"\nALL DONE -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
