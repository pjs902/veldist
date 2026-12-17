"""Phase 1a: HST (oMEGACat II) x Gaia DR4 cross-match, diagnostics, and ML add-back fits.

Purpose:
  Execute Gates 1, 2, 3 (in-sample + spatial 8-fold CV), and 5 (physical sanity) on the
  compute node using the local Gaia DR4 bulk cone (no DR4 data copied to the laptop).

Inputs (all on node):
  - $W/addback_ell/data/astrometry.fits (published oMEGACat II)
  - $W/addback_ell/data/rotation_corrected_proper_motions.fits (legacy add-back for Gate 1)
  - /nexus/posix0/MIA-astro-env/nneum/pesmith/data/oMEGACat/merged.parquet
  - /nexus/posix0/MIA-astro-env/nneum/pesmith/dr4_gc/data/NGC_5139/gaia_source_cone.parquet

Outputs (all inside $W/addback_ell/out/):
  - xmatch_hst_dr4.parquet (star-level Delta mu table, stays on node)
  - phase1a_summary.json (all diagnostics, variant fits, CV scores, physical checks)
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
import pyarrow.parquet as pq
from astropy.table import Table
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import elliptical_addback as ea  # noqa: E402

W_ROOT = Path(os.environ.get("W", "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"))
DATA_DIR = W_ROOT / "addback_ell" / "data"
OUT_DIR = W_ROOT / "addback_ell" / "out"
ASTRO_FITS = DATA_DIR / "astrometry.fits"
LEGACY_ROT_FITS = DATA_DIR / "rotation_corrected_proper_motions.fits"
MERGED_PARQUET = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/data/oMEGACat/merged.parquet")
DR4_CONE_PARQUET = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/dr4_gc/data/NGC_5139/gaia_source_cone.parquet")

R_MAX_HST_FIT = 420.0  # arcsec (HST footprint reaches ~377", + margin)
MATCH_RADIUS_MAS = 30.0


def run_gate1() -> dict[str, float]:
    """Gate 1: verify q_k = 1 reproduces legacy rotation_corrected_proper_motions.fits."""
    t_ast = Table.read(ASTRO_FITS, memmap=True)
    t_rot = Table.read(LEGACY_ROT_FITS, memmap=True)
    x_w = ea.PIXEL_SCALE_ARCSEC * (np.asarray(t_ast["x"], float) - ea.PIXEL_CENTER)
    y_n = ea.PIXEL_SCALE_ARCSEC * (np.asarray(t_ast["y"], float) - ea.PIXEL_CENTER)
    ref_x = np.asarray(t_rot["d_pmra"], float)
    ref_y = np.asarray(t_rot["d_pmdec"], float)
    fin = np.isfinite(ref_x) & np.isfinite(x_w)
    coeffs = ea.legacy_to_scaled_coeffs(ea.LEGACY_POLY_COEFFS)
    max_dx, max_dy = 0.0, 0.0
    for pa_k in (0.0, 37.0, ea.PA_KIN_DEG):
        dx, dy, _ = ea.eval_elliptical_field_west(x_w[fin], y_n[fin], coeffs, 1.0, pa_k)
        max_dx = max(max_dx, float(np.max(np.abs(dx - ref_x[fin]))))
        max_dy = max(max_dy, float(np.max(np.abs(dy - ref_y[fin]))))
    assert max_dx < 1e-14 and max_dy < 1e-14, f"Gate 1 failed: {max_dx}, {max_dy}"
    print(f"[Gate 1 PASS] max|dx|={max_dx:.3e}, max|dy|={max_dy:.3e} over {int(fin.sum()):,} stars", flush=True)
    return {"n_stars": int(fin.sum()), "max_abs_dx_masyr": max_dx, "max_abs_dy_masyr": max_dy}


def load_hst() -> pd.DataFrame:
    """Load HST astrometry + merged membership flags, verifying row alignment."""
    m = pd.read_parquet(
        MERGED_PARQUET,
        columns=[
            "ID",
            "RA",
            "DEC",
            "x",
            "y",
            "pmra_corrected",
            "pmdec_corrected",
            "pmra_corrected_err",
            "pmdec_corrected_err",
            "selection_hq_astrometry",
            "selection_hq_astrometry_and_membership",
            "F625W_corrected_mag",
            "F814W_corrected_mag",
        ],
    )
    t_ast = Table.read(ASTRO_FITS, memmap=True)
    assert len(t_ast) == len(m), (len(t_ast), len(m))
    # Verify exact row alignment on x and pmra_corrected
    ax = np.asarray(t_ast["x"], float)
    mx = m["x"].to_numpy(float)
    ok = np.isfinite(ax) & np.isfinite(mx)
    assert float(np.max(np.abs(ax[ok] - mx[ok]))) == 0.0, "astrometry.fits / merged.parquet row mismatch"
    m["gaia_hq_flag"] = np.asarray(t_ast["gaia_hq_flag"], np.int64)
    m["hst_pm_hq_flag"] = np.asarray(t_ast["hst_pm_hq_flag"], np.int64)
    m["rmax_corr_arcsec"] = np.asarray(t_ast["rmax_correction_stars"], float) * ea.PIXEL_SCALE_ARCSEC
    m["n_corr_stars"] = np.asarray(t_ast["n_correction_stars"], float)
    m["pmra_raw_err"] = np.asarray(t_ast["pmra_err"], float)
    m["pmdec_raw_err"] = np.asarray(t_ast["pmdec_err"], float)
    m["hst_row_idx"] = np.arange(len(m), dtype=np.int64)

    x_e, y_n = ea.radec_to_east_north(m["RA"].to_numpy(float), m["DEC"].to_numpy(float))
    m["x_east"] = x_e
    m["y_north"] = y_n
    m["r_arcsec"] = np.hypot(x_e, y_n)
    fin = (
        np.isfinite(m["RA"])
        & np.isfinite(m["DEC"])
        & np.isfinite(m["pmra_corrected"])
        & np.isfinite(m["pmdec_corrected"])
        & np.isfinite(m["pmra_corrected_err"])
        & np.isfinite(m["pmdec_corrected_err"])
        & (m["pmra_corrected_err"] > 0)
        & (m["pmdec_corrected_err"] > 0)
        & (m["r_arcsec"] <= R_MAX_HST_FIT)
    )
    out = m.loc[fin].reset_index(drop=True)
    print(f'Loaded HST finite PMs within {R_MAX_HST_FIT:.0f}": {len(out):,} / {len(m):,}', flush=True)
    return out


def load_dr4() -> pd.DataFrame:
    """Load Gaia DR4 cone sources within R <= 450 arcsec with finite astrometry."""
    cols = [
        "source_id",
        "astrometry_origin",
        "unreliable_astrometry",
        "ref_epoch",
        "ra",
        "dec",
        "pmra",
        "pmra_error",
        "pmdec",
        "pmdec_error",
        "pmra_pmdec_corr",
        "ruwe",
        "ipd_frac_multi_peak",
        "blended",
        "visibility_periods_used",
        "phot_g_mean_mag",
        "bp_rp",
    ]
    df = pq.read_table(DR4_CONE_PARQUET, columns=cols).to_pandas()
    for c in df.columns:
        if isinstance(df[c].dtype, pd.api.extensions.ExtensionDtype) and df[c].dtype.kind in "iubf":
            df[c] = df[c].astype("float64")
    x_e, y_n = ea.radec_to_east_north(df["ra"].to_numpy(float), df["dec"].to_numpy(float))
    df["x_east_dr4"] = x_e
    df["y_north_dr4"] = y_n
    df["r_arcsec_dr4"] = np.hypot(x_e, y_n)
    fin = (
        (df["r_arcsec_dr4"] <= R_MAX_HST_FIT + 30.0)
        & np.isfinite(df["pmra"])
        & np.isfinite(df["pmdec"])
        & np.isfinite(df["pmra_error"])
        & np.isfinite(df["pmdec_error"])
        & (df["pmra_error"] > 0)
        & (df["pmdec_error"] > 0)
    )
    out = df.loc[fin].reset_index(drop=True)
    orig_counts = out["astrometry_origin"].value_counts().to_dict()
    print(f"Loaded DR4 finite PMs within 450\": {len(out):,} (origins: {orig_counts})", flush=True)
    return out


def determine_hst_epoch_and_crossmatch(
    hst: pd.DataFrame,
    dr4: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Measure exact HST coordinate epoch vs DR4 J2017.5, propagate DR4, and perform 1-to-1 30 mas match."""
    hst_xy_mas = np.column_stack([hst["x_east"].to_numpy(float), hst["y_north"].to_numpy(float)]) * 1000.0
    dr4_xy_mas = np.column_stack([dr4["x_east_dr4"].to_numpy(float), dr4["y_north_dr4"].to_numpy(float)]) * 1000.0

    # Step 1: initial epoch determination on bright AGIS stars using bulk shift ~(-15 yr)
    # HST_pos - DR4_pos ~= dt * pm_DR4  (dt < 0 since HST master frame is ~2002.5, DR4 is 2017.5)
    dt_init = -15.0
    bright_agis = (
        (dr4["astrometry_origin"] == "all_source_astrometry")
        & (dr4["phot_g_mean_mag"] < 16.5)
        & ~(dr4["ruwe"] >= 1.4)
        & (dr4["unreliable_astrometry"] != 1)
    ).to_numpy()
    dr4_init = dr4_xy_mas[bright_agis] + dt_init * np.column_stack(
        [dr4["pmra"].to_numpy(float)[bright_agis], dr4["pmdec"].to_numpy(float)[bright_agis]]
    )
    tree_hst = cKDTree(hst_xy_mas)
    d0, idx0 = tree_hst.query(dr4_init, distance_upper_bound=250.0)
    ok0 = np.isfinite(d0)
    sub_dr4 = dr4.iloc[np.flatnonzero(bright_agis)[ok0]]
    sub_hst = hst.iloc[idx0[ok0]]
    dx_mas = (sub_hst["x_east"].to_numpy(float) - sub_dr4["x_east_dr4"].to_numpy(float)) * 1000.0
    dy_mas = (sub_hst["y_north"].to_numpy(float) - sub_dr4["y_north_dr4"].to_numpy(float)) * 1000.0
    pmx = sub_dr4["pmra"].to_numpy(float)
    pmy = sub_dr4["pmdec"].to_numpy(float)
    # Robustly fit dx = dt * pmx + c_x, dy = dt * pmy + c_y (3-sigma clip)
    keep = np.ones(len(dx_mas), dtype=bool)
    dt_fit, cx_fit, cy_fit = dt_init, 0.0, 0.0
    for _ in range(5):
        a_mat = np.zeros((2 * int(keep.sum()), 3))
        y_vec = np.concatenate([dx_mas[keep], dy_mas[keep]])
        n_k = int(keep.sum())
        a_mat[:n_k, 0] = pmx[keep]
        a_mat[:n_k, 1] = 1.0
        a_mat[n_k:, 0] = pmy[keep]
        a_mat[n_k:, 2] = 1.0
        coef, *_ = np.linalg.lstsq(a_mat, y_vec, rcond=None)
        dt_fit, cx_fit, cy_fit = float(coef[0]), float(coef[1]), float(coef[2])
        rx = dx_mas - (dt_fit * pmx + cx_fit)
        ry = dy_mas - (dt_fit * pmy + cy_fit)
        rr = np.hypot(rx, ry)
        keep = rr < max(3.0 * float(np.median(rr[keep])) * 1.4826, 20.0)
    rms_epoch = float(np.sqrt(np.mean(rr[keep] ** 2)))
    t_hst_eff = 2017.5 + dt_fit
    print(
        f"Epoch fit on {int(keep.sum()):,} bright AGIS stars: dt={dt_fit:.4f} yr (t_HST={t_hst_eff:.4f}), "
        f"offset=({cx_fit:+.2f}, {cy_fit:+.2f}) mas, RMS={rms_epoch:.2f} mas",
        flush=True,
    )

    # Step 2: propagate ALL DR4 stars to t_hst_eff (applying global frame offset cx, cy)
    # Note: for CF stars, raw pmra has Table C.1 magnitude bias (~0.5 mas/yr * 15 yr = 7.5 mas)
    # Use Table C.1-adjusted PM for propagation of CF so match is even tighter!
    cf_mask = (dr4["astrometry_origin"] == "crowded_field_source").to_numpy()
    g_mag = dr4["phot_g_mean_mag"].to_numpy(float)
    pmra_prop = dr4["pmra"].to_numpy(float) + np.where(cf_mask, -0.097 * g_mag + 1.093, 0.0)
    pmdec_prop = dr4["pmdec"].to_numpy(float) + np.where(cf_mask, -0.038 * g_mag + 0.453, 0.0)
    dr4_prop_mas = np.column_stack(
        [
            dr4_xy_mas[:, 0] + dt_fit * pmra_prop + cx_fit,
            dr4_xy_mas[:, 1] + dt_fit * pmdec_prop + cy_fit,
        ]
    )

    # Step 3: 1-to-1 mutual nearest neighbour within MATCH_RADIUS_MAS, no duplicates within 30 mas
    d_dr4_to_hst, i_dr4_to_hst = tree_hst.query(dr4_prop_mas, k=2, distance_upper_bound=MATCH_RADIUS_MAS * 2.0)
    tree_dr4 = cKDTree(dr4_prop_mas)
    d_hst_to_dr4, i_hst_to_dr4 = tree_dr4.query(hst_xy_mas, k=2, distance_upper_bound=MATCH_RADIUS_MAS * 2.0)

    n_hst = len(hst)
    cand = d_dr4_to_hst[:, 0] <= MATCH_RADIUS_MAS
    h_idx = i_dr4_to_hst[:, 0]
    # Check mutual nearest neighbour
    valid_h = cand & (h_idx < n_hst)
    dr4_indices = np.flatnonzero(valid_h)
    hst_indices = h_idx[dr4_indices]
    mutual = i_hst_to_dr4[hst_indices, 0] == dr4_indices
    # Reject duplicates: 2nd nearest neighbour <= MATCH_RADIUS_MAS in either catalogue
    no_dup_hst = d_dr4_to_hst[dr4_indices, 1] > MATCH_RADIUS_MAS
    no_dup_dr4 = d_hst_to_dr4[hst_indices, 1] > MATCH_RADIUS_MAS
    clean_1to1 = mutual & no_dup_hst & no_dup_dr4

    n_cand = int(valid_h.sum())
    n_non_mutual = int((~mutual).sum())
    n_dup = int((mutual & ~(no_dup_hst & no_dup_dr4)).sum())
    dr4_keep = dr4_indices[clean_1to1]
    hst_keep = hst_indices[clean_1to1]
    sep_mas = d_dr4_to_hst[dr4_keep, 0]
    assert len(np.unique(dr4_keep)) == len(dr4_keep)
    assert len(np.unique(hst_keep)) == len(hst_keep)

    p50, p90, p99 = np.percentile(sep_mas, [50, 90, 99])
    print(
        f"Cross-match (<= {MATCH_RADIUS_MAS:.0f} mas): candidates={n_cand:,}, non-mutual={n_non_mutual:,}, "
        f"duplicate/ambiguous={n_dup:,}, clean 1-to-1={len(dr4_keep):,} "
        f"(sep p50={p50:.2f}, p90={p90:.2f}, p99={p99:.2f} mas)",
        flush=True,
    )

    h_sub = hst.iloc[hst_keep].reset_index(drop=True)
    d_sub = dr4.iloc[dr4_keep].reset_index(drop=True)
    xm = pd.concat([h_sub, d_sub], axis=1)
    xm["match_sep_mas"] = sep_mas

    # Compute tangent-plane DR4 PMs + covariances, bulk & perspective subtraction (matches gaia_dr4_veldist)
    ra_d = xm["ra"].to_numpy(float)
    dec_d = xm["dec"].to_numpy(float)
    x_e = xm["x_east"].to_numpy(float)
    y_n = xm["y_north"].to_numpy(float)
    cf = (xm["astrometry_origin"] == "crowded_field_source").to_numpy()
    g = xm["phot_g_mean_mag"].to_numpy(float)
    pmra_raw = xm["pmra"].to_numpy(float)
    pmdec_raw = xm["pmdec"].to_numpy(float)
    pmra_cf = pmra_raw + np.where(cf, -0.097 * g + 1.093, 0.0)
    pmdec_cf = pmdec_raw + np.where(cf, -0.038 * g + 0.453, 0.0)

    e_pmra = xm["pmra_error"].to_numpy(float)
    e_pmdec = xm["pmdec_error"].to_numpy(float)
    corr = np.nan_to_num(xm["pmra_pmdec_corr"].to_numpy(float), nan=0.0)

    mu_e_raw, mu_n_raw, cov_dr4 = ea.pmradec_to_east_north_and_cov(
        pmra_raw, pmdec_raw, ra_d, dec_d, e_pmra, e_pmdec, corr
    )
    mu_e_cf, mu_n_cf, _ = ea.pmradec_to_east_north_and_cov(pmra_cf, pmdec_cf, ra_d, dec_d)
    assert cov_dr4 is not None

    # Subtract bulk (-3.2490, -6.7217) and analytic perspective (D=5.494, v_sys=232.9)
    pe, pn = ea.perspective_pm_east_north(x_e, y_n)
    xm["dr4_mu_e_raw"] = mu_e_raw - ea.MU_BULK_EAST - pe
    xm["dr4_mu_n_raw"] = mu_n_raw - ea.MU_BULK_NORTH - pn
    xm["dr4_mu_e_cfcorr"] = mu_e_cf - ea.MU_BULK_EAST - pe
    xm["dr4_mu_n_cfcorr"] = mu_n_cf - ea.MU_BULK_NORTH - pn

    # Star-level Delta mu = mu_DR4 - mu_HST_rel (both East-positive, North-positive)
    xm["dmu_e_raw"] = xm["dr4_mu_e_raw"] - xm["pmra_corrected"].to_numpy(float)
    xm["dmu_n_raw"] = xm["dr4_mu_n_raw"] - xm["pmdec_corrected"].to_numpy(float)
    xm["dmu_e_cfcorr"] = xm["dr4_mu_e_cfcorr"] - xm["pmra_corrected"].to_numpy(float)
    xm["dmu_n_cfcorr"] = xm["dr4_mu_n_cfcorr"] - xm["pmdec_corrected"].to_numpy(float)

    # Save total covariance components C_DR4 + C_HST
    xm["cov_dr4_ee"] = cov_dr4[:, 0, 0]
    xm["cov_dr4_nn"] = cov_dr4[:, 1, 1]
    xm["cov_dr4_en"] = cov_dr4[:, 0, 1]
    xm["cov_hst_ee"] = xm["pmra_corrected_err"].to_numpy(float) ** 2
    xm["cov_hst_nn"] = xm["pmdec_corrected_err"].to_numpy(float) ** 2

    # Quality flags (explicitly track every cut; no blending cut by default per doc 14 §3)
    xm["q_hst_hq"] = xm["selection_hq_astrometry_and_membership"] == 1
    xm["q_dr4_origin"] = xm["astrometry_origin"].isin(["all_source_astrometry", "crowded_field_source"])
    xm["q_dr4_unrel"] = xm["unreliable_astrometry"] != 1
    xm["q_dr4_ruwe"] = ~(xm["ruwe"] >= 1.4)
    xm["q_dr4_ipd"] = ~(xm["ipd_frac_multi_peak"] > 10)
    xm["q_dr4_vis"] = ~(xm["visibility_periods_used"] < 10)
    xm["q_dr4_noblend"] = ~(xm["blended"] > 0)
    xm["q_base"] = (
        xm["q_hst_hq"] & xm["q_dr4_origin"] & xm["q_dr4_unrel"] & xm["q_dr4_ruwe"] & xm["q_dr4_ipd"] & xm["q_dr4_vis"]
    )

    stats = {
        "epoch_fit": {
            "n_bright_agis": int(keep.sum()),
            "dt_yr": dt_fit,
            "t_hst_eff": t_hst_eff,
            "offset_e_mas": cx_fit,
            "offset_n_mas": cy_fit,
            "rms_mas": rms_epoch,
        },
        "match": {
            "radius_mas": MATCH_RADIUS_MAS,
            "n_candidates": n_cand,
            "n_non_mutual": n_non_mutual,
            "n_duplicates_rejected": n_dup,
            "n_clean_1to1": int(len(xm)),
            "sep_p50_mas": float(np.median(sep_mas)),
            "sep_p90_mas": float(np.percentile(sep_mas, 90)),
            "sep_p99_mas": float(np.percentile(sep_mas, 99)),
        },
        "cut_funnel": {
            "clean_1to1": int(len(xm)),
            "hst_hq": int(xm["q_hst_hq"].sum()),
            "base_no_blend_cut": int(xm["q_base"].sum()),
            "base_agis": int((xm["q_base"] & (xm["astrometry_origin"] == "all_source_astrometry")).sum()),
            "base_cf": int((xm["q_base"] & (xm["astrometry_origin"] == "crowded_field_source")).sum()),
            "base_with_blended0": int((xm["q_base"] & xm["q_dr4_noblend"]).sum()),
            "base_gaia_hq_flag": int((xm["q_base"] & (xm["gaia_hq_flag"] == 1)).sum()),
        },
        "local_corr_kernel_arcsec": {
            "p5": float(np.nanpercentile(xm.loc[xm["q_base"], "rmax_corr_arcsec"], 5)),
            "p50": float(np.nanpercentile(xm.loc[xm["q_base"], "rmax_corr_arcsec"], 50)),
            "p95": float(np.nanpercentile(xm.loc[xm["q_base"], "rmax_corr_arcsec"], 95)),
            "max": float(np.nanmax(xm.loc[xm["q_base"], "rmax_corr_arcsec"])),
        },
    }
    return xm, stats


def origin_magnitude_diagnostics(xm: pd.DataFrame) -> list[dict[str, Any]]:
    """Diagnose AGIS vs CF (raw and Table C.1 corrected) Delta mu vs G and R."""
    base = xm.loc[xm["q_base"]].copy()
    r = base["r_arcsec"].to_numpy(float)
    xe = base["x_east"].to_numpy(float)
    yn = base["y_north"].to_numpy(float)
    rows: list[dict[str, Any]] = []
    for label, col_e, col_n, orig in [
        ("AGIS", "dmu_e_raw", "dmu_n_raw", "all_source_astrometry"),
        ("CF_raw", "dmu_e_raw", "dmu_n_raw", "crowded_field_source"),
        ("CF_tableC1", "dmu_e_cfcorr", "dmu_n_cfcorr", "crowded_field_source"),
    ]:
        sel_o = (base["astrometry_origin"] == orig).to_numpy()
        de = base[col_e].to_numpy(float)
        dn = base[col_n].to_numpy(float)
        # Radial and CCW-in-xWest tangential (positive for omega Cen rotation)
        mu_r = (xe * de + yn * dn) / np.maximum(r, 1e-6)
        mu_t_w = (yn * de - xe * dn) / np.maximum(r, 1e-6)
        g = base["phot_g_mean_mag"].to_numpy(float)
        for g0, g1 in [(10, 15), (15, 17), (17, 18), (18, 19), (19, 20), (20, 21.5)]:
            m = sel_o & (g >= g0) & (g < g1) & (r >= 60.0) & (r <= 360.0)
            if int(m.sum()) < 20:
                continue
            rows.append(
                {
                    "group": label,
                    "G_bin": f"{g0}-{g1}",
                    "n": int(m.sum()),
                    "med_dmu_E": float(np.median(de[m])),
                    "med_dmu_N": float(np.median(dn[m])),
                    "med_mu_R": float(np.median(mu_r[m])),
                    "med_mu_T_west": float(np.median(mu_t_w[m])),
                    "mad_dmu_E": float(1.4826 * np.median(np.abs(de[m] - np.median(de[m])))),
                    "med_err_E": float(
                        np.median(
                            np.sqrt(base["cov_dr4_ee"].to_numpy(float)[m] + base["cov_hst_ee"].to_numpy(float)[m])
                        )
                    ),
                }
            )
    print('\n=== AGIS vs CF (raw vs Table C.1) diagnostic (R = 60-360") ===', flush=True)
    print(pd.DataFrame(rows).round(4).to_string(index=False), flush=True)
    return rows


def build_cov(df: pd.DataFrame, s_cf_scale: float = 1.0) -> np.ndarray:
    """Assemble per-star 2x2 total covariance C_DR4 + C_HST."""
    scale = np.where((df["astrometry_origin"] == "crowded_field_source").to_numpy(), s_cf_scale**2, 1.0)
    cov = np.zeros((len(df), 2, 2), dtype=np.float64)
    cov[:, 0, 0] = scale * df["cov_dr4_ee"].to_numpy(float) + df["cov_hst_ee"].to_numpy(float)
    cov[:, 1, 1] = scale * df["cov_dr4_nn"].to_numpy(float) + df["cov_hst_nn"].to_numpy(float)
    cov[:, 0, 1] = scale * df["cov_dr4_en"].to_numpy(float)
    cov[:, 1, 0] = cov[:, 0, 1]
    return cov


def fit_variant(
    df: pd.DataFrame,
    name: str,
    col_e: str,
    col_n: str,
    *,
    s_cf_scale: float = 1.0,
    clip_sigma: float | None = 5.0,
    run_extras: bool = False,
) -> dict[str, Any]:
    """Fit elliptical + circular ML models on a selected subset, with optional Mahalanobis clip and CV."""
    t0 = time.time()
    xe = df["x_east"].to_numpy(float)
    yn = df["y_north"].to_numpy(float)
    de = df[col_e].to_numpy(float)
    dn = df[col_n].to_numpy(float)
    cov = build_cov(df, s_cf_scale=s_cf_scale)

    # Initial gross outlier guard (|dmu| < 3 mas/yr) then optional iterative Mahalanobis clip
    keep = np.hypot(de, dn) < 3.0
    n_gross = int((~keep).sum())
    fit_ell = ea.fit_addback_ml(xe[keep], yn[keep], de[keep], dn[keep], cov[keep], circular=False)
    n_mclip = 0
    if clip_sigma is not None:
        thresh2 = clip_sigma**2
        for _ in range(3):
            pe, pn = ea.eval_field_with_nuisance_east(xe, yn, fit_ell.popt, circular=False)
            d2 = ea.mahalanobis_sq_2d(de, dn, pe, pn, cov, fit_ell.jitter_s)
            new_keep = (np.hypot(de, dn) < 3.0) & (d2 <= thresh2)
            if np.array_equal(new_keep, keep):
                break
            keep = new_keep
            fit_ell = ea.fit_addback_ml(xe[keep], yn[keep], de[keep], dn[keep], cov[keep], circular=False)
        n_mclip = int((~keep).sum()) - n_gross

    fit_circ = ea.fit_addback_ml(xe[keep], yn[keep], de[keep], dn[keep], cov[keep], circular=True)
    pe, pn = ea.eval_field_with_nuisance_east(xe[keep], yn[keep], fit_ell.popt, circular=False)
    d2_final = ea.mahalanobis_sq_2d(de[keep], dn[keep], pe, pn, cov[keep], fit_ell.jitter_s)
    err_ell = np.sqrt(np.clip(np.diag(fit_ell.pcov), 0.0, None))
    err_circ = np.sqrt(np.clip(np.diag(fit_circ.pcov), 0.0, None))

    def pack_fit(f: ea.FitResult, e: np.ndarray) -> dict[str, Any]:
        return {
            "names": f.names,
            "popt": [float(v) for v in f.popt],
            "perr": [float(v) for v in e],
            "pcov": f.pcov.tolist(),
            "q_k": f.q_k,
            "pa_k_deg": f.pa_k_deg,
            "jitter_s": f.jitter_s,
            "nll": f.nll,
            "n_stars": f.n_stars,
            "success": f.success,
        }

    out: dict[str, Any] = {
        "variant": name,
        "n_input": int(len(df)),
        "n_gross_removed": n_gross,
        "n_mclip_removed": n_mclip,
        "n_used": int(keep.sum()),
        "clip_sigma": clip_sigma,
        "s_cf_scale": s_cf_scale,
        "red_chi2_ell_2dof": float(np.mean(d2_final) / 2.0),
        "elliptical": pack_fit(fit_ell, err_ell),
        "circular": pack_fit(fit_circ, err_circ),
        "delta_2lnL_insample": float(2.0 * (fit_circ.nll - fit_ell.nll)),
    }

    if run_extras:
        fit_rad = ea.fit_addback_ml(
            xe[keep], yn[keep], de[keep], dn[keep], cov[keep], circular=False, include_radial=True
        )
        err_rad = np.sqrt(np.clip(np.diag(fit_rad.pcov), 0.0, None))
        rad_idx = fit_rad.names.index("alpha_rad")
        out["radial_nuisance"] = {
            "alpha_rad_at_300": float(fit_rad.popt[rad_idx]),
            "e_alpha_rad": float(err_rad[rad_idx]),
            "delta_2lnL": float(2.0 * (fit_ell.nll - fit_rad.nll)),
        }
        fit_qs = ea.fit_addback_ml(
            xe[keep], yn[keep], de[keep], dn[keep], cov[keep], circular=False, include_q_slope=True
        )
        err_qs = np.sqrt(np.clip(np.diag(fit_qs.pcov), 0.0, None))
        qs_idx = fit_qs.names.index("q_slope")
        out["q_slope_check"] = {
            "q0": float(fit_qs.popt[fit_qs.names.index("q_k")]),
            "q_slope_per_300": float(fit_qs.popt[qs_idx]),
            "e_q_slope": float(err_qs[qs_idx]),
            "delta_2lnL": float(2.0 * (fit_ell.nll - fit_qs.nll)),
        }
        bs_ell = ea.fit_bspline_ml(xe[keep], yn[keep], de[keep], dn[keep], cov[keep], circular=False)
        bs_circ = ea.fit_bspline_ml(xe[keep], yn[keep], de[keep], dn[keep], cov[keep], circular=True)
        out["bspline_check"] = {
            "n_params_ell": bs_ell["n_params"],
            "nll_ell": bs_ell["nll"],
            "nll_circ": bs_circ["nll"],
            "delta_2lnL_bspline_vs_poly_ell": float(2.0 * (fit_ell.nll - bs_ell["nll"])),
            "delta_2lnL_ell_vs_circ_bspline": float(2.0 * (bs_circ["nll"] - bs_ell["nll"])),
            "q_k_bspline": float(bs_ell["popt"][-5]),
            "pa_k_bspline": float(bs_ell["popt"][-4] % 180.0),
        }
        out["spatial_kfold_cv"] = ea.spatial_kfold_cv(
            xe[keep],
            yn[keep],
            de[keep],
            dn[keep],
            cov[keep],
            n_folds=8,
            p0_ell=fit_ell.popt,
            p0_circ=fit_circ.popt,
        )

    dt_s = time.time() - t0
    q_i = fit_ell.names.index("q_k")
    pa_i = fit_ell.names.index("pa_k_deg")
    be_i = fit_ell.names.index("bulk_e")
    bn_i = fit_ell.names.index("bulk_n")
    cv_msg = (
        f" | 8-fold CV d(2lnL)={out['spatial_kfold_cv']['delta_2lnL_total']:+.1f} "
        f"({out['spatial_kfold_cv']['folds_ell_wins']}/8 folds)"
        if run_extras
        else ""
    )
    print(
        f"[{name:22s}] N={out['n_used']:6,d} (rm {n_gross}+{n_mclip}) | "
        f"q_k={fit_ell.q_k:.4f}+-{err_ell[q_i]:.4f} PA_k={fit_ell.pa_k_deg:.2f}+-{err_ell[pa_i]:.2f} | "
        f"s={fit_ell.jitter_s:.4f} bulk=({fit_ell.popt[be_i]:+.4f},{fit_ell.popt[bn_i]:+.4f}) | "
        f"d(2lnL)={out['delta_2lnL_insample']:+.1f}{cv_msg} ({dt_s:.1f}s)",
        flush=True,
    )
    return out


def main() -> None:
    """Run Phase 1a cross-match, diagnostics, and variant ML fits."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"code_hash": ea.code_sha256()}
    summary["gate1"] = run_gate1()

    hst = load_hst()
    dr4 = load_dr4()
    xm, xmatch_stats = determine_hst_epoch_and_crossmatch(hst, dr4)
    summary["xmatch"] = xmatch_stats
    xm.to_parquet(OUT_DIR / "xmatch_hst_dr4.parquet", index=False)
    print(f"Wrote {OUT_DIR / 'xmatch_hst_dr4.parquet'} ({len(xm):,} rows)", flush=True)

    summary["origin_mag_diag"] = origin_magnitude_diagnostics(xm)

    # Fit variants
    base = xm.loc[xm["q_base"]].reset_index(drop=True)
    agis = base.loc[base["astrometry_origin"] == "all_source_astrometry"].reset_index(drop=True)
    cf_only = base.loc[base["astrometry_origin"] == "crowded_field_source"].reset_index(drop=True)
    noblend = base.loc[base["q_dr4_noblend"]].reset_index(drop=True)
    gaia_hq = base.loc[base["gaia_hq_flag"] == 1].reset_index(drop=True)
    agis_noblend = agis.loc[agis["q_dr4_noblend"]].reset_index(drop=True)

    print("\n=== Fitting variants ===", flush=True)
    variants: dict[str, Any] = {}
    variants["all_cfcorr"] = fit_variant(base, "all_cfcorr", "dmu_e_cfcorr", "dmu_n_cfcorr", run_extras=True)
    variants["all_cfcorr_unclipped"] = fit_variant(
        base, "all_cfcorr_unclipped", "dmu_e_cfcorr", "dmu_n_cfcorr", clip_sigma=None
    )
    variants["all_cfcorr_s112"] = fit_variant(base, "all_cfcorr_s112", "dmu_e_cfcorr", "dmu_n_cfcorr", s_cf_scale=1.12)
    variants["all_cfcorr_blended0"] = fit_variant(
        noblend, "all_cfcorr_blended0", "dmu_e_cfcorr", "dmu_n_cfcorr", run_extras=True
    )
    variants["agis_only"] = fit_variant(agis, "agis_only", "dmu_e_raw", "dmu_n_raw", run_extras=True)
    variants["agis_blended0"] = fit_variant(agis_noblend, "agis_blended0", "dmu_e_raw", "dmu_n_raw")
    variants["cf_only_cfcorr"] = fit_variant(cf_only, "cf_only_cfcorr", "dmu_e_cfcorr", "dmu_n_cfcorr")
    variants["all_raw_nocfcorr"] = fit_variant(base, "all_raw_nocfcorr", "dmu_e_raw", "dmu_n_raw")
    variants["gaia_hq_cfcorr"] = fit_variant(gaia_hq, "gaia_hq_cfcorr", "dmu_e_cfcorr", "dmu_n_cfcorr")
    summary["variants"] = variants

    out_json = OUT_DIR / "phase1a_summary.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"\nWrote {out_json}", flush=True)


if __name__ == "__main__":
    main()
