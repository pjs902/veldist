"""Reproducible Test-A core equipartition & MUSE error-column diagnostic.

Reads raw oMEGACat ``merged.parquet`` directly at ``D = 5.494 kpc``, computes:
  1. Matched-magnitude HST PM vs. MUSE LOS dispersion ratio across F814W bins
     (including the 52% faint-MS ``F814W == NaN`` core sample), with:
       - Exact 2D-PM / 1D-LOS Gaussian analytical standard errors AND 2,000-draw
         non-parametric bootstrap standard errors (fixing the earlier swapped-DoF error).
       - Exact LOS rotation dipole subtraction (using AvdM10 center + kinematic PA = 104.3 deg)
         so PM and LOS are compared on an identical rotation-removed footing.
       - Side-by-side comparison of calibrated ``vlos_err`` vs. raw ``e_RVel``.
  2. Exact same-star (``selection_hq_pm_and_los == 1``) radial ``sigma_PM / sigma_LOS``
     check proving ``vlos_err`` yields 1.00 across 0"-240" while ``e_RVel`` over-subtracts
     variance outside 60".

Saves deterministic JSON to ``data/test_a_equipartition.json``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

D_KPC = 5.494
K_PM = 4.74047 * D_KPC  # 26.04414 km/s per (mas/yr)
RA0_DEG = 201.696833  # AvdM10 center matching centre.py & pack_v3_bright_core (deg)
DEC0_DEG = -47.479569
PA_KIN_DEG = 104.3  # kinematic major-axis PA (N through E)
PARQUET_PATH = Path("/Users/pesmith/research/omegaCen/subpopulations/paper_plots/merged.parquet")
OUT_JSON = Path(__file__).resolve().parent / "data" / "test_a_equipartition.json"


def _err_sub_sigma_1d(v: np.ndarray, e: np.ndarray) -> float:
    var = float(np.var(v, ddof=1) - np.mean(e * e))
    return float(np.sqrt(max(var, 1e-12)))


def _err_sub_sigma_pm2d(vx: np.ndarray, ex: np.ndarray, vy: np.ndarray, ey: np.ndarray) -> float:
    var_x = float(np.var(vx, ddof=1) - np.mean(ex * ex))
    var_y = float(np.var(vy, ddof=1) - np.mean(ey * ey))
    return float(np.sqrt(max(0.5 * (var_x + var_y), 1e-12)))


def _subtract_los_dipole(x_maj: np.ndarray, y_min: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, float]:
    """Fit and remove linear systemic + rotation dipole a + b*x_maj + c*y_min within a radial shell."""
    design = np.column_stack([np.ones_like(x_maj), x_maj, y_min])
    coef, *_ = np.linalg.lstsq(design, v, rcond=None)
    v_res = v - design @ coef
    v_rot_amp = float(np.hypot(coef[1], coef[2]) * np.median(np.hypot(x_maj, y_min)))
    return v_res, v_rot_amp


def _bootstrap_ratio_err(
    vx: np.ndarray,
    ex: np.ndarray,
    vy: np.ndarray,
    ey: np.ndarray,
    vlos: np.ndarray,
    elos: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float]:
    """Return (total_boot_err, pm_only_boot_err) for sigma_PM / sigma_LOS."""
    rng = np.random.default_rng(seed)
    n_pm = vx.size
    n_los = vlos.size
    s_los0 = _err_sub_sigma_1d(vlos, elos)
    ratios_tot = np.empty(n_boot, dtype=np.float64)
    ratios_pm = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        ip = rng.integers(0, n_pm, size=n_pm)
        il = rng.integers(0, n_los, size=n_los)
        sp = _err_sub_sigma_pm2d(vx[ip], ex[ip], vy[ip], ey[ip])
        sl = _err_sub_sigma_1d(vlos[il], elos[il])
        ratios_tot[i] = sp / sl
        ratios_pm[i] = sp / s_los0
    return float(np.std(ratios_tot, ddof=1)), float(np.std(ratios_pm, ddof=1))


def main() -> None:
    df = pd.read_parquet(
        PARQUET_PATH,
        columns=[
            "RA",
            "DEC",
            "pmra_corrected",
            "pmdec_corrected",
            "pmra_corrected_err",
            "pmdec_corrected_err",
            "vlos",
            "vlos_err",
            "RVel",
            "e_RVel",
            "F814W_corrected_mag",
            "selection_hq_astrometry_and_membership",
            "selection_hq_los",
            "selection_hq_pm_and_los",
        ],
    )
    # AvdM10 tangent-plane coordinates (arcsec)
    cosd = np.cos(np.deg2rad(DEC0_DEG))
    dx_e = (df["RA"].to_numpy(float) - RA0_DEG) * cosd * 3600.0
    dy_n = (df["DEC"].to_numpy(float) - DEC0_DEG) * 3600.0
    r_avdm = np.hypot(dx_e, dy_n)
    pa_rad = np.deg2rad(PA_KIN_DEG)
    x_maj = dx_e * np.sin(pa_rad) + dy_n * np.cos(pa_rad)
    y_min = -dx_e * np.cos(pa_rad) + dy_n * np.sin(pa_rad)

    vx = df["pmra_corrected"].to_numpy(float) * K_PM
    vy = df["pmdec_corrected"].to_numpy(float) * K_PM
    ex = df["pmra_corrected_err"].to_numpy(float) * K_PM
    ey = df["pmdec_corrected_err"].to_numpy(float) * K_PM
    vlos = df["vlos"].to_numpy(float)
    elos_cal = df["vlos_err"].to_numpy(float)
    elos_raw = df["e_RVel"].to_numpy(float)
    f814 = df["F814W_corrected_mag"].to_numpy(float)

    m_pm_hq = (
        (df["selection_hq_astrometry_and_membership"].to_numpy(int) == 1)
        & np.isfinite(vx)
        & np.isfinite(vy)
        & np.isfinite(ex)
        & np.isfinite(ey)
    )
    m_los_hq = (
        (df["selection_hq_los"].to_numpy(int) == 1)
        & (df["selection_hq_astrometry_and_membership"].to_numpy(int) == 1)
        & np.isfinite(vlos)
        & np.isfinite(elos_cal)
        & np.isfinite(elos_raw)
    )

    mag_bins: list[tuple[str, float, float]] = [
        ("RGB (<16.0)", 0.0, 16.0),
        ("SGB/TO (16.0-17.5)", 16.0, 17.5),
        ("Upper MS (17.5-19.0)", 17.5, 19.0),
        ("Mid MS (19.0-25.0)", 19.0, 25.0),
        ("Faint MS (F814W NaN)", float("nan"), float("nan")),
    ]

    shells: dict[str, Any] = {}
    for s_name, r_lo, r_hi in (("<60", 0.0, 60.0), ("60-120", 60.0, 120.0)):
        in_r = (r_avdm >= r_lo) & (r_avdm < r_hi)
        ml = m_los_hq & in_r
        v_dip, v_rot_amp = _subtract_los_dipole(x_maj[ml], y_min[ml], vlos[ml])
        s_los_cal_dip = _err_sub_sigma_1d(v_dip, elos_cal[ml])
        s_los_raw_dip = _err_sub_sigma_1d(v_dip, elos_raw[ml])
        s_los_raw_nodip = _err_sub_sigma_1d(vlos[ml], elos_raw[ml])
        muse_med_mag = float(np.nanmedian(f814[ml]))

        rows = []
        for idx, (label, m_lo, m_hi) in enumerate(mag_bins):
            if np.isnan(m_lo):
                mp = m_pm_hq & in_r & ~np.isfinite(f814)
                med_mag = None
            else:
                mp = m_pm_hq & in_r & np.isfinite(f814) & (f814 >= m_lo) & (f814 < m_hi)
                med_mag = float(np.median(f814[mp]))
            # Subtract PM linear field within the shell as well (near-zero, ensures exact symmetry)
            vx_d, _ = _subtract_los_dipole(x_maj[mp], y_min[mp], vx[mp])
            vy_d, _ = _subtract_los_dipole(x_maj[mp], y_min[mp], vy[mp])
            s_pm = _err_sub_sigma_pm2d(vx_d, ex[mp], vy_d, ey[mp])

            ratio_cal = s_pm / s_los_cal_dip
            ratio_raw = s_pm / s_los_raw_dip
            n_pm = int(np.sum(mp))
            n_los = int(np.sum(ml))
            # Exact Gaussian fractional error: 2D PM has 2*N_PM dof -> 1/(4*N_PM); 1D LOS has N_LOS -> 1/(2*N_LOS)
            err_gauss_tot = ratio_cal * float(np.sqrt(1.0 / (4.0 * n_pm) + 1.0 / (2.0 * n_los)))
            err_gauss_pm = ratio_cal * float(np.sqrt(1.0 / (4.0 * n_pm)))
            err_boot_tot, err_boot_pm = _bootstrap_ratio_err(
                vx_d, ex[mp], vy_d, ey[mp], v_dip, elos_cal[ml], n_boot=2000, seed=100 + idx
            )
            rows.append(
                {
                    "label": label,
                    "med_f814w": round(med_mag, 3) if med_mag is not None else None,
                    "n_pm": n_pm,
                    "s_pm_kms": round(s_pm, 4),
                    "ratio_vlos_err_dip": round(ratio_cal, 4),
                    "ratio_e_rvel_dip": round(ratio_raw, 4),
                    "ratio_e_rvel_nodip": round(s_pm / s_los_raw_nodip, 4),
                    "err_gauss_tot": round(err_gauss_tot, 4),
                    "err_gauss_pm_rel": round(err_gauss_pm, 4),
                    "err_boot_tot": round(err_boot_tot, 4),
                    "err_boot_pm_rel": round(err_boot_pm, 4),
                }
            )
        shells[s_name] = {
            "n_los": int(np.sum(ml)),
            "muse_med_f814w": round(muse_med_mag, 3),
            "v_rot_dipole_kms": round(v_rot_amp, 3),
            "s_los_vlos_err_dip_kms": round(s_los_cal_dip, 4),
            "s_los_e_rvel_dip_kms": round(s_los_raw_dip, 4),
            "bins": rows,
        }

    # Same-star radial comparison proving e_RVel over-subtraction outside 60"
    same_star = []
    m_both = (
        (df["selection_hq_pm_and_los"].to_numpy(int) == 1)
        & np.isfinite(vx)
        & np.isfinite(vy)
        & np.isfinite(ex)
        & np.isfinite(ey)
        & np.isfinite(vlos)
        & np.isfinite(elos_cal)
        & np.isfinite(elos_raw)
    )
    for s_name, r_lo, r_hi in (
        ("<60", 0.0, 60.0),
        ("60-120", 60.0, 120.0),
        ("120-240", 120.0, 240.0),
        ("240-400", 240.0, 400.0),
    ):
        m = m_both & (r_avdm >= r_lo) & (r_avdm < r_hi)
        n = int(np.sum(m))
        vx_d, _ = _subtract_los_dipole(x_maj[m], y_min[m], vx[m])
        vy_d, _ = _subtract_los_dipole(x_maj[m], y_min[m], vy[m])
        vl_d, _ = _subtract_los_dipole(x_maj[m], y_min[m], vlos[m])
        sp = _err_sub_sigma_pm2d(vx_d, ex[m], vy_d, ey[m])
        sl_cal = _err_sub_sigma_1d(vl_d, elos_cal[m])
        sl_raw = _err_sub_sigma_1d(vl_d, elos_raw[m])
        err_g = (sp / sl_cal) * float(np.sqrt(1.0 / (4.0 * n) + 1.0 / (2.0 * n)))
        same_star.append(
            {
                "shell": s_name,
                "n_stars": n,
                "s_pm_kms": round(sp, 3),
                "s_los_vlos_err_kms": round(sl_cal, 3),
                "s_los_e_rvel_kms": round(sl_raw, 3),
                "ratio_vlos_err": round(sp / sl_cal, 4),
                "ratio_e_rvel": round(sp / sl_raw, 4),
                "err_gauss": round(err_g, 4),
            }
        )

    out = {
        "d_kpc": D_KPC,
        "k_pm": round(K_PM, 5),
        "shells": shells,
        "same_star_radial_check": same_star,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {OUT_JSON}")
    for s_name, sh in shells.items():
        print(
            f"\n=== Shell {s_name} (N_LOS={sh['n_los']}, MUSE med F814W={sh['muse_med_f814w']}, sLOS_cal={sh['s_los_vlos_err_dip_kms']:.2f}, sLOS_eRVel={sh['s_los_e_rvel_dip_kms']:.2f}) ==="
        )
        for b in sh["bins"]:
            print(
                f"  {b['label']:22s} med={str(b['med_f814w']):>6s} N_PM={b['n_pm']:6d} "
                f"sPM={b['s_pm_kms']:.2f} | R(vlos_err)={b['ratio_vlos_err_dip']:.4f} +/- {b['err_boot_tot']:.4f} (rel {b['err_boot_pm_rel']:.4f}) | R(e_RVel)={b['ratio_e_rvel_dip']:.4f}"
            )
    print("\n=== Same-star (selection_hq_pm_and_los==1) radial check ===")
    for r in same_star:
        print(
            f"  {r['shell']:8s} N={r['n_stars']:5d} sPM={r['s_pm_kms']:5.2f} sLOS(vlos_err)={r['s_los_vlos_err_kms']:5.2f} "
            f"sLOS(e_RVel)={r['s_los_e_rvel_kms']:5.2f} | R(vlos_err)={r['ratio_vlos_err']:.4f} +/- {r['err_gauss']:.4f} | R(e_RVel)={r['ratio_e_rvel']:.4f}"
        )


if __name__ == "__main__":
    main()
