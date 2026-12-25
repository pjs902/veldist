"""Paper figure r2: cumulative 3D enclosed mass profile and tidally truncated oblate escape velocity.

usage: python r2_mass_escape.py PACK_DIR [OUT_NAME] [POT_SUMMARY.json]
Matches specphot-models/scripts/figstyle.py personal styling via figstyle_ocen.py.
Computes exact 3D enclosed mass and exact oblate axisymmetric MGE escape velocity (Cappellari 2002 Eq. 12)
with Milky Way tidal truncation at r_t = 2800" directly from the Paper I MGEs (mge_refit_sea,
mge_plummer_a92_unit1e5, mge_sbh_cmc5e3), overplotted with all 12 fast-moving central stars
(Goold+26 A-E, H-L; Haberle+24 F, G rescaled to d = 5494 pc).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table
from scipy.special import erf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle_ocen as fs  # noqa: E402

G_PC_KMS2_MSUN = 4.30091727e-3
DIST_PC = 5494.0
PC_PER_ARCSEC = DIST_PC / 206264.80624709636
DIST_SCALE = 5.494 / 5.43
R_TIDAL_ARCSEC = 2800.0
BH_SOFT_ARCSEC = 0.01

# All 12 fast stars: label, dx["], dy["], v2d_5.43, e2d_5.43, vlos, elos
FAST_STARS: tuple[tuple[str, float, float, float, float, float, float], ...] = (
    ("A", -0.2141, -0.0180, 113.47, 2.06, 53.06, 23.51),
    ("B", 0.1654, -0.5004, 70.75, 2.37, 0.11, 3.32),
    ("C", -0.4526, 0.7704, 96.83, 2.15, -84.70, 5.43),
    ("D", 0.0341, 0.8676, 76.33, 2.31, -42.46, 10.49),
    ("E", 1.1289, -0.6444, 65.87, 1.67, 5.82, 6.76),
    ("F", 2.1399, 1.1034, 67.40, 0.40, float("nan"), float("nan")),
    ("G", -1.7007, 1.8378, 66.20, 1.90, float("nan"), float("nan")),
    ("H", 1.3577, 0.1944, 45.41, 2.41, 46.93, 5.89),
    ("I", -0.6691, 1.2096, 60.57, 5.42, -18.29, 12.15),
    ("J", 1.4160, -0.1872, 52.21, 2.25, -35.16, 5.23),
    ("K", -0.7007, 1.3932, 38.88, 3.17, 86.88, 9.99),
    ("L", 1.6642, 0.0036, 40.82, 2.00, -55.41, 7.78),
)


def read_mge(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tbl = Table.read(fs.uses(path))
    return np.asarray(tbl["I"], float), np.asarray(tbl["sigma"], float), np.asarray(tbl["q"], float)


def mge_masses_and_sig_pc(I: np.ndarray, sig_arc: np.ndarray, q: np.ndarray, scale_m: float = 1.0, scale_r: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sig_pc = sig_arc * scale_r * PC_PER_ARCSEC
    mass = 2.0 * np.pi * I * scale_m * q * (sig_arc * PC_PER_ARCSEC) ** 2
    return mass, sig_pc, q


def enclosed_mass_3d(r_pc: np.ndarray, mass: np.ndarray, sig_pc: np.ndarray) -> np.ndarray:
    """Spherical-equivalent cumulative 3D mass M(<r) of a sum of Gaussians."""
    u = r_pc[:, None] / (np.sqrt(2.0) * sig_pc[None, :])
    frac = erf(u) - (2.0 / np.sqrt(np.pi)) * u * np.exp(-u**2)
    return np.asarray((mass[None, :] * frac).sum(axis=1), dtype=float)


def phi_oblate_sphavg(r_pc: np.ndarray, mass: np.ndarray, sig_pc: np.ndarray, q_obs: np.ndarray, inc_deg: float) -> np.ndarray:
    """Exact oblate axisymmetric MGE potential (Cappellari 2002 Eq. 12), sphere-averaged."""
    sin_i = np.sin(np.radians(inc_deg))
    cos_i = np.cos(np.radians(inc_deg))
    q_int = np.sqrt(np.clip((q_obs**2 - cos_i**2) / max(sin_i**2, 1e-6), 1e-4, 1.0))
    e2 = 1.0 - q_int**2
    x_gl, w_gl = np.polynomial.legendre.leggauss(48)
    t = 0.5 * (x_gl + 1.0)
    wt = 0.5 * w_gl
    r2 = np.atleast_1d(r_pc).astype(float)[:, None, None] ** 2
    t2 = t[None, None, :] ** 2
    e2_b = e2[None, :, None]
    sg2 = sig_pc[None, :, None] ** 2
    denom = 1.0 - e2_b * t2
    expo = np.exp(-0.5 * t2 / sg2 * ((2.0 / 3.0) * r2 + (1.0 / 3.0) * r2 / denom))
    integ = np.sum(wt[None, None, :] * expo / np.sqrt(denom), axis=2)
    pref = np.sqrt(2.0 / np.pi) * G_PC_KMS2_MSUN * mass[None, :] / sig_pc[None, :]
    return np.asarray(np.sum(pref * integ, axis=1), dtype=float)


def phi_plummer_bh(r_pc: np.ndarray, m_bh: float) -> np.ndarray:
    return G_PC_KMS2_MSUN * m_bh / np.hypot(r_pc, BH_SOFT_ARCSEC * PC_PER_ARCSEC)


def main() -> None:
    pack = Path(sys.argv[1])
    out_name = sys.argv[2] if len(sys.argv) > 2 else "r2_mass_escape"
    cfg_path = Path(sys.argv[3]) if len(sys.argv) > 3 else None

    # Default flagship parameters (updated automatically from POT_SUMMARY.json once p1_grid_final finishes)
    params = {
        "ml_flat": 2.30,
        "m_imbh": 2.0e4,
        "mscale_flat": 1.4724,
        "rscale_flat": 0.5543,
        "inc_deg": 43.2,
        "ml_cmc": 2.30,
        "mscale_cmc": 6.0,
        "rscale_cmc": 1.0,
    }
    if cfg_path is not None and cfg_path.exists():
        params.update(json.loads(fs.uses(cfg_path).read_text()))

    fs.reset_inputs()
    I_st, s_st, q_st = read_mge(pack / "mge_refit_sea.ecsv")
    I_pl, s_pl, q_pl = read_mge(pack / "mge_plummer_a92_unit1e5.ecsv")
    I_cm, s_cm, q_cm = read_mge(pack / "mge_sbh_cmc5e3.ecsv")

    m_st, sg_st, q_st_m = mge_masses_and_sig_pc(I_st, s_st, q_st, scale_m=params["ml_flat"])
    m_pl, sg_pl, q_pl_m = mge_masses_and_sig_pc(I_pl, s_pl, q_pl, scale_m=params["mscale_flat"], scale_r=params["rscale_flat"])
    m_cm, sg_cm, q_cm_m = mge_masses_and_sig_pc(I_cm, s_cm, q_cm, scale_m=params["mscale_cmc"], scale_r=params["rscale_cmc"])
    m_st_cmc, _, _ = mge_masses_and_sig_pc(I_st, s_st, q_st, scale_m=params["ml_cmc"])

    r_arc = np.geomspace(0.05, 2800.0, 260)
    r_pc = r_arc * PC_PER_ARCSEC
    rt_pc = np.array([R_TIDAL_ARCSEC * PC_PER_ARCSEC])
    inc = float(params["inc_deg"])

    M_st = enclosed_mass_3d(r_pc, m_st, sg_st)
    M_sbh = enclosed_mass_3d(r_pc, m_pl, sg_pl)
    M_bh = np.full_like(r_pc, float(params["m_imbh"]))
    M_tot = M_st + M_sbh + M_bh
    M_cmc_rem = enclosed_mass_3d(r_pc, m_cm, sg_cm)
    M_cmc_tot = enclosed_mass_3d(r_pc, m_st_cmc, sg_st) + M_cmc_rem

    phi_st = phi_oblate_sphavg(r_pc, m_st, sg_st, q_st_m, inc) - float(phi_oblate_sphavg(rt_pc, m_st, sg_st, q_st_m, inc)[0])
    phi_sbh = phi_oblate_sphavg(r_pc, m_pl, sg_pl, q_pl_m, inc) - float(phi_oblate_sphavg(rt_pc, m_pl, sg_pl, q_pl_m, inc)[0])
    phi_bh = phi_plummer_bh(r_pc, float(params["m_imbh"])) - float(phi_plummer_bh(rt_pc, float(params["m_imbh"]))[0])
    phi_cmc_all = (
        phi_oblate_sphavg(r_pc, m_st_cmc, sg_st, q_st_m, inc)
        - float(phi_oblate_sphavg(rt_pc, m_st_cmc, sg_st, q_st_m, inc)[0])
        + phi_oblate_sphavg(r_pc, m_cm, sg_cm, q_cm_m, inc)
        - float(phi_oblate_sphavg(rt_pc, m_cm, sg_cm, q_cm_m, inc)[0])
    )

    fig, ax = plt.subplots(1, 2, figsize=(fs.WIDE, 5.4), layout="constrained")

    # Panel (a): Cumulative 3D enclosed mass
    a0 = ax[0]
    a0.plot(r_arc, M_st, color=fs.PALETTE["blue"], lw=1.8, label=rf"Stars ($\Upsilon={params['ml_flat']:.2f}$)")
    a0.plot(r_arc, M_sbh, color=fs.PALETTE["ochre"], lw=1.8, label=rf"Flat-core sBHs ($M_{{\rm tot}}={m_pl.sum()/1e5:.2f}\times 10^5\,M_\odot$)")
    a0.plot(r_arc, M_bh, color=fs.PALETTE["orange"], lw=1.8, label=rf"IMBH (${params['m_imbh']/1e4:.1f}\times 10^4\,M_\odot$)")
    a0.plot(r_arc, M_tot, color="k", lw=2.3, label="Total (IMBH + flat core)")
    a0.plot(r_arc, M_cmc_rem, color=fs.PALETTE["rose"], ls="--", lw=1.5, label="No-IMBH CMC remnants")
    a0.plot(r_arc, M_cmc_tot, color="0.45", ls=":", lw=1.5, label="Total (no-IMBH CMC)")
    a0.set_xscale("log")
    a0.set_yscale("log")
    a0.set_xlim(0.05, 2800.0)
    a0.set_ylim(1e3, 7e6)
    a0.set_xlabel(r"3D radius $r$ (arcsec)")
    a0.set_ylabel(r"Enclosed mass $M(<r)$ ($M_\odot$)")
    a0.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.01, 0.90), fontsize=10.2)

    # Panel (b): Tidally truncated oblate escape velocity + 12 fast stars
    a1 = ax[1]
    a1.plot(r_arc, np.sqrt(np.maximum(2.0 * phi_st, 0.0)), color=fs.PALETTE["blue"], lw=1.7, label="Stars only")
    a1.plot(r_arc, np.sqrt(np.maximum(2.0 * (phi_st + phi_sbh), 0.0)), color=fs.PALETTE["ochre"], lw=1.7, label="+ flat-core sBHs")
    a1.plot(r_arc, np.sqrt(np.maximum(2.0 * (phi_st + phi_sbh + phi_bh), 0.0)), color="k", lw=2.3, label="+ IMBH (total)")
    a1.plot(r_arc, np.sqrt(np.maximum(2.0 * phi_cmc_all, 0.0)), color=fs.PALETTE["rose"], ls="--", lw=1.6, label="No-IMBH CMC (total)")

    # Overplot all 12 fast stars (rescaled to 5494 pc; rightward arrows = R_proj <= r_3D)
    plotted_cats: set[str] = set()
    for lbl, dx, dy, v2_543, e2_543, vl, el in FAST_STARS:
        R_p = float(np.hypot(dx, dy))
        v2 = v2_543 * DIST_SCALE
        e2 = e2_543 * DIST_SCALE
        has_rv = np.isfinite(vl)
        if has_rv:
            v3 = float(np.hypot(v2, vl))
            e3 = float(np.hypot(v2 * e2, vl * el) / v3)
            pm_fast = v2_543 >= 62.0
            cat = "pm3d" if pm_fast else "rv3d"
            col = fs.PALETTE["orange"] if pm_fast else fs.PALETTE["teal"]
            mk = "o" if pm_fast else "D"
            mfc = col
            leg_lbl = "Fast in PM (3D)" if pm_fast else "Fast with RV (3D)"
        else:
            v3, e3 = v2, e2
            cat = "pm2d"
            col = fs.PALETTE["orange"]
            mk = "o"
            mfc = "w"
            leg_lbl = "PM only (F, G)"
        a1.errorbar(
            R_p,
            v3,
            yerr=e3,
            fmt=mk,
            color=col,
            mec="k",
            mfc=mfc,
            ms=6.5,
            capsize=0,
            lw=1.1,
            zorder=6,
            label=leg_lbl if cat not in plotted_cats else None,
        )
        plotted_cats.add(cat)
        a1.annotate("", xy=(R_p * 1.55, v3), xytext=(R_p, v3), arrowprops={"arrowstyle": "->", "lw": 0.9, "color": col}, zorder=5)
        if lbl in ("A", "C", "D", "K"):
            dx_off = 0.72 if lbl in ("A", "D") else 1.70
            dy_off = 3.0 if lbl != "D" else 0.0
            a1.text(R_p * dx_off, v3 + dy_off, lbl, color=col, fontsize=11, ha="center", va="bottom" if dy_off else "center")

    a1.set_xscale("log")
    a1.set_xlim(0.05, 1000.0)
    a1.set_ylim(0.0, 175.0)
    a1.set_yticks([0, 40, 80, 120, 160])
    a1.set_xlabel(r"3D radius $r$ (arcsec)")
    a1.set_ylabel(r"Escape velocity $v_{\rm esc}$ (km s$^{-1}$)")
    a1.legend(frameon=False, loc="upper right", fontsize=10.0)

    for a in ax:
        sec = a.secondary_xaxis("top", functions=(lambda x: x * PC_PER_ARCSEC, lambda x: x / PC_PER_ARCSEC))
        sec.set_xlabel("3D radius $r$ (pc)")

    fs.letters(ax)
    pdf = fs.save(fig, out_name)
    plt.close(fig)
    v1_tot = float(np.interp(1.0, r_arc, np.sqrt(np.maximum(2.0 * (phi_st + phi_sbh + phi_bh), 0.0))))
    v1_cmc = float(np.interp(1.0, r_arc, np.sqrt(np.maximum(2.0 * phi_cmc_all, 0.0))))
    print(f"saved {pdf} | M_stars(<2800\")={M_st[-1]:.3e}, v_esc(1\") IMBH={v1_tot:.1f} vs CMC={v1_cmc:.1f} km/s")


if __name__ == "__main__":
    main()
