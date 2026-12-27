"""Paper figure r2: cumulative 3D enclosed mass profile and tidally truncated oblate escape velocity.

usage: python r2_mass_escape.py PACK_DIR [OUT_NAME] [POT_SUMMARY.json]
Matches specphot-models/scripts/figstyle.py personal styling via figstyle_ocen.py.
Computes exact oblate axisymmetric 3D enclosed mass M(<r) (Gauss-Legendre polar quadrature matching
potfile.inside) and exact sphere-averaged oblate axisymmetric MGE escape velocity (Cappellari 2002 Eq. 12)
with Milky Way tidal truncation at r_t = 2904" (77.4 pc) for the flagship nearly axisymmetric model
(M_IMBH = 3.0e4 Msun, Upsilon = 2.30, a_sBH = 80") vs the no-IMBH CMC model, overplotted with all
12 central fast-moving stars (Goold+26 A-E, H-L; Haberle+24 F, G rescaled to d = 5494 pc).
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
R_TIDAL_ARCSEC = 2904.0  # matches r3_8_joint.py (77.35 pc at 5494 pc)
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


def mge_masses_and_sig_pc(
    i0: np.ndarray, sig_arc: np.ndarray, q: np.ndarray, scale_m: float = 1.0, scale_r: float = 1.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sig_pc = sig_arc * scale_r * PC_PER_ARCSEC
    mass = 2.0 * np.pi * i0 * scale_m * q * (sig_arc * PC_PER_ARCSEC) ** 2
    return mass, sig_pc, q


def enclosed_mass_3d_oblate(
    r_pc: np.ndarray, mass: np.ndarray, sig_pc: np.ndarray, q_obs: np.ndarray, inc_deg: float
) -> np.ndarray:
    """Exact 3D mass M(<r) inside sphere of radius r for an oblate axisymmetric MGE (matches potfile.inside)."""
    sin_i = np.sin(np.radians(inc_deg))
    cos_i = np.cos(np.radians(inc_deg))
    q_int = np.sqrt(np.clip((q_obs**2 - cos_i**2) / max(sin_i**2, 1e-6), 1e-4, 1.0))
    # Gauss-Legendre over mu = cos(theta) in [0, 1]
    x_gl, w_gl = np.polynomial.legendre.leggauss(48)
    mu = 0.5 * (x_gl + 1.0)
    wt = 0.5 * w_gl
    # Along ray at angle mu: density proportional to exp(-r'^2 / (2 s_eff^2)) with s_eff^2 = sig^2 / (1 - mu^2 + mu^2/q_int^2)
    a2 = (1.0 - mu[None, :] ** 2) + (mu[None, :] ** 2) / (q_int[:, None] ** 2)  # (n_g, n_mu)
    # Integral_0^r r'^2 exp(-r'^2 a^2 / (2 sig^2)) dr' = (sig/a)^3 * sqrt(pi/2) * [erf(u) - 2/sqrt(pi) u exp(-u^2)]
    # With normalization rho_0 = M / ((2 pi)^(3/2) sig^3 q_int) and 4 pi int_0^1 dmu:
    # M(<r) = sum_g M_g * int_0^1 (1 / (q_int * a^3)) * [erf(u) - (2/sqrt(pi)) u exp(-u^2)] dmu
    a = np.sqrt(a2)  # (n_g, n_mu)
    u = (r_pc[:, None, None] * a[None, :, :]) / (np.sqrt(2.0) * sig_pc[None, :, None])
    radial = erf(u) - (2.0 / np.sqrt(np.pi)) * u * np.exp(-u**2)
    ang_w = wt[None, :] / (q_int[:, None] * a**3)  # (n_g, n_mu)
    frac = np.sum(radial * ang_w[None, :, :], axis=2)  # (n_r, n_g)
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
    cfg_path = Path(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] != "-" else None

    fs.reset_inputs()
    # Default flagship nearly axisymmetric reference model (flag_bh300_ml230, matching Table 3 & Figs. 7-12)
    params = {
        "ml_flat": 2.30,
        "m_imbh": 3.0e4,
        "mscale_flat": 1.9761,
        "rscale_flat": 80.0 / 92.0,
        "inc_deg": 45.97472258,
        "ml_cmc": 2.30,
        "mscale_cmc": 6.523120659834104,
        "rscale_cmc": 1.4477069068614021,
    }
    if cfg_path is not None and cfg_path.exists():
        params.update(json.loads(fs.uses(cfg_path).read_text()))

    pot_mge = pack / "mge_pot_2d_v2.ecsv"
    if not pot_mge.exists():
        pot_mge = pack / "mge_refit_sea.ecsv"
    I_st, s_st, q_st = read_mge(pot_mge)
    I_pl, s_pl, q_pl = read_mge(pack / "mge_plummer_a92_unit1e5.ecsv")
    I_cm, s_cm, q_cm = read_mge(pack / "mge_sbh_cmc5e3.ecsv")

    m_st, sg_st, q_st_m = mge_masses_and_sig_pc(I_st, s_st, q_st, scale_m=params["ml_flat"])
    m_pl, sg_pl, q_pl_m = mge_masses_and_sig_pc(I_pl, s_pl, q_pl, scale_m=params["mscale_flat"], scale_r=params["rscale_flat"])
    m_cm, sg_cm, q_cm_m = mge_masses_and_sig_pc(I_cm, s_cm, q_cm, scale_m=params["mscale_cmc"], scale_r=params["rscale_cmc"])
    m_st_cmc, _, _ = mge_masses_and_sig_pc(I_st, s_st, q_st, scale_m=params["ml_cmc"])

    r_arc = np.geomspace(0.05, R_TIDAL_ARCSEC, 260)
    r_pc = r_arc * PC_PER_ARCSEC
    rt_pc = np.array([R_TIDAL_ARCSEC * PC_PER_ARCSEC])
    inc = float(params["inc_deg"])

    M_st = enclosed_mass_3d_oblate(r_pc, m_st, sg_st, q_st_m, inc)
    M_sbh = enclosed_mass_3d_oblate(r_pc, m_pl, sg_pl, q_pl_m, inc)
    M_bh = np.full_like(r_pc, float(params["m_imbh"]))
    M_tot = M_st + M_sbh + M_bh
    M_cmc_rem = enclosed_mass_3d_oblate(r_pc, m_cm, sg_cm, q_cm_m, inc)
    M_cmc_tot = enclosed_mass_3d_oblate(r_pc, m_st_cmc, sg_st, q_st_m, inc) + M_cmc_rem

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

    # Panel (a): Exact oblate cumulative 3D enclosed mass (direct color-matched on-curve labels!)
    a0 = ax[0]
    a0.plot(r_arc, M_st, color=fs.PALETTE["grey"], lw=2.2)
    a0.plot(r_arc, M_sbh, color=fs.PALETTE["blue"], lw=2.2)
    a0.plot(r_arc, M_bh, color=fs.PALETTE["ochre"], lw=2.0)
    a0.plot(r_arc, M_tot, color="k", lw=2.6)
    a0.plot(r_arc, M_cmc_rem, color=fs.PALETTE["orange"], ls="--", lw=1.9)
    a0.plot(r_arc, M_cmc_tot, color=fs.PALETTE["rose"], ls="--", lw=1.9)
    a0.text(0.10, 4.6e4, "Total (IMBH + flat core)", color="k", fontsize=13.5, ha="left", va="bottom")
    a0.text(0.10, 1.8e4, r"IMBH ($3\times 10^4\,M_\odot$)", color="#9A6300", fontsize=13.5, ha="left", va="top")
    a0.text(1.5, 2.2e3, "No-IMBH CMC\n(sBHs / total)", color=fs.PALETTE["rose"], fontsize=13.0, ha="right", va="bottom")
    a0.text(28.0, 2.2e3, "Stars", color=fs.PALETTE["grey"], fontsize=14.0, ha="left", va="bottom")
    a0.text(320.0, 1.35e5, "Flat-core sBHs", color=fs.PALETTE["blue"], fontsize=13.5, ha="left", va="top")
    a0.text(320.0, 4.2e5, "CMC sBHs", color=fs.PALETTE["orange"], fontsize=13.5, ha="left", va="bottom")
    fs.mark_rhl(a0, y_frac=0.95, ha="left")
    a0.set_xscale("log")
    a0.set_yscale("log")
    a0.set_xlim(0.05, R_TIDAL_ARCSEC)
    a0.set_ylim(1e3, 7e6)
    a0.set_xlabel(r"3D radius $r$ (arcsec)")
    a0.set_ylabel(r"Enclosed mass $M(<r)$ ($M_\odot$)")

    # Panel (b): Tidally truncated oblate escape velocity + 12 fast stars (clean non-tangled callouts!)
    a1 = ax[1]
    a1.plot(r_arc, np.sqrt(np.maximum(2.0 * phi_st, 0.0)), color=fs.PALETTE["grey"], lw=2.0)
    a1.plot(r_arc, np.sqrt(np.maximum(2.0 * (phi_st + phi_sbh), 0.0)), color=fs.PALETTE["blue"], lw=2.0)
    a1.plot(r_arc, np.sqrt(np.maximum(2.0 * (phi_st + phi_sbh + phi_bh), 0.0)), color="k", lw=2.6)
    a1.plot(r_arc, np.sqrt(np.maximum(2.0 * phi_cmc_all, 0.0)), color=fs.PALETTE["rose"], ls="--", lw=2.0)
    fs.mark_rhl(a1, y_frac=0.06, ha="right")

    # Direct clean curve labels on left / right open lanes
    a1.text(0.065, 53.0, "Stars only", color=fs.PALETTE["grey"], fontsize=13.0, ha="left", va="top")
    a1.text(10.0, 56.5, "+ flat-core sBHs", color=fs.PALETTE["blue"], fontsize=13.0, ha="left", va="top")
    a1.text(0.065, 76.5, "No-IMBH CMC", color=fs.PALETTE["rose"], fontsize=13.0, ha="left", va="bottom")
    a1.text(4.8, 92.0, "+ IMBH (total)", color="k", fontsize=13.5, ha="left", va="bottom")

    key_pos: dict[str, tuple[float, float]] = {
        "A": (0.14, 134.0),
        "B": (0.55, 81.5),
        "C": (1.55, 136.0),
        "D": (0.58, 98.0),
        "K": (2.9, 108.0),
    }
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
            leg_lbl = "PM-selected 3D (A--E)" if pm_fast else "RV-selected 3D (H--L)"
        else:
            v3, e3 = v2, e2
            cat = "pm2d"
            col = fs.PALETTE["orange"]
            mk = "o"
            mfc = "w"
            leg_lbl = "PM-only 2D (F, G)"
        a1.errorbar(
            R_p,
            v3,
            yerr=e3,
            fmt=mk,
            color=col,
            mec="k",
            mfc=mfc,
            ms=6.0,
            capsize=0,
            lw=1.1,
            zorder=6,
            label=leg_lbl if cat not in plotted_cats else None,
        )
        plotted_cats.add(cat)
        arr_fac = 1.95 if lbl in ("A", "B", "C", "D", "K") else 1.70
        a1.annotate("", xy=(R_p * arr_fac, v3), xytext=(R_p, v3), arrowprops={"arrowstyle": "->", "lw": 1.0, "color": col}, zorder=5)
        if lbl in key_pos:
            tx, ty = key_pos[lbl]
            a1.text(
                tx, ty, lbl, color=col, fontsize=14.0, ha="center", va="center",
                bbox={"fc": "white", "ec": "none", "alpha": 0.88, "pad": 0.6}, zorder=9,
            )

    # Single clean non-tangled callout for the 7 threshold stars near 62-70 km/s
    a1.annotate(
        "E--J, L (7 stars)",
        xy=(1.55, 64.5),
        xytext=(3.2, 32.0),
        color="0.22",
        fontsize=13.5,
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "->", "lw": 1.0, "color": "0.35"},
        bbox={"fc": "white", "ec": "none", "alpha": 0.90, "pad": 1.0},
        zorder=9,
    )
    a1.set_xscale("log")
    a1.set_xlim(0.05, 1000.0)
    a1.set_ylim(0.0, 175.0)
    a1.set_yticks([0, 40, 80, 120, 160])
    a1.set_xlabel(r"3D radius $r$ (arcsec)")
    a1.set_ylabel(r"Velocity or escape speed (km s$^{-1}$)")
    leg1 = a1.legend(frameon=False, loc="upper right", fontsize=13.5, handletextpad=0.4, labelspacing=0.35)
    leg1.set_zorder(15)

    for a in ax:
        sec = a.secondary_xaxis("top", functions=(lambda x: x * PC_PER_ARCSEC, lambda x: x / PC_PER_ARCSEC))
        sec.set_xlabel("3D radius $r$ (pc)")

    fs.letters(ax)
    pdf = fs.save(fig, out_name)
    plt.close(fig)
    v1_tot = float(np.interp(1.0, r_arc, np.sqrt(np.maximum(2.0 * (phi_st + phi_sbh + phi_bh), 0.0))))
    v1_cmc = float(np.interp(1.0, r_arc, np.sqrt(np.maximum(2.0 * phi_cmc_all, 0.0))))
    m100 = float(np.interp(100.0, r_arc, M_st))
    mhl = float(np.interp(287.0, r_arc, M_st))
    print(f"saved {pdf} | M_stars(<100\")={m100:.3e} (<287\")={mhl:.3e} (<2904\")={M_st[-1]:.3e} | v_esc(1\") IMBH={v1_tot:.1f} vs CMC={v1_cmc:.1f} km/s")


if __name__ == "__main__":
    main()
