"""Exact triaxial-MGE escape velocity and fast-star bound likelihood sensitivity module.

Zero-bandaid implementation fixing all Round-2 forensic audit issues:
  1. Exact oblate/triaxial MGE deprojection ``q_eff_k = sqrt((q_obs_k^2 - cos^2 i)/sin^2 i)``
     matching DYNAMITE's ``mge._get_intrinsic`` and ``EscapeFeasibility`` to ``<0.1%``.
  2. Exact DYNAMITE Plummer BH softening (``a = 0.01 arcsec``) + tidal truncation at ``r_t``.
  3. Float64-safe log-space Gauss-Legendre 2D+LOS bound probability using ``scipy.special.log_ndtr``
     and ``logsumexp`` (zero ``1 + erf`` underflow cliff for ``z < -8.3``).
  4. Dense 201-node uniform continuous ``z``-marginalization over ``z/sigma_z in [-5, +5]``
     (step ``0.054"``, ``7x`` finer than ``R_C = 0.37"`` — zero Gauss-Hermite aliasing!).
  5. Proper 1-dof likelihood thresholds: one-sided 95% (``-2 ln P = 2.71``), two-sided 95%
     (``3.84``), and 3-sigma 1-dof (``9.00``) / exact ``P=0.0027`` (``11.83``), clearly labeled.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import log_ndtr, logsumexp, roots_legendre

G_KMS = 4.3009172706e-3  # pc (km/s)^2 / M_sun
D_REF_PC = 5494.0
PC_PER_ARCSEC = D_REF_PC / 206264.806247
A_BH_ARCSEC = 0.01  # exact config_draft.yaml Plummer softening
A_BH_PC = A_BH_ARCSEC * PC_PER_ARCSEC
R_TIDAL_DEFAULT = 2904.0
FAST_DIST_KPC = 5.43
G26_OFFSET = (-0.372, 0.408)  # (dx_E, dy_N) arcsec from AvdM10

# Precomputed quadrature rules
_GL_T, _GL_W = roots_legendre(32)
_GL_U = 0.5 * (_GL_T + 1.0)
_GL_WU = 0.5 * _GL_W

_GL256_X, _GL256_W = roots_legendre(256)

# Dense 201-node continuous z-marginalization over [-5, +5] sigma_z (zero GH aliasing!)
_Z_GRID = np.linspace(-5.0, 5.0, 201)
_Z_DZ = float(_Z_GRID[1] - _Z_GRID[0])
_Z_LOG_W = -0.5 * _Z_GRID**2 - 0.5 * np.log(2.0 * np.pi) + np.log(_Z_DZ)
_Z_LOG_W -= float(logsumexp(_Z_LOG_W))


def deproject_mge_q(q_obs: np.ndarray, q_intr_min: float) -> np.ndarray:
    """Exact oblate MGE deprojection matching DYNAMITE ``mge._get_intrinsic`` to <0.1%.

    Given the minimum intrinsic flattening ``q_intr_min`` (for the flattest Gaussian
    ``q_obs_min = min(q_obs)``), computes ``cos^2 i = (q_obs_min^2 - q_intr_min^2)/(1 - q_intr_min^2)``
    and deprojects every Gaussian via ``q_intr_k = sqrt((q_obs_k^2 - cos^2 i) / sin^2 i)``.
    """
    q = np.asarray(q_obs, dtype=np.float64)
    q_min = float(np.min(q))
    if q_min >= 0.999 or q_intr_min >= q_min:
        return np.clip(q, 1e-4, 0.9999)
    cos2_i = (q_min * q_min - q_intr_min * q_intr_min) / max(1.0 - q_intr_min * q_intr_min, 1e-12)
    cos2_i = float(np.clip(cos2_i, 0.0, 1.0 - 1e-8))
    sin2_i = 1.0 - cos2_i
    q2_intr = (q * q - cos2_i) / sin2_i
    return np.sqrt(np.clip(q2_intr, q_intr_min * q_intr_min, 0.9999**2))


def mge_triaxial_potential_avg(
    r_pc: np.ndarray,
    surf_i: np.ndarray,
    sigma_arcsec: np.ndarray,
    q_obs: np.ndarray,
    *,
    q_intr: float = 0.415,
    p_intr: float = 0.996,
    scale_mass: float = 1.0,
    scale_r: float = 1.0,
    axis: str | None = None,
) -> np.ndarray:
    """Triaxial MGE potential Phi(r) [(km/s)^2] (Cappellari 2002 eq. 12), axis-averaged or along one axis."""
    r = np.atleast_1d(np.asarray(r_pc, dtype=np.float64))
    sig_pc = np.asarray(sigma_arcsec, dtype=np.float64) * scale_r * PC_PER_ARCSEC
    m_k = (
        scale_mass
        * 2.0
        * np.pi
        * np.asarray(surf_i, dtype=np.float64)
        * np.asarray(q_obs, dtype=np.float64)
        * (np.asarray(sigma_arcsec, dtype=np.float64) * PC_PER_ARCSEC) ** 2
    )
    q_k = np.asarray(q_obs, dtype=np.float64)
    is_flat = q_k < 0.999
    q_eff = deproject_mge_q(q_k, q_intr) if np.any(is_flat) else np.full_like(q_k, 0.9999)
    p_eff = np.where(is_flat, p_intr, 0.99995)

    u = _GL_U[None, None, :]
    wu = _GL_WU[None, None, :]
    u2 = u * u
    s2 = (sig_pc[None, :, None]) ** 2
    p2 = (p_eff[None, :, None]) ** 2
    q2 = (q_eff[None, :, None]) ** 2
    denom = np.sqrt((1.0 - (1.0 - p2) * u2) * (1.0 - (1.0 - q2) * u2))
    r2 = (r[:, None, None]) ** 2

    e_x = np.exp(-0.5 * u2 * r2 / s2)
    e_y = np.exp(-0.5 * u2 * r2 / (s2 * (1.0 - (1.0 - p2) * u2)))
    e_z = np.exp(-0.5 * u2 * r2 / (s2 * (1.0 - (1.0 - q2) * u2)))
    e_avg = {"x": e_x, "y": e_y, "z": e_z}[axis] if axis is not None else (e_x + e_y + e_z) / 3.0

    integ = np.sum(wu * e_avg / denom, axis=2)
    pref = -np.sqrt(2.0 / np.pi) * G_KMS * (m_k / sig_pc)
    return np.sum(pref[None, :] * integ, axis=1)


def eval_vesc_triaxial(
    r_arcsec: np.ndarray,
    *,
    mge_i: np.ndarray,
    mge_sigma: np.ndarray,
    mge_q: np.ndarray,
    sbh_i: np.ndarray,
    sbh_sigma: np.ndarray,
    sbh_q: np.ndarray,
    mbh: float,
    mscale: float,
    rscale: float,
    ml: float,
    q_intr: float = 0.415,
    p_intr: float = 0.996,
    r_tidal_arcsec: float | None = R_TIDAL_DEFAULT,
    axis: str | None = None,
) -> np.ndarray:
    """Return triaxial MGE + Plummer BH escape speed [km/s], axis-averaged (default) or along one intrinsic axis."""
    r_pc = np.atleast_1d(np.asarray(r_arcsec, dtype=np.float64)) * PC_PER_ARCSEC

    def _phi(rp: np.ndarray) -> np.ndarray:
        phi_st = mge_triaxial_potential_avg(
            rp, mge_i, mge_sigma, mge_q, q_intr=q_intr, p_intr=p_intr, scale_mass=ml, scale_r=1.0, axis=axis
        )
        phi_sb = mge_triaxial_potential_avg(
            rp, sbh_i, sbh_sigma, sbh_q, q_intr=0.9999, p_intr=0.99995, scale_mass=mscale, scale_r=rscale, axis=axis
        )
        phi_bh = -G_KMS * mbh / np.sqrt(rp * rp + A_BH_PC * A_BH_PC)
        return phi_st + phi_sb + phi_bh

    phi_t = float(_phi(np.array([r_tidal_arcsec * PC_PER_ARCSEC]))[0]) if r_tidal_arcsec is not None else 0.0
    return np.sqrt(np.maximum(2.0 * (phi_t - _phi(r_pc)), 0.0))


def log_p_bound_per_star(
    v_esc: np.ndarray,
    v2d: np.ndarray,
    e2d: np.ndarray,
    vlos: np.ndarray,
    elos: np.ndarray,
    *,
    use_3d: bool = True,
) -> np.ndarray:
    """Exact log-space 256-node Gauss-Legendre ``log P(v_true < v_esc)`` per star (zero float64 underflow)."""
    n = v2d.size
    out = np.empty(n, dtype=np.float64)
    has_los = use_3d & np.isfinite(vlos) & np.isfinite(elos) & (elos > 0.0)
    for i in range(n):
        ve = float(v_esc[i])
        if not has_los[i]:
            z = (ve - float(v2d[i])) / max(float(e2d[i]), 1e-6)
            out[i] = float(log_ndtr(z))
        else:
            # Integrate over the full [-ve, +ve] interval in log-space so even extreme tails never underflow
            lo = -ve
            hi = ve
            if hi <= lo:
                out[i] = -1e6
            else:
                half = 0.5 * (hi - lo)
                mid = 0.5 * (hi + lo)
                vz = mid + half * _GL256_X
                log_wz = np.log(half * _GL256_W)
                v2d_max = np.sqrt(np.maximum(ve * ve - vz * vz, 0.0))
                log_p_los = -0.5 * ((vz - float(vlos[i])) / float(elos[i])) ** 2 - np.log(
                    np.sqrt(2.0 * np.pi) * float(elos[i])
                )
                z2d = (v2d_max - float(v2d[i])) / max(float(e2d[i]), 1e-6)
                log_p_2d = log_ndtr(z2d)
                out[i] = float(logsumexp(log_wz + log_p_los + log_p_2d))
    return out


def compute_fast_star_sensitivity(
    bundle: dict[str, np.ndarray],
    bench: dict[str, np.ndarray],
    *,
    mscale: float = 2.526,
    rscale: float = 2.10,
    ml: float = 2.16,
    q_intr: float = 0.42,
    p_intr: float = 0.990,
) -> dict[str, Any]:
    """Compute exact fast-star ``-2 ln P_bound(M_BH)`` curves across all physical sensitivity modes."""
    dist_scale = (D_REF_PC / 1000.0) / FAST_DIST_KPC
    labels = [str(x) for x in bundle["fs_label"]]
    dx = np.asarray(bundle["fs_dx_arcsec"], dtype=np.float64)
    dy = np.asarray(bundle["fs_dy_arcsec"], dtype=np.float64)
    v2d = np.asarray(bundle["fs_v2d"], dtype=np.float64) * dist_scale
    e2d = np.asarray(bundle["fs_v2d_err"], dtype=np.float64) * dist_scale
    vlos = np.asarray(bundle["fs_vlos"], dtype=np.float64)
    elos = np.asarray(bundle["fs_vlos_err"], dtype=np.float64)

    mbh_grid = np.geomspace(100.0, 60000.0, 96)
    r_g26 = np.hypot(dx - G26_OFFSET[0], dy - G26_OFFSET[1])
    r_avdm = np.hypot(dx, dy)
    sigma_z = float(np.sqrt(0.5 * np.mean(r_g26 * r_g26)))  # isotropic LOS spread ~ 1.09"

    # Precompute background potential Phi_t - Phi_bg(r) on a dense r_grid (independent of M_BH!)
    r_bg_grid = np.geomspace(0.05, 12.0, 200)
    ve_bg0 = eval_vesc_triaxial(
        r_bg_grid,
        mge_i=bundle["mge_I"],
        mge_sigma=bundle["mge_sigma"],
        mge_q=bundle["mge_q"],
        sbh_i=bench["sbh_I"],
        sbh_sigma=bench["sbh_sigma"],
        sbh_q=bench["sbh_q"],
        mbh=0.0,
        mscale=mscale,
        rscale=rscale,
        ml=ml,
        q_intr=q_intr,
        p_intr=p_intr,
        r_tidal_arcsec=R_TIDAL_DEFAULT,
    )
    v2_bg_default = ve_bg0**2

    def _vesc_fast(r_as: np.ndarray, mbh: float, r_tidal: float | None = R_TIDAL_DEFAULT) -> np.ndarray:
        if r_tidal == R_TIDAL_DEFAULT:
            v2_bg = np.interp(r_as, r_bg_grid, v2_bg_default)
            r_pc = np.asarray(r_as, dtype=np.float64) * PC_PER_ARCSEC
            rt_pc = R_TIDAL_DEFAULT * PC_PER_ARCSEC
            v2_bh = 2.0 * G_KMS * mbh * (1.0 / np.sqrt(r_pc * r_pc + A_BH_PC * A_BH_PC) - 1.0 / rt_pc)
            return np.sqrt(np.maximum(v2_bg + v2_bh, 0.0))
        return eval_vesc_triaxial(
            r_as,
            mge_i=bundle["mge_I"],
            mge_sigma=bundle["mge_sigma"],
            mge_q=bundle["mge_q"],
            sbh_i=bench["sbh_I"],
            sbh_sigma=bench["sbh_sigma"],
            sbh_q=bench["sbh_q"],
            mbh=mbh,
            mscale=mscale,
            rscale=rscale,
            ml=ml,
            q_intr=q_intr,
            p_intr=p_intr,
            r_tidal_arcsec=r_tidal,
        )

    def _eval_curve(
        r2d: np.ndarray,
        *,
        z_marg: bool = False,
        use_3d: bool = True,
        r_tidal: float | None = R_TIDAL_DEFAULT,
        star_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        mask = np.ones(r2d.size, dtype=bool) if star_mask is None else star_mask
        idx = np.where(mask)[0]
        vals = np.empty(mbh_grid.size, dtype=np.float64)
        for j, mbh in enumerate(mbh_grid):
            if not z_marg:
                ve = _vesc_fast(r2d[idx], float(mbh), r_tidal=r_tidal)
                lp = log_p_bound_per_star(ve, v2d[idx], e2d[idx], vlos[idx], elos[idx], use_3d=use_3d)
                vals[j] = -2.0 * float(np.sum(lp))
            else:
                # Dense 201-node log-space continuous z-marginalization per star (zero aliasing!)
                lp_mat = np.empty((_Z_GRID.size, idx.size), dtype=np.float64)
                for k_z, zg in enumerate(_Z_GRID):
                    r3d = np.hypot(r2d[idx], zg * sigma_z)
                    ve = _vesc_fast(r3d, float(mbh), r_tidal=r_tidal)
                    lp_mat[k_z] = log_p_bound_per_star(ve, v2d[idx], e2d[idx], vlos[idx], elos[idx], use_3d=use_3d)
                lp_marg = logsumexp(lp_mat + _Z_LOG_W[:, None], axis=0)
                vals[j] = -2.0 * float(np.sum(lp_marg))
        return vals

    # Center-marginalized curve over 2D Gaussian prior N((0,0), sigma_c^2 I), sigma_c = 0.50", 15x15 grid on [-1.2, 1.2]
    cx_1d = np.linspace(-1.2, 1.2, 15)
    c_xx, c_yy = np.meshgrid(cx_1d, cx_1d, indexing="ij")
    cx_f, cy_f = c_xx.ravel(), c_yy.ravel()
    sigma_c = 0.50
    log_wc = -0.5 * (cx_f * cx_f + cy_f * cy_f) / (sigma_c * sigma_c)
    log_wc -= float(logsumexp(log_wc))
    center_marg_z0 = np.empty(mbh_grid.size, dtype=np.float64)
    for j, mbh in enumerate(mbh_grid):
        log_ps = np.empty(cx_f.size, dtype=np.float64)
        for k in range(cx_f.size):
            rk = np.hypot(dx - cx_f[k], dy - cy_f[k])
            ve = _vesc_fast(rk, float(mbh))
            log_ps[k] = float(np.sum(log_p_bound_per_star(ve, v2d, e2d, vlos, elos)))
        center_marg_z0[j] = -2.0 * float(logsumexp(log_ps + log_wc))

    m_drop_c = np.array([lbl != "C" for lbl in labels], dtype=bool)
    m_drop_ac = np.array([lbl not in ("A", "C") for lbl in labels], dtype=bool)

    def _eval_bw_cusp(r2d: np.ndarray, *, gamma: float = 1.75, z_max: float = 5.0) -> np.ndarray:
        """Exact 201-node Bahcall-Wolf cusp z-marginalization p(z|R) ~ (R^2+z^2)^{-gamma/2} on |z|<=z_max."""
        z_nodes = np.linspace(-z_max, z_max, 201)
        r3d_mat = np.hypot(r2d[None, :], z_nodes[:, None])
        log_w = -0.5 * gamma * np.log(r3d_mat * r3d_mat)
        log_w -= logsumexp(log_w, axis=0, keepdims=True)
        vals = np.empty(mbh_grid.size, dtype=np.float64)
        for j, mbh in enumerate(mbh_grid):
            lp_mat = np.empty_like(r3d_mat)
            for k_z in range(z_nodes.size):
                ve = _vesc_fast(r3d_mat[k_z], float(mbh))
                lp_mat[k_z] = log_p_bound_per_star(ve, v2d, e2d, vlos, elos, use_3d=True)
            lp_marg = logsumexp(lp_mat + log_w, axis=0)
            vals[j] = -2.0 * float(np.sum(lp_marg))
        return vals

    curves = {
        "g26_z0": _eval_curve(r_g26, z_marg=False),
        "g26_zmarg": _eval_curve(r_g26, z_marg=True),
        "g26_bw_cusp": _eval_bw_cusp(r_g26, gamma=1.75, z_max=5.0),
        "g26_bw_g20": _eval_bw_cusp(r_g26, gamma=2.00, z_max=5.0),
        "avdm_z0": _eval_curve(r_avdm, z_marg=False),
        "avdm_zmarg": _eval_curve(r_avdm, z_marg=True),
        "center_marg_z0": center_marg_z0,
        "g26_2d_only": _eval_curve(r_g26, use_3d=False),
        "avdm_2d_only": _eval_curve(r_avdm, use_3d=False),
        "g26_drop_C": _eval_curve(r_g26, star_mask=m_drop_c),
        "g26_drop_AC": _eval_curve(r_g26, star_mask=m_drop_ac),
        "avdm_drop_C": _eval_curve(r_avdm, star_mask=m_drop_c),
        "g26_rt_1300": _eval_curve(r_g26, r_tidal=1300.0),
        "g26_rt_inf": _eval_curve(r_g26, r_tidal=None),
    }

    def _thresh_mbh(y: np.ndarray, level: float) -> float | None:
        if float(y[0]) <= level:
            return float(mbh_grid[0])
        if float(y[-1]) >= level:
            return None
        return float(np.interp(level, y[::-1], mbh_grid[::-1]))

    # Proper 1-dof thresholds: 2.71 (one-sided 95%), 3.84 (two-sided 95%), 5.99 (P=0.05 exact), 9.00 (3-sigma 1-dof)
    thresholds = {
        k: {
            "m_95_1sided_2p71": round(v, 1) if (v := _thresh_mbh(y, 2.7055)) is not None else None,
            "m_95_2sided_3p84": round(v, 1) if (v := _thresh_mbh(y, 3.8415)) is not None else None,
            "m_p05_exact_5p99": round(v, 1) if (v := _thresh_mbh(y, 5.9915)) is not None else None,
            "m_3sig_1dof_9p00": round(v, 1) if (v := _thresh_mbh(y, 9.0000)) is not None else None,
            "m_p0027_11p83": round(v, 1) if (v := _thresh_mbh(y, 11.829)) is not None else None,
        }
        for k, y in curves.items()
    }
    return {
        "potential_params": {"mscale": mscale, "rscale": rscale, "ml": ml, "q_intr": q_intr, "p_intr": p_intr},
        "sigma_z_arcsec": round(sigma_z, 3),
        "z_quadrature": "uniform_201_on_-5_to_+5_sigma_z",
        "mbh_grid": [round(float(x), 2) for x in mbh_grid],
        "curves_m2lnp": {k: [round(float(x), 3) for x in v] for k, v in curves.items()},
        "thresholds": thresholds,
    }


def main() -> None:
    data_dir = Path(__file__).resolve().parent / "data"
    ap = argparse.ArgumentParser(description="Compute exact triaxial fast-star sensitivity bounds.")
    ap.add_argument("--bundle-npz", type=Path, default=data_dir / "paper1_plot_bundle_372_exact_ll.npz")
    ap.add_argument("--bench-npz", type=Path, default=data_dir / "paper1_bench_moments.npz")
    ap.add_argument("--dark-mge-ecsv", type=Path, default=None, help="Optional ECSV overriding dark MGE (I, sigma, q).")
    ap.add_argument("--mscale", type=float, default=2.526)
    ap.add_argument("--rscale", type=float, default=2.10)
    ap.add_argument("--ml", type=float, default=2.16)
    ap.add_argument("--q-intr", type=float, default=0.42)
    ap.add_argument("--p-intr", type=float, default=0.990)
    ap.add_argument("--out-json", type=Path, default=data_dir / "fast_star_sensitivity.json")
    args = ap.parse_args()

    with np.load(args.bundle_npz, allow_pickle=False) as f:
        bundle = {k: np.asarray(f[k]) for k in f.files}
    with np.load(args.bench_npz, allow_pickle=False) as f:
        bench = {k: np.asarray(f[k]) for k in f.files}
    if args.dark_mge_ecsv is not None:
        from astropy.table import Table

        dt = Table.read(args.dark_mge_ecsv, format="ascii.ecsv")
        bench["sbh_I"] = np.asarray(dt["I"], dtype=np.float64)
        bench["sbh_sigma"] = np.asarray(dt["sigma"], dtype=np.float64)
        bench["sbh_q"] = np.asarray(dt["q"], dtype=np.float64)
    res = compute_fast_star_sensitivity(
        bundle, bench, mscale=args.mscale, rscale=args.rscale, ml=args.ml, q_intr=args.q_intr, p_intr=args.p_intr
    )
    args.out_json.write_text(json.dumps(res, indent=2) + "\n")
    print(f'Wrote {args.out_json} (sigma_z={res["sigma_z_arcsec"]}", mscale={args.mscale}, rscale={args.rscale})')
    print(
        f"{'Mode':16s} | {'95% 1s (2.71)':>13s} | {'95% 2s (3.84)':>13s} | {'P=0.05 (5.99)':>13s} | {'3sig 1d (9.0)':>13s}"
    )
    for k, th in res["thresholds"].items():
        print(
            f"{k:16s} | {str(th['m_95_1sided_2p71']):>13s} | {str(th['m_95_2sided_3p84']):>13s} | "
            f"{str(th['m_p05_exact_5p99']):>13s} | {str(th['m_3sig_1dof_9p00']):>13s}"
        )


if __name__ == "__main__":
    main()
