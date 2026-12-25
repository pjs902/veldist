"""Measure exact Satterthwaite-Godambe composite-likelihood covariance-inflation factors kappa = N_corr.

For each aperture a in each histogram dataset (hst_pm, gaia_pm, veldist/MUSE, rvs/Gaia RVS),
computes the moment-space Jacobian J = dh / dtheta on the closed velocity grid:
  - 2D ProperMotions: theta = (mu_x, mu_y, sig_x, sig_y, rho)  [p = 5], plus +amplitude [p = 6]
  - 1D BayesLOSVD:    theta = (mu, sig, h3, h4)                [p = 4] and (mu, sig) [p = 2]

Then forms the exact moment-space Fisher matrices:
  - I_diag  = J^T diag(1 / e^2) J         (diagonal chi2 sensitivity matrix used by DYNAMITE)
  - I_exact = J^T F_a J                   (exact per-star Fisher information F_a = M_a^T diag(1/p0^2) M_a)
  - I_mult  = N_a * J^T diag(1 / g) J     (error-free multinomial Fisher information)

The coordinate-invariant Satterthwaite-Godambe composite-likelihood scaling factor (Lindsay 1988;
Varin, Reid & Firth 2011; Pace, Salvan & Sartori 2011) is:
    kappa_a = (1 / p) * tr(I_true^{-1} I_diag)

For GaussHermite (lvm), moments (v, sigma, h3, h4) are directly fitted with their own error bars,
so kappa = 1.0 by construction.

Usage (on astro-node-11):
  /nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python -u measure_ncorr.py \
      --input-dir /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid_v2_bench/input \
      --out-json ncorr_godambe.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from astropy.table import Table
from scipy.special import ndtr


def _cell_gauss_1d(edges: np.ndarray, mu: float, sig: float) -> np.ndarray:
    g = np.diff(ndtr((edges - mu) / sig))
    return g / g.sum()


def _cell_gh_1d(edges: np.ndarray, mu: float, sig: float, h3: float = 0.0, h4: float = 0.0) -> np.ndarray:
    """Cell-integrated 1D Gauss-Hermite distribution (via 5-point Gauss-Legendre per cell)."""
    gl_x = np.array([-0.9061798459, -0.5384693101, 0.0, 0.5384693101, 0.9061798459])
    gl_w = np.array([0.2369268851, 0.4786286705, 0.5688888889, 0.4786286705, 0.2369268851])
    a = edges[:-1, None]
    b = edges[1:, None]
    v = 0.5 * (b - a) * gl_x[None, :] + 0.5 * (a + b)
    w = (v - mu) / sig
    # van der Marel & Franx (1993) orthonormal H3, H4
    H3 = (2.0 * np.sqrt(2.0) * w**3 - 3.0 * np.sqrt(2.0) * w) / np.sqrt(6.0)
    H4 = (4.0 * w**4 - 12.0 * w**2 + 3.0) / np.sqrt(24.0)
    pdf = np.exp(-0.5 * w**2) / (np.sqrt(2.0 * np.pi) * sig) * np.maximum(1.0 + h3 * H3 + h4 * H4, 1e-12)
    cell_m = 0.5 * (b[:, 0] - a[:, 0]) * (pdf @ gl_w)
    return cell_m / cell_m.sum()


def _cell_bivar_gauss_2d(
    ex: np.ndarray, ey: np.ndarray, mux: float, muy: float, sx: float, sy: float, rho: float
) -> np.ndarray:
    """Cell-integrated 2D bivariate Gaussian (3x3 Gauss-Legendre per cell -> exact to 1e-7)."""
    gl_x = np.array([-0.7745966692414834, 0.0, 0.7745966692414834])
    gl_w = np.array([5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0])
    vx = 0.5 * (ex[1:] - ex[:-1])[:, None] * gl_x[None, :] + 0.5 * (ex[1:] + ex[:-1])[:, None]  # (kx, 3)
    vy = 0.5 * (ey[1:] - ey[:-1])[:, None] * gl_x[None, :] + 0.5 * (ey[1:] + ey[:-1])[:, None]  # (ky, 3)
    dx = (vx - mux) / sx  # (kx, 3)
    dy = (vy - muy) / sy  # (ky, 3)
    omr2 = max(1.0 - rho * rho, 1e-6)
    # quad shape: (kx, 3, ky, 3)
    q = (dx[:, :, None, None] ** 2 + dy[None, None, :, :] ** 2 - 2.0 * rho * dx[:, :, None, None] * dy[None, None, :, :]) / omr2
    dens = np.exp(-0.5 * q) / (2.0 * np.pi * sx * sy * np.sqrt(omr2))
    # Integrate over 3x3 quadrature points
    w2 = np.outer(gl_w, gl_w)  # (3, 3)
    hx = 0.5 * (ex[1:] - ex[:-1])
    hy = 0.5 * (ey[1:] - ey[:-1])
    mass = np.einsum("iajb,ab,i,j->ij", dens, w2, hx, hy)
    return mass / mass.sum()


def _fit_moments_1d(edges: np.ndarray, h: np.ndarray) -> tuple[float, float]:
    c = 0.5 * (edges[:-1] + edges[1:])
    dv = float(edges[1] - edges[0])
    w = np.maximum(h, 0.0)
    w = w / w.sum()
    mu = float(np.sum(w * c))
    var = float(np.sum(w * (c - mu) ** 2)) - dv**2 / 12.0
    return mu, float(np.sqrt(max(var, (0.25 * dv) ** 2)))


def _fit_moments_2d(ex: np.ndarray, ey: np.ndarray, h: np.ndarray) -> tuple[float, float, float, float, float]:
    cx = 0.5 * (ex[:-1] + ex[1:])
    cy = 0.5 * (ey[:-1] + ey[1:])
    dvx = float(ex[1] - ex[0])
    dvy = float(ey[1] - ey[0])
    w = np.maximum(h, 0.0)
    w = w / w.sum()
    mux = float(np.sum(w.sum(axis=1) * cx))
    muy = float(np.sum(w.sum(axis=0) * cy))
    vx = float(np.sum(w.sum(axis=1) * (cx - mux) ** 2)) - dvx**2 / 12.0
    vy = float(np.sum(w.sum(axis=0) * (cy - muy) ** 2)) - dvy**2 / 12.0
    sx = float(np.sqrt(max(vx, (0.25 * dvx) ** 2)))
    sy = float(np.sqrt(max(vy, (0.25 * dvy) ** 2)))
    cov = float(np.sum(w * np.outer(cx - mux, cy - muy)))
    rho = float(np.clip(cov / (sx * sy), -0.6, 0.6))
    return mux, muy, sx, sy, rho


def _jacobian_2d(ex: np.ndarray, ey: np.ndarray, mux: float, muy: float, sx: float, sy: float, rho: float) -> tuple[np.ndarray, np.ndarray]:
    """Central finite-difference Jacobian J of shape (kx*ky, 5) for (mux, muy, sx, sy, rho)."""
    g0 = _cell_bivar_gauss_2d(ex, ey, mux, muy, sx, sy, rho)
    eps = [1e-3 * sx, 1e-3 * sy, 1e-3 * sx, 1e-3 * sy, 1e-3]
    p0 = [mux, muy, sx, sy, rho]
    cols = []
    for k, de in enumerate(eps):
        pp = list(p0)
        pm = list(p0)
        pp[k] += de
        pm[k] -= de
        gp = _cell_bivar_gauss_2d(ex, ey, *pp)
        gm = _cell_bivar_gauss_2d(ex, ey, *pm)
        cols.append(((gp - gm) / (2.0 * de)).ravel())
    return g0.ravel(), np.column_stack(cols)


def _jacobian_1d(edges: np.ndarray, mu: float, sig: float) -> tuple[np.ndarray, np.ndarray]:
    """Central finite-difference Jacobian J of shape (K, 4) for (mu, sig, h3, h4)."""
    g0 = _cell_gh_1d(edges, mu, sig, 0.0, 0.0)
    eps = [1e-3 * sig, 1e-3 * sig, 1e-3, 1e-3]
    p0 = [mu, sig, 0.0, 0.0]
    cols = []
    for k, de in enumerate(eps):
        pp = list(p0)
        pm = list(p0)
        pp[k] += de
        pm[k] -= de
        gp = _cell_gh_1d(edges, *pp)
        gm = _cell_gh_1d(edges, *pm)
        cols.append((gp - gm) / (2.0 * de))
    return g0, np.column_stack(cols)


def _exact_fisher_matrix_csr(
    indptr: np.ndarray,
    cell: np.ndarray,
    mass: np.ndarray,
    h0_flat: np.ndarray,
    J: np.ndarray,
    s0: int,
    s1: int,
) -> np.ndarray:
    """Compute p x p exact per-star Fisher matrix J^T M^T diag(1/p0^2) M J for one aperture."""
    p = J.shape[1]
    i0 = int(indptr[s0])
    i1 = int(indptr[s1])
    if s1 <= s0 or i1 <= i0:
        return np.full((p, p), np.nan)
    sub_ptr = indptr[s0 : s1 + 1] - i0
    sub_cell = cell[i0:i1]
    sub_mass = mass[i0:i1].astype(np.float64)
    starts = sub_ptr[:-1]
    # p0: (n_stars,)
    p0 = np.add.reduceat(sub_mass * h0_flat[sub_cell], starts)
    # MJ: (n_stars, p)
    MJ = np.empty((s1 - s0, p), dtype=np.float64)
    for k in range(p):
        MJ[:, k] = np.add.reduceat(sub_mass * J[sub_cell, k], starts)
    ok = p0 > 1e-12
    W = MJ[ok] / p0[ok, None]
    return W.T @ W


def _godambe_kappa(I_true: np.ndarray, I_diag: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Return (kappa_trace = tr(I_true^-1 I_diag)/p, kappa_geom = det^(1/p), eigs)."""
    if not (np.all(np.isfinite(I_true)) and np.all(np.isfinite(I_diag))):
        return np.nan, np.nan, np.full(I_true.shape[0], np.nan)
    p = I_true.shape[0]
    try:
        M = np.linalg.solve(I_true, I_diag)
        eigs = np.real(np.linalg.eigvals(M))
        eigs = np.maximum(eigs, 1e-12)
        return float(np.mean(eigs)), float(np.exp(np.mean(np.log(eigs)))), np.sort(eigs)
    except np.linalg.LinAlgError:
        return np.nan, np.nan, np.full(p, np.nan)


def _stats(arr: np.ndarray) -> dict:
    v = arr[np.isfinite(arr)]
    if v.size == 0:
        return {}
    return {
        "med": float(np.median(v)),
        "mean": float(np.mean(v)),
        "p10": float(np.percentile(v, 10)),
        "p25": float(np.percentile(v, 25)),
        "p75": float(np.percentile(v, 75)),
        "p90": float(np.percentile(v, 90)),
    }


def analyze_2d(npz_path: Path, name: str) -> dict:
    z = np.load(npz_path)
    h = np.asarray(z["PM_2dhist"], dtype=np.float64)
    e = np.asarray(z["PM_2dhist_sigma"], dtype=np.float64)
    nused = np.asarray(z["n_star_used"] if "n_star_used" in z.files else z["nstarbin"], dtype=np.float64)
    xbin = np.asarray(z["xbin"], dtype=np.float64)
    ybin = np.asarray(z["ybin"], dtype=np.float64)
    rbin = np.hypot(xbin, ybin)
    vxr = float(np.asarray(z["vxrange"]).ravel()[0])
    vyr = float(np.asarray(z["vyrange"]).ravel()[0])
    n_ap, kx, ky = h.shape
    ex = np.linspace(-vxr, vxr, kx + 1)
    ey = np.linspace(-vyr, vyr, ky + 1)

    has_stars = "PM_star_indptr" in z.files
    if has_stars:
        indptr = np.asarray(z["PM_star_indptr"], dtype=np.int64)
        cell = np.asarray(z["PM_star_cell"], dtype=np.int64)
        mass = np.asarray(z["PM_star_mass"], dtype=np.float32)
        ap_id = np.asarray(z["PM_star_aperture"], dtype=np.int64)
        h0_all = np.asarray(z["PM_lap_h0"], dtype=np.float64)
        counts = np.bincount(ap_id, minlength=n_ap)
        ap_ptr = np.zeros(n_ap + 1, dtype=np.int64)
        np.cumsum(counts, out=ap_ptr[1:])

    k_ex_tr = np.full(n_ap, np.nan)
    k_ex_gm = np.full(n_ap, np.nan)
    k_ex_5p_amp = np.full(n_ap, np.nan)
    k_m_tr = np.full(n_ap, np.nan)
    k_ex_mu_sub = np.full(n_ap, np.nan)
    k_ex_sig_sub = np.full(n_ap, np.nan)
    k_ex_rho_sub = np.full(n_ap, np.nan)

    for a in range(n_ap):
        s = float(h[a].sum())
        hn = h[a] / s
        en = (e[a] / s).ravel()
        mux, muy, sx, sy, rho = _fit_moments_2d(ex, ey, hn)
        g0, J5 = _jacobian_2d(ex, ey, mux, muy, sx, sy, rho)
        J6 = np.column_stack([J5, g0])  # includes free amplitude

        inv_e2 = np.where(en > 0, 1.0 / (en**2), 0.0)
        I_diag5 = J5.T @ (inv_e2[:, None] * J5)
        I_diag6 = J6.T @ (inv_e2[:, None] * J6)

        inv_g = np.zeros_like(g0)
        ok_g = g0 > 1e-12
        inv_g[ok_g] = 1.0 / g0[ok_g]
        I_mult5 = float(nused[a]) * (J5.T @ (inv_g[:, None] * J5))
        k_m_tr[a], _, _ = _godambe_kappa(I_mult5, I_diag5)

        if has_stars:
            s0, s1 = int(ap_ptr[a]), int(ap_ptr[a + 1])
            h0f = h0_all[a].ravel()
            h0f = h0f / h0f.sum()
            I_ex6 = _exact_fisher_matrix_csr(indptr, cell, mass, h0f, J6, s0, s1)
            I_ex5 = I_ex6[:5, :5]
            k_ex_tr[a], k_ex_gm[a], _ = _godambe_kappa(I_ex5, I_diag5)
            k_ex_5p_amp[a], _, _ = _godambe_kappa(I_ex6, I_diag6)
            k_ex_mu_sub[a], _, _ = _godambe_kappa(I_ex5[:2, :2], I_diag5[:2, :2])
            k_ex_sig_sub[a], _, _ = _godambe_kappa(I_ex5[2:4, 2:4], I_diag5[2:4, 2:4])
            k_ex_rho_sub[a] = float(I_diag5[4, 4] / I_ex5[4, 4]) if I_ex5[4, 4] > 0 else np.nan

    return {
        "name": name,
        "n_ap": n_ap,
        "p_moments": 5,
        "nstar_total": int(np.sum(nused)),
        "kappa_exact_5d_trace": _stats(k_ex_tr),
        "kappa_exact_5d_geom": _stats(k_ex_gm),
        "kappa_exact_6d_amp_trace": _stats(k_ex_5p_amp),
        "kappa_mult_5d_trace": _stats(k_m_tr),
        "kappa_sub_mu": _stats(k_ex_mu_sub),
        "kappa_sub_sig": _stats(k_ex_sig_sub),
        "kappa_sub_rho": _stats(k_ex_rho_sub),
        "per_ap_r_arcsec": rbin.tolist(),
        "per_ap_kappa_5d": k_ex_tr.tolist(),
    }


def analyze_1d(ecsv_path: Path, name: str, stars_npz: Path | None = None) -> dict:
    t = Table.read(ecsv_path)
    n_ap = len(t)
    nvbins = int(t.meta["nvbins"])
    dv = float(t.meta["dv"])
    vcent = np.asarray(t.meta["vcent"], dtype=np.float64)
    edges = np.empty(nvbins + 1, dtype=np.float64)
    edges[1:-1] = 0.5 * (vcent[:-1] + vcent[1:])
    edges[0] = vcent[0] - 0.5 * dv
    edges[-1] = vcent[-1] + 0.5 * dv

    h = np.column_stack([np.asarray(t[f"losvd_{k}"], dtype=np.float64) for k in range(nvbins)])
    e = np.column_stack([np.asarray(t[f"dlosvd_{k}"], dtype=np.float64) for k in range(nvbins)])
    nstar = np.asarray(t["bin_flux"], dtype=np.float64)

    has_stars = stars_npz is not None and stars_npz.exists()
    if has_stars:
        z = np.load(stars_npz)
        indptr = np.asarray(z["LOS_star_indptr"], dtype=np.int64)
        cell = np.asarray(z["LOS_star_cell"], dtype=np.int64)
        mass = np.asarray(z["LOS_star_mass"], dtype=np.float32)
        ap_id = np.asarray(z["LOS_star_aperture"], dtype=np.int64)
        h0_all = np.asarray(z["LOS_lap_h0"], dtype=np.float64)
        counts = np.bincount(ap_id, minlength=n_ap)
        ap_ptr = np.zeros(n_ap + 1, dtype=np.int64)
        np.cumsum(counts, out=ap_ptr[1:])
        nused = counts.astype(np.float64)
    else:
        nused = nstar.copy()

    k_ex_2d = np.full(n_ap, np.nan)
    k_ex_4d = np.full(n_ap, np.nan)
    k_ex_2d_gm = np.full(n_ap, np.nan)
    k_m_2d = np.full(n_ap, np.nan)
    k_m_4d = np.full(n_ap, np.nan)

    for a in range(n_ap):
        s = float(h[a].sum())
        hn = h[a] / s
        en = e[a] / s
        mu, sig = _fit_moments_1d(edges, hn)
        g0, J4 = _jacobian_1d(edges, mu, sig)
        J2 = J4[:, :2]

        inv_e2 = np.where(en > 0, 1.0 / (en**2), 0.0)
        I_d2 = J2.T @ (inv_e2[:, None] * J2)
        I_d4 = J4.T @ (inv_e2[:, None] * J4)

        inv_g = np.zeros_like(g0)
        ok_g = g0 > 1e-12
        inv_g[ok_g] = 1.0 / g0[ok_g]
        I_m2 = float(nused[a]) * (J2.T @ (inv_g[:, None] * J2))
        I_m4 = float(nused[a]) * (J4.T @ (inv_g[:, None] * J4))
        k_m_2d[a], _, _ = _godambe_kappa(I_m2, I_d2)
        k_m_4d[a], _, _ = _godambe_kappa(I_m4, I_d4)

        if has_stars:
            s0, s1 = int(ap_ptr[a]), int(ap_ptr[a + 1])
            h0f = h0_all[a].ravel()
            h0f = h0f / h0f.sum()
            I_e4 = _exact_fisher_matrix_csr(indptr, cell, mass, h0f, J4, s0, s1)
            I_e2 = I_e4[:2, :2]
            k_ex_2d[a], k_ex_2d_gm[a], _ = _godambe_kappa(I_e2, I_d2)
            k_ex_4d[a], _, _ = _godambe_kappa(I_e4, I_d4)

    return {
        "name": name,
        "n_ap": n_ap,
        "nstar_total": int(np.sum(nused)),
        "kappa_exact_2d_trace": _stats(k_ex_2d) if has_stars else None,
        "kappa_exact_2d_geom": _stats(k_ex_2d_gm) if has_stars else None,
        "kappa_exact_4d_trace": _stats(k_ex_4d) if has_stars else None,
        "kappa_mult_2d_trace": _stats(k_m_2d),
        "kappa_mult_4d_trace": _stats(k_m_4d),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input-dir", type=Path, required=True)
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args()
    inp = args.input_dir

    res = {
        "hst_pm": analyze_2d(inp / "hst_veldist_pm_2dhist.npz", "hst_pm"),
        "gaia_pm": analyze_2d(inp / "gaia_veldist_pm_2dhist.npz", "gaia_pm"),
        "veldist": analyze_1d(inp / "veldist_kinematics.ecsv", "veldist", inp / "veldist_kinematics_stars.npz"),
        "rvs": analyze_1d(inp / "rvs_veldist_kinematics.ecsv", "rvs", None),
    }

    print("\n=== SATTERTHWAITE-GODAMBE COMPOSITE LIKELIHOOD SCALE kappa = (1/p) tr(I_exact^-1 I_diag) ===")
    for k in ["hst_pm", "gaia_pm"]:
        r = res[k]
        print(
            f"[{k:7s}] 5D(mu,sig,rho): kappa_tr={r['kappa_exact_5d_trace']['med']:.2f} "
            f"[IQR {r['kappa_exact_5d_trace']['p25']:.1f}-{r['kappa_exact_5d_trace']['p75']:.1f}] | "
            f"kappa_gm={r['kappa_exact_5d_geom']['med']:.2f} | "
            f"6D(+amp)={r['kappa_exact_6d_amp_trace']['med']:.2f} | "
            f"sub(mu={r['kappa_sub_mu']['med']:.1f}, sig={r['kappa_sub_sig']['med']:.1f}, rho={r['kappa_sub_rho']['med']:.1f}) | "
            f"mult_5d={r['kappa_mult_5d_trace']['med']:.2f}"
        )
    for k in ["veldist", "rvs"]:
        r = res[k]
        if r["kappa_exact_2d_trace"]:
            print(
                f"[{k:7s}] 2D(mu,sig): kappa_tr={r['kappa_exact_2d_trace']['med']:.2f} "
                f"[IQR {r['kappa_exact_2d_trace']['p25']:.1f}-{r['kappa_exact_2d_trace']['p75']:.1f}] | "
                f"4D(+h3,h4)={r['kappa_exact_4d_trace']['med']:.2f} | "
                f"mult(2D={r['kappa_mult_2d_trace']['med']:.2f}, 4D={r['kappa_mult_4d_trace']['med']:.2f})"
            )
        else:
            print(
                f"[{k:7s}] mult only (no star CSR): 2D(mu,sig)={r['kappa_mult_2d_trace']['med']:.2f} "
                f"[IQR {r['kappa_mult_2d_trace']['p25']:.1f}-{r['kappa_mult_2d_trace']['p75']:.1f}] | "
                f"4D(+h3,h4)={r['kappa_mult_4d_trace']['med']:.2f}"
            )

    if args.out_json is not None:
        args.out_json.write_text(json.dumps(res, indent=2))
        print(f"Wrote {args.out_json}")


if __name__ == "__main__":
    main()
