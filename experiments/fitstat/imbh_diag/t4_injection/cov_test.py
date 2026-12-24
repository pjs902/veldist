#!/usr/bin/env python3
"""Doc 25, test R2-1: does the star-based quadratic form keep the dispersion information of every data set, and is it unbiased?

Observed positions and errors of HST, Gaia, MUSE and RVS; velocities N(0, sigma_a^2) with sigma_a of the aperture, errors added. The scale s of all
dispersions is measured per set with (exact) the Gaussian likelihood, (binned) the likelihood of the star rows, (full) the quadratic form of
fitstat.expected_terms and (diagonal) the same form with independent cells. Expansion point at the truth and 3% too hot, as a pooled neighbour can be.
Usage: run_relinked.sh covtest [hst gaia muse rvs]
"""
import sys

import numpy as np
from scipy.special import ndtr

import t4
import fitstat_next as F  # src/veldist/fitstat.py of the current branch
from veldist.veldist import precompute_design_matrix
from veldist.veldist2d import precompute_design_matrix_2d, setup_grid_2d

SAMPLES, S, OFFS, MAX_AP = 20, np.linspace(0.94, 1.06, 13), (1.0, 1.03), 200
W = t4.W


def sets(name):
    """edges, list of errors (n,) or covariances (n, 2, 2), dispersion per aperture."""
    if name in ("hst", "gaia"):
        with np.load(t4.PROD_PACK / f"{name}_veldist_pm_2dhist.npz") as z:
            half, h = float(z["vxrange"]), z["PM_lap_h0"]
        e = np.linspace(-half, half, h.shape[1] + 1)
        if name == "hst":
            st, members = t4.hst_stars()
            err = [st["cov"][i] for i in members]
        else:
            import rebuild_gaia_pm_gg as G

            err = [b["cov"] for b in G.build_gaia_bin_data(*(W / "dr4std/inv/pm" / f for f in ("veldist_input_dr4.csv", "local_west_bins.dat", "local_west_std.npz")))[0]]
        p = np.stack([h.sum(2), h.sum(1)], 1)
    else:
        from astropy.table import Table

        t = Table.read(t4.PROD_PACK / ("veldist_kinematics.ecsv" if name == "muse" else "rvs_veldist_kinematics.ecsv"))
        c, dv = np.asarray(t.meta["vcent"], float), float(t.meta["dv"])
        e = np.append(c - dv / 2, c[-1] + dv / 2)
        if name == "muse":
            err = [b["err"] for b in t4.muse_stars()[0]]
        else:
            import build_rvs_los_pack as V

            cat = V.load_rvs_catalog(W / "dr4std/inv/rvs/rvs_in.csv", p_min=0.9, rmax_arcsec=2400.0)[0]
            cat["v_final"] = 0.0
            err = [b["err"] for b in V.assign_and_filter_bins(cat, V.read_ref_rvs_grid(t4.PROD_PACK), rmin_bin_center=360.0, rmax_pixel=2400.0)[0]]
        p = None
    if p is None:  # dispersion of the set, the same in all apertures: 14 (MUSE), 9 (RVS) km/s
        sig = np.full(len(err), 14.0 if name == "muse" else 9.0)
    else:
        x = (e[1:] + e[:-1]) / 2
        p = p / p.sum(2, keepdims=True)
        sig = np.sqrt(((p @ x**2 - (p @ x) ** 2) - (e[1] - e[0]) ** 2 / 12).mean(1))
    return e, err, sig


def mass(e, s, two):
    c = np.diff(ndtr(e / s))
    return np.outer(c, c).ravel() if two else c


def fit(y):
    """Best scale and curvature of a chi2 curve over S."""
    a, b, _ = np.polyfit(S - 1, y, 2)
    return 1 - b / (2 * a), 2 * a


def run(name, OFF):
    e, err, sig = sets(name)
    two, k, half = err[0].ndim == 3, len(e) - 1, e[-1]
    rng = np.random.default_rng([26, len(name), ord(name[0])])
    ap = [a for a in rng.permutation(len(err)) if len(err[a]) >= 10][:MAX_AP]
    sharp = F.sharpen_matrix(k, 2 if two else 1)
    out = np.zeros((SAMPLES, 4, len(S)))
    grid = setup_grid_2d((0.0, 0.0), (2 * half, 2 * half), (k, k)) if two else None
    lost = 0
    for a in ap:
        c, s0 = err[a], sig[a]
        n = len(c)
        sd = np.sqrt(np.diagonal(c, axis1=1, axis2=2)) if two else np.asarray(c)
        h0, hs = mass(e, OFF * s0, two), np.stack([mass(e, s0 * s, two) for s in S], 1)
        h0, hs = h0 / h0.sum(), hs / hs.sum(0)
        F_a = None
        for j in range(SAMPLES):
            z = rng.standard_normal((2, n, 2) if two else (2, n))
            v = s0 * z[0] + (np.einsum("nij,nj->ni", np.linalg.cholesky(c), z[1]) if two else sd * z[1])
            ok = (np.abs(v) < half).all(1) if two else np.abs(v) < half
            lost += n - ok.sum()
            v, cc = v[ok], c[ok]
            for i, s in enumerate(S):
                if two:
                    q = cc + (s * s0) ** 2 * np.eye(2)
                    out[j, 0, i] += (np.einsum("ni,nij,nj->n", v, np.linalg.inv(q), v) + np.log(np.linalg.det(q))).sum()
                else:
                    q = cc**2 + (s * s0) ** 2
                    out[j, 0, i] += (v**2 / q + np.log(q)).sum()
            m = precompute_design_matrix_2d(*v.T, cc, grid) if two else precompute_design_matrix(v, cc, (e[1:] + e[:-1]) / 2, e[1] - e[0])
            m = np.asarray(m, float)
            ms = F.sharpened_rows(m, h0, sharp)
            p = ms @ hs
            bad = (p <= 0).any(1)
            p[bad] = m[bad] @ hs
            out[j, 1] -= 2 * np.log(p).sum(0)
            if F_a is None:
                F_a = F.expected_terms(m, h0, sd[ok], e, sharpen=sharp)[0]
            g = len(v) - ms.T @ (1 / (ms @ h0))
            d = hs - h0[:, None]
            out[j, 2] += np.einsum("ki,kl,li->i", d, F_a, d) + 2 * g @ d
            R = F_a + 1e-3 * n * np.eye(len(F_a))  # DYNAMITE's ridge; data d0 = h0 - R^-1 g, errors from the diagonal of R^-1
            C = np.linalg.inv(R) if j == 0 else C  # noqa: F821
            d0 = -C @ g
            out[j, 3] += ((d - d0[:, None]) ** 2 / np.diag(C)[:, None]).sum(0)
    r = np.array([[fit(y) for y in x] for x in out])  # sample, method, (scale, curvature)
    print(f"R2-1 {name}, expansion point {OFF}: {len(ap)} apertures, {sum(len(err[a]) for a in ap)} stars, dispersion {np.median(sig):.1f}, median error {np.median(np.concatenate([np.ravel(np.sqrt(np.diagonal(err[a], axis1=1, axis2=2)) if two else err[a]) for a in ap])):.1f}, "
          f"cell {e[1] - e[0]:.1f} km/s; outside the grid {lost / SAMPLES:.1f} stars per sample", flush=True)
    for i, lab in enumerate(("binned", "full", "diagonal"), 1):
        dif = 100 * (r[:, i, 0] - r[:, 0, 0])
        ratio = r[:, i, 1] / r[:, 0, 1]
        true = (r[:, 0, 0].var(ddof=1) / r[:, i, 0].var(ddof=1))
        print(f"R2-1 {name} {lab}: dispersion error {dif.mean():+.2f} +- {dif.std(ddof=1) / np.sqrt(SAMPLES):.2f} %, information claimed {ratio.mean():.3f}, scatter against exact {dif.std(ddof=1):.2f} % "
              f"(exact error {100 * r[:, 0, 0].std(ddof=1):.2f} %), information from the scatter {true:.2f}", flush=True)


if __name__ == "__main__":
    for x in sys.argv[1:] or ("muse", "rvs", "gaia", "hst"):
        for off in OFFS:
            run(x, off)
    print("=== COVARIANCE TEST COMPLETE ===")
