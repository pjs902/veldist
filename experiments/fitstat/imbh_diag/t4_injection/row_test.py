#!/usr/bin/env python3
"""Doc 25, test R1-1: are the star rows and the widening for the extra speed of faint stars unbiased for smooth velocity distributions?

Stars at R < 30", F814W < 19.5 with their real errors and speed factors f; true velocities from N(0, (f sigma)^2), errors added. Reference: the exact
Gaussian likelihood. Binned: cell masses of N(0, sigma^2), widened by f, star rows with or without the correction for the slope inside cells.
Printed: error of the best sigma and of Delta = -2 ln L(sigma 20.3) - (-2 ln L(19.5)), same stars, mean +- error over samples.
Usage: run_relinked.sh rowtest
"""
import numpy as np
from scipy.special import ndtr

import eta_groups as E
import t4
from equip_scan import stretch
from veldist.fitstat import _cdf_regrid_matrix, sharpen_matrix
from veldist.veldist2d import precompute_design_matrix_2d, setup_grid_2d

K, TRUE, SIG, SAMPLES, C = E.K, 19.5, np.arange(18.7, 20.75, 0.2), 20, 1e-4


def main():
    st, _, mag, r, eta, lnm = E.star_table()
    with np.load(t4.PROD_PACK / "hst_veldist_pm_2dhist.npz") as z:
        half = float(z["vxrange"])
    e, grid, S = np.linspace(-half, half, K + 1), setup_grid_2d((0.0, 0.0), (2 * half, 2 * half), (K, K)), sharpen_matrix(K)
    i = np.flatnonzero((r < E.R_CORE) & (mag < 19.5))
    cov = st["cov"][i]
    out = {}
    for label, f in (("no extra speed", np.ones(len(i))), ("extra speed", E.factors(eta[i], lnm[i], 0.0))):
        o = np.argsort(f)
        groups = np.array_split(o, 60)  # finer than the 8 groups per aperture of the scorer
        cell = {s: np.diff(ndtr(e / s)) for s in SIG}
        wid = {"stretch": [stretch(e, f[g].mean()) for g in groups], "regrid": [_cdf_regrid_matrix(e * f[g].mean(), e) for g in groups]}
        for k in range(SAMPLES):
            rng = np.random.default_rng([25, k])
            v = rng.standard_normal((len(i), 2)) * (TRUE * f)[:, None] + np.einsum("nij,nj->ni", np.linalg.cholesky(cov), rng.standard_normal((len(i), 2)))
            ex = []
            for s in SIG:
                q = cov + (s * f)[:, None, None] ** 2 * np.eye(2)
                ex.append((np.einsum("ni,nij,nj->n", v, np.linalg.inv(q), v) + np.log(np.linalg.det(q))).sum())
            M = precompute_design_matrix_2d(*v.T, cov, grid).astype(float)
            Ms = M @ S
            for rows, m in (("plain", M), ("clipped", np.maximum(Ms, 0)), ("unclipped", Ms)):
                for w, mats in wid.items():
                    ll = []
                    for s in SIG:
                        p = np.empty(len(i))
                        for g, a in zip(groups, mats, strict=True):
                            x = a @ cell[s]
                            p[g] = m[g] @ ((1 - C) * np.outer(x, x).ravel() / x.sum() ** 2 + C / K**2)
                        assert p.min() > 0, (rows, w, s, p.min())
                        ll.append(-2 * np.log(p).sum())
                    out.setdefault((label, rows, w), []).append((fit(ll) - fit(ex), delta(ll) - delta(ex)))
        print(f"{label}: stars {len(i)}, mean factor {f.mean():.3f}, exact best sigma of the last sample {fit(ex):.3f}, exact Delta {delta(ex):.1f}", flush=True)
    for k, x in out.items():
        m, s = np.mean(x, 0), np.std(x, 0, ddof=1) / np.sqrt(SAMPLES)
        print(f"R1-1 {k[0]}, rows {k[1]}, widening {k[2]}: sigma error {m[0]:+.3f} +- {s[0]:.3f} km/s, Delta error {m[1]:+.1f} +- {s[1]:.1f}", flush=True)


def fit(y):
    a, b, _ = np.polyfit(SIG, y, 2)
    return -b / (2 * a)


def delta(y):
    return y[int(np.argmin(np.abs(SIG - 20.3)))] - y[int(np.argmin(np.abs(SIG - TRUE)))]


if __name__ == "__main__":
    main()
