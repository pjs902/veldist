#!/usr/bin/env python3
"""Per-star bad-measurement rates from quality metrics for the hybrid central likelihood (doc 17).

Calibration sample: Haeberle+24 qa stars (no magnitude limit) with finite F606W metrics, in the annulus 30-60" (no IMBH tail; cluster LOSVD
not in question). With v = (pm1, pm2) km/s, error covariance S, sub-annulus k (30-40, 40-50, 50-60"):
    p(v) = (1-eps) [ w_g N(mu_k, C_k + S) + w_i N(mu_k, C_k + S + s_i^2 I) + w_c N(mu_k, s_c^2 I + S) ] + eps N_field
    (w_g, w_i, w_c) = softmax(0, a_i + b_i.z, a_c + b_c.z),   s_c > s_i
z = standardised [log max(chi2x, chi2y), log o606, log(1 - qfit606), log rx606, log PM error, F606W - 21].
w_i = error underestimation (kernel too narrow), w_c = catastrophic (blend / mismatch). ML fit (JAX + L-BFGS).
Stage 1 'prepare' reads the catalogue (~2.5 min); stage 2 fits (fbad_calib.json). Import: features(), rates_from_calib()."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from astropy.table import Table
from scipy.optimize import minimize
from scipy.special import logsumexp

import build_core_tail as CT
import build_t3_pack as T3

HERE = Path(__file__).resolve().parent
ANN = ((30.0, 40.0), (40.0, 50.0), (50.0, 60.0))
FEAT = ("log_chi2max", "log_o606", "log_1mqfit", "log_rx606", "log_pmerr", "mag606_m21")
MAG_RANGE = (-np.inf, np.inf)  # Haeberle+24 state no magnitude limit for the fast-star search (D has F606W 24.14)


def load_metrics():
    """Astrometry table, row-aligned photometry/quality, qa mask, and the base selection (qa & F606W range)."""
    a = Table.read(T3.ASTRO, memmap=True)
    ids = np.asarray(a["ID"])
    ph = np.load(HERE / "phot_qual.npz")
    real = ids < 999999
    assert np.array_equal(ph["ID"][real], ids[real]), "photometry not row-aligned with astrometry"
    qa = CT.qa_mask(a)
    m6 = ph["mag606"]
    with np.errstate(invalid="ignore"):
        base = qa & ~((m6 < MAG_RANGE[0]) | (m6 > MAG_RANGE[1]))  # NaN magnitude passes: no magnitude cut
    return a, ph, ids, qa, base


def features(a, ph, rows):
    c = lambda k: np.asarray(a[k], np.float64)[rows]  # noqa: E731
    kms = CT.KMS
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.c_[
            np.log10(np.maximum(np.maximum(c("chi2x"), c("chi2y")), 1e-2)),
            np.log10(np.maximum(ph["o606"][rows].astype(float), 1e-4)),
            np.log10(np.maximum(1.0 - ph["qfit606"][rows].astype(float), 1e-4)),
            np.log10(np.maximum(np.abs(ph["rx606"][rows].astype(float)), 1e-4)),
            np.log10(np.maximum(np.maximum(c("pmra_err"), c("pmdec_err")) * kms, 1e-3)),
            ph["mag606"][rows] - 21.0,
        ]
    return z


def _lgauss(v, mu, cov):
    d = v - mu
    det = cov[:, 0, 0] * cov[:, 1, 1] - cov[:, 0, 1] ** 2
    q = (cov[:, 1, 1] * d[:, 0] ** 2 - 2 * cov[:, 0, 1] * d[:, 0] * d[:, 1] + cov[:, 0, 0] * d[:, 1] ** 2) / det
    return -0.5 * q - np.log(2 * np.pi) - 0.5 * np.log(det)


def prepare() -> None:
    """Stage 1 (slow catalogue read): calibration stars -> fbad_calib_sample.npz."""
    a, ph, ids, qa, base = load_metrics()
    st = T3.load_hst_stars(base)
    r = np.hypot(st["x"], st["y"])
    rows_all = np.flatnonzero(base)
    k = np.full(len(r), -1)
    for i, (r0, r1) in enumerate(ANN):
        k[(r >= r0) & (r < r1)] = i
    m = k >= 0
    np.savez(HERE / "fbad_calib_sample.npz", v=np.c_[st["pm1"], st["pm2"]][m], S=st["cov"][m], kk=k[m],
             z=features(a, ph, rows_all[m]))
    print("calibration stars:", int(m.sum()), "per annulus", np.bincount(k[m], minlength=3).tolist())


def main() -> None:
    d = np.load(HERE / "fbad_calib_sample.npz")
    v, S, kk, z = d["v"], d["S"], d["kk"], d["z"]
    if len(v) > 40000:  # shortcut: random subsample for speed; 40k stars for 22 parameters
        j = np.random.default_rng(1).choice(len(v), 40000, replace=False)
        v, S, kk, z = v[j], S[j], kk[j], z[j]
    ok = np.all(np.isfinite(z), 1)
    v, S, kk, z = v[ok], S[ok], kk[ok], z[ok]
    zm, zsd = z.mean(0), z.std(0)
    zs = (z - zm) / zsd
    mu_f, c_f, sig_tot = CT.field_model()
    area = np.array([np.pi * (r1**2 - r0**2) for r0, r1 in ANN])
    n_k = np.bincount(kk, minlength=3)
    eps = np.minimum(sig_tot * area / n_k, 0.05)[kk]
    lf = _lgauss(v, mu_f, c_f[None] + S)
    nb = zs.shape[1]
    import jax

    jax.config.update("jax_enable_x64", True)
    jnp = jax.numpy

    def jgauss(d, cov):
        det = cov[:, 0, 0] * cov[:, 1, 1] - cov[:, 0, 1] ** 2
        q = (cov[:, 1, 1] * d[:, 0] ** 2 - 2 * cov[:, 0, 1] * d[:, 0] * d[:, 1] + cov[:, 0, 0] * d[:, 1] ** 2) / det
        return -0.5 * q - jnp.log(2 * jnp.pi) - 0.5 * jnp.log(det)

    def split(p):
        ai, bi = p[0], p[1 : 1 + nb]
        ac, bc = p[1 + nb], p[2 + nb : 2 + 2 * nb]
        si = jnp.exp(p[2 + 2 * nb])
        sc = si + jnp.exp(p[3 + 2 * nb])  # catastrophic broader than inflation (no label switching)
        rest = p[4 + 2 * nb :].reshape(3, 5)
        return ai, bi, ac, bc, si, sc, rest

    def logw(p, zz):
        ai, bi, ac, bc, *_ = split(p)
        lg = jnp.stack([jnp.zeros(zz.shape[0]), ai + zz @ bi, ac + zz @ bc], 1)
        return jax.nn.log_softmax(lg, axis=1)  # good, inflated, catastrophic (times 1 - eps)

    def jnll(p):
        _, _, _, _, si, sc, rest = split(p)
        l11, l21, l22 = jnp.exp(rest[:, 2]), rest[:, 3], jnp.exp(rest[:, 4])
        C = jnp.stack([jnp.stack([l11**2, l11 * l21], -1), jnp.stack([l11 * l21, l21**2 + l22**2], -1)], -2)
        d = v - rest[kk, :2]
        Ck = C[kk] + S
        eye = jnp.eye(2)[None]
        lw = logw(p, zs) + jnp.log1p(-eps)[:, None]
        comps = jnp.stack([lw[:, 0] + jgauss(d, Ck), lw[:, 1] + jgauss(d, Ck + si**2 * eye),
                           lw[:, 2] + jgauss(d, sc**2 * eye + S), jnp.log(eps) + lf], 1)
        return -jax.scipy.special.logsumexp(comps, axis=1).sum()

    vg = jax.jit(jax.value_and_grad(jnll))

    def nll(p):
        val, g = vg(jnp.asarray(p))
        return float(val), np.asarray(g, dtype=np.float64)

    p0 = [-4.0] + [0.0] * nb + [-6.0] + [0.0] * nb + [np.log(10.0), np.log(60.0)]
    for i in range(3):
        sel = kk == i
        cv = np.cov(v[sel].T)
        p0 += [*np.median(v[sel], 0), 0.5 * np.log(cv[0, 0]), 0.0, 0.5 * np.log(cv[1, 1])]
    res = minimize(nll, np.array(p0), jac=True, method="L-BFGS-B", options={"maxiter": 5000})
    p = res.x
    ai, bi, ac, bc, si, sc, rest = (np.asarray(x) for x in split(p))
    w = np.exp(np.asarray(logw(p, zs)))
    C = []
    for r in rest:
        l11, l21, l22 = np.exp(r[2]), r[3], np.exp(r[4])
        C.append([l11, np.hypot(l21, l22)])
    speed = np.hypot(*(v - rest[kk, :2]).T)
    obs_fast = {f">{t}": int((speed > t).sum()) for t in (50, 60, 70)}
    q = lambda x: {k: float(np.quantile(x, k)) for k in (0.05, 0.5, 0.95, 0.99)}  # noqa: E731
    out = dict(
        sample="qa (no magnitude limit; stars with all quality metrics finite), R 30-60 arcsec", n=int(len(v)),
        n_dropped_nonfinite_metric=int((~ok).sum()), features=list(FEAT), z_mean=zm.tolist(), z_std=zsd.tolist(),
        a_infl=float(ai), b_infl=bi.tolist(), a_cat=float(ac), b_cat=bc.tolist(), sigma_infl=float(si),
        sigma_cat=float(sc), cluster_mu=rest[:, :2].tolist(), cluster_sig_axes=C, nll=float(res.fun),
        converged=bool(res.success), message=str(res.message), f_infl=q(w[:, 1]), f_cat=q(w[:, 2]),
        f_infl_mean=float(w[:, 1].mean()), f_cat_mean=float(w[:, 2].mean()),
        n_fast_observed_calib=obs_fast, n_cat_expected=float(w[:, 2].sum()),
    )
    (HERE / "fbad_calib.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def rates_from_calib(z, cal=None):
    """Per-star (f_infl, f_cat) from the calibration (softmax over good / inflated / catastrophic)."""
    cal = cal or json.loads((HERE / "fbad_calib.json").read_text())
    zs = (z - np.array(cal["z_mean"])) / np.array(cal["z_std"])
    zs = np.where(np.isfinite(zs), zs, 0.0)  # missing metric -> calibration mean
    lg = np.c_[np.zeros(len(zs)), cal["a_infl"] + zs @ np.array(cal["b_infl"]), cal["a_cat"] + zs @ np.array(cal["b_cat"])]
    w = np.exp(lg - logsumexp(lg, axis=1, keepdims=True))
    return w[:, 1], w[:, 2]


if __name__ == "__main__":
    import sys

    prepare() if sys.argv[1:] == ["prepare"] else main()
