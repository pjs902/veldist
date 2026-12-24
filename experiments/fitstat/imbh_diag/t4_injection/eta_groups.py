#!/usr/bin/env python3
"""Doc 24, test B5: HST statistic with the extra speed of faint stars (sigma ~ m^-eta) inside the model.

Stars: F814W < 18.5 everywhere, plus 18.5-19.5 at R < 30". Each magnitude group g of an aperture is compared with the model histogram h
widened by the factors of its own stars, x_g = W_g(eta) h:
  Q(h, d) = sum_g (x_g - y_g)' F_g (x_g - y_g) + 2 g_g' (x_g - y_g),   y_g = W_g(eta_0) h0, F_g and g_g as in linked_terms.
eta_0 is the linear fit of doc 20; its shift d at R < 30" is fitted with a Gaussian prior ETA_SD. At fixed d, Q is quadratic in h, so the
weights are solved at d = 0 (mode etaownB), d is refitted, and the weights are solved again (mode eta2ownB).
Mocks: the noisy A8 stars with true velocities multiplied by (m/m_ref)^-(eta_0 + D_TRUE) before the errors are added.
h0 is still the pooled veldist fit of the all-magnitude mock without this effect (a limit of the test).
Pack "real" (B16): the observed stars; rows sharpened as in the production pack, a flat share STRAY of stray stars in the model.
Usage: run_relinked.sh etacheck   builds the terms of the four packs and tests them with fixed weights
"""
import numpy as np

import asimov
import t4
from equip_scan import ETA_SD, widen
from linked_bins import blur

K = t4.K_HST
E0, E1 = 0.091, -0.059
D_TRUE = -0.05  # eta of the mocks at R < 30" minus the assumed one: one prior sigma
GROUPS = ((-np.inf, 18.5), (18.5, 19.5))
R_CORE = 30.0
PACKS = ("G_imbh_s0", "G_imbh_s1", "G_null_s0", "G_null_s1")
OUT = t4.HERE / "linked_refit"
STRAY = 1e-3  # flat share of stray stars; no star faster than 62 km/s among 5363 at R < 30" (F814W < 19.5) excludes 3e-3


def star_table():
    """Production HST stars, members, magnitude, radius, eta_0 and ln(m / m_ref) <= 0."""
    import build_t3_pack as B
    import measure_equipartition as ME

    st, members = t4.hst_stars()
    ph = np.load(B.PHOT_NPZ)
    rows = np.flatnonzero(B.selection_mask("prod"))
    mag, r = ph["mag814"][rows], np.hypot(st["x"], st["y"])
    mass = ME.mass_model(ph["mag606"][rows], mag, r)[0]
    m_ref = float(mass(ME.REF_MAG))
    lnm = np.nan_to_num(np.log(np.minimum(mass(mag), m_ref) / m_ref))
    return st, members, mag, r, ME.eta_of_r(r, E0, E1), lnm


def factors(eta, lnm, d):
    return np.exp(-np.maximum(eta + d, 0) * lnm)


def mock_obs(pack, r, eta, lnm):
    """Observed velocities (x-East) of a noisy mock, faint stars sped up by eta_0 + D_TRUE at R < 30"."""
    name, seed = pack[2:].split("_s")
    with np.load(t4.vdir(name, int(seed)) / "mock_stars.npz") as s:
        true, noise = s["hst_true"], s["hst_obs"] - s["hst_true"]
    return (true * factors(eta, lnm, np.where(r < R_CORE, D_TRUE, 0.0))[:, None] + noise) * [1, -1]


def real_stars(st):
    """Observed velocities (x-East), matrix that corrects the rows for the slope inside cells, stray share."""
    from veldist.fitstat import sharpen_matrix

    return np.stack([st["pm1"], st["pm2"]], 1) * [1, -1], sharpen_matrix(K), STRAY


def build(pack):
    """Terms per group: F, g, y [ap, ...], and the star indices; cached in linked_refit/eta_terms_<pack>_<g>.npz."""
    from scipy.spatial import cKDTree
    from veldist.veldist2d import precompute_design_matrix_2d, setup_grid_2d

    st, members, mag, r, eta, lnm = star_table()
    mock = pack.startswith("mock_")  # doc 25, R3-6: the observed stars with velocities drawn by mock_refit.py
    real = pack == "real" or mock
    with np.load((t4.PROD_PACK if real else asimov.OUT / "packs" / pack) / "hst_veldist_pm_2dhist.npz") as z:
        xy, w, half = np.stack([z["xbin"], z["ybin"]], 1), np.asarray(z["nstarbin"], float), float(z["vxrange"])
        v = z["PM_lap_h0"].reshape(-1, K * K)
    v = v / v.sum(1, keepdims=True)
    h0 = np.stack([w[j] @ v[j] / w[j].sum() for j in cKDTree(xy).query(xy, 31)[1][:, 1:]])
    core = np.hypot(*xy.T) < R_CORE
    grid, e = setup_grid_2d((0.0, 0.0), (2 * half, 2 * half), (K, K)), np.linspace(-half, half, K + 1)
    obs, sharp, c = real_stars(st) if real else (mock_obs(pack, r, eta, lnm), None, 0.0)
    cov = st["cov"] * np.array([[1, -1], [-1, 1]])
    obs = np.load(OUT / f"{pack}.npz")["fit"] if mock else obs
    out = []
    for g, (lo, hi) in enumerate(GROUPS):
        F, s, y = np.zeros((len(h0), K * K, K * K)), np.zeros_like(h0), np.zeros_like(h0)
        for a, idx in enumerate(members):
            i = idx[(mag[idx] >= lo) & (mag[idx] < hi)]
            i = i[(np.abs(obs[i]) < half).all(1)] if real else i  # a star outside the grid has no row
            if not len(i) or (g and not core[a]):
                continue
            y[a] = widen(h0[a], e, factors(eta[i], lnm[i], 0.0))
            m = precompute_design_matrix_2d(*obs[i].T, cov[i], grid).astype(float)
            m = m if sharp is None else m @ sharp  # negative entries belong to the correction (row_test.py)
            yc = (1 - c) * y[a] + c / K**2
            p0 = m @ yc
            assert sharp is None or p0.min() > 0, ("star with negative probability", a, g, p0.min())
            s[a] = (1 - c) * (len(i) - m.T @ (1 / np.maximum(p0, 1e-12)))
            sg = np.sqrt(np.diagonal(cov[i], axis1=1, axis2=2))
            F[a] = 1e-3 * len(i) * np.eye(K * K)
            for q in np.array_split(np.argsort(sg.sum(1)), min(5, len(i))):
                b = np.kron(blur(e, sg[q, 0].mean()), blur(e, sg[q, 1].mean()))
                b = b if sharp is None else b @ sharp
                assert (b @ yc).min() > 0 or sharp is None, (a, g)
                F[a] += len(q) * (1 - c) ** 2 * (b.T / (b @ yc)) @ b
        np.savez(OUT / f"eta_terms_{pack}_{g}.npz", F=F, g=s, y=y, h0=h0, core=core, e=e)
        out.append((F, s, y))
        print(f"{pack} group {g}: terms built", flush=True)
    return out


class Terms:
    """The cached terms of one pack; maps(a, d) are the widening matrices W_g of aperture a."""

    def __init__(self, pack):
        self.g = [dict(np.load(OUT / f"eta_terms_{pack}_{g}.npz")) for g in range(len(GROUPS))]
        self.e, self.core, self.h0 = self.g[0]["e"], self.g[0]["core"], self.g[0]["h0"]
        _, members, mag, _, self.eta, self.lnm = star_table()
        self.stars = [[i[(mag[i] >= lo) & (mag[i] < hi)] for i in members] for lo, hi in GROUPS]

    def groups(self, a):
        return [g for g in range(len(GROUPS)) if len(self.stars[g][a]) and (self.core[a] or not g)]

    def matrix(self, g, a, d):
        """W_g: widen() as a matrix (same star groups), without its renormalisation inside the grid."""
        from equip_scan import stretch

        i = self.stars[g][a]
        f = np.sort(factors(self.eta[i], self.lnm[i], d if self.core[a] else 0.0))
        return sum(len(p) * np.kron(*[stretch(self.e, p.mean())] * 2) for p in np.array_split(f, min(8, len(f)))) / len(f)

    def solver_terms(self, d):
        """(Lt, g, h0) in the form of linked_terms, for fixed d."""
        n = K * K
        Lt, s = np.zeros((len(self.h0), n, n)), np.zeros_like(self.h0)
        for a, h in enumerate(self.h0):
            A = np.zeros((n, n))
            for g in self.groups(a):
                w, t = self.matrix(g, a, d), self.g[g]
                A += w.T @ t["F"][a] @ w
                s[a] += w.T @ (t["g"][a] + t["F"][a] @ (w @ h - t["y"][a]))
            Lt[a] = np.linalg.cholesky((A + A.T) / 2).T
        return Lt, s, self.h0

    def core_q(self, h, d):
        """Q(h, d) summed over the apertures at R < 30"."""
        q = 0.0
        for a in np.flatnonzero(self.core):
            for g in self.groups(a):
                t = self.g[g]
                x = self.matrix(g, a, d) @ h[a] - t["y"][a]
                q += x @ t["F"][a] @ x + 2 * t["g"][a] @ x
        return q

    def fit_d(self, h):
        """Best d with the prior: (d, Q + prior)."""
        x = np.linspace(-0.15, 0.15, 7)
        y = np.array([self.core_q(h, d) + (d / ETA_SD) ** 2 for d in x])
        i = int(np.clip(np.argmin(y), 1, len(x) - 2))
        a, b, c = np.polyfit(x[i - 1 : i + 2] - x[i], y[i - 1 : i + 2], 2)
        u = float(np.clip(-b / (2 * a), x[0] - x[i], x[-1] - x[i]))
        return float(x[i] + u), float(a * u * u + b * u + c)


def check():
    h = {}
    for t in asimov.PAIR:
        x = np.maximum(np.load(t4.HERE / f"truth/truth_{t}.npz")["h_hst_pm"], 0)
        h[t] = x / x.sum(1, keepdims=True)
    for pack in PACKS:
        build(pack)
        T = Terms(pack)
        a = int(np.flatnonzero(T.core)[0])
        i = T.stars[1][a]
        w = T.matrix(1, a, 0.0) @ T.h0[a]
        assert np.allclose(w / w.sum(), widen(T.h0[a], T.e, factors(T.eta[i], T.lnm[i], 0.0)))
        q = {k: (*T.fit_d(v), T.core_q(v, 0.0), T.core_q(v, D_TRUE)) for k, v in h.items()}
        n = [sum(len(T.stars[g][a]) for a in np.flatnonzero(T.core)) for g in range(2)]
        print(f"{pack}: stars {n}, Delta(IMBH - null) R<30 with d fitted {q['imbh'][1] - q['null'][1]:+.1f}, d = 0 {q['imbh'][2] - q['null'][2]:+.1f}, "
              f"d true {q['imbh'][3] - q['null'][3]:+.1f}; fitted d imbh {q['imbh'][0]:+.3f} null {q['null'][0]:+.3f} (injected {D_TRUE})", flush=True)


def exact(floors=(1e-4, 3e-3)):
    """B4/B5 diagnosis: exact likelihood instead of its quadratic form, HST R < 30", weights fixed (asiownB models), eta shift fitted with the prior.
    Expected (noise-free) for four star samples, and the noisy mocks for F814W < 18.5 and < 19.5. floor: flat fraction added to model and truth."""
    import sys

    from astropy.table import Table
    from equip_scan import stretch
    from veldist.veldist2d import precompute_design_matrix_2d, setup_grid_2d

    st, members, mag, r, eta, lnm = star_table()
    edges = (-np.inf, 18.5, 19.5, 20.0, np.inf)
    ds = np.linspace(-0.15, 0.15, 7)
    cov = st["cov"] * np.array([[1, -1], [-1, 1]])
    for t in asimov.PAIR:
        h = {}
        for d in (OUT / f"resolve/asiownB_A_{t}_prod").iterdir():
            if (d / "hst_h.npy").exists():
                h["imbh" if float(Table.read(d / "NGC5139_output/all_models.ecsv")["m-bh"][0]) > 1e4 else "null"] = np.load(d / "hst_h.npy")
        with np.load(asimov.OUT / f"packs/A_{t}_prod/hst_veldist_pm_2dhist.npz") as z:
            core, half = np.flatnonzero(np.hypot(z["xbin"], z["ybin"]) < R_CORE), float(z["vxrange"])
        e = np.linspace(-half, half, K + 1)
        grid = setup_grid_2d((0.0, 0.0), (2 * half, 2 * half), (K, K))
        truth = np.maximum(np.load(t4.HERE / f"truth/truth_{t}.npz")["h_hst_pm"], 0)
        truth /= truth.sum(1, keepdims=True)
        stars = []
        for seed in (0, 1):
            with np.load(t4.vdir(t, seed) / "mock_stars.npz") as s:
                f = factors(eta, lnm, np.where(r < R_CORE, D_TRUE, 0.0))
                stars.append((s["hst_true"] * f[:, None] + s["hst_obs"] - s["hst_true"]) * [1, -1])
        kl = np.zeros((len(floors), len(edges) - 1, 2, len(ds)))  # floor, group, model, d
        ll = np.zeros((len(floors), 2, 2, 2, len(ds)))  # floor, seed, group, model, d
        for a in core:
            for g in range(len(edges) - 1):
                i = members[a][(mag[members[a]] >= edges[g]) & (mag[members[a]] < edges[g + 1])]
                if not len(i):
                    continue

                def W(d, i=i):
                    f = np.sort(factors(eta[i], lnm[i], d))
                    return sum(len(p) * np.kron(*[stretch(e, p.mean())] * 2) for p in np.array_split(f, min(8, len(f)))) / len(f)

                def mix(x, c):
                    x = np.maximum(x, 0)
                    return (1 - c) * x / x.sum() + c / K**2

                x0 = W(D_TRUE) @ truth[a]
                xs = [[W(d) @ np.maximum(h[m][a], 0) for d in ds] for m in ("imbh", "null")]
                sg = np.sqrt(np.diagonal(cov[i], axis1=1, axis2=2))
                bl = [(len(q), np.kron(blur(e, sg[q, 0].mean()), blur(e, sg[q, 1].mean()))) for q in np.array_split(np.argsort(sg.sum(1)), min(5, len(i)))]
                rows = [precompute_design_matrix_2d(*s[i].T, cov[i], grid).astype(float) for s in stars] if g < 2 else []
                for k, c in enumerate(floors):
                    for j in range(2):
                        for l, x in enumerate(xs[j]):
                            y = mix(x, c)
                            for n, b in bl:
                                p, q = b @ mix(x0, c), b @ y
                                kl[k, g, j, l] += 2 * n * (p @ np.log(p / q) - p.sum() + q.sum())
                            for s, m in enumerate(rows):
                                ll[k, s, g, j, l] -= 2 * np.log(np.maximum(m @ y, 1e-300)).sum()
        pen = (ds / ETA_SD) ** 2
        for k, c in enumerate(floors):
            for g in range(len(edges) - 1):
                q = (kl[k, : g + 1].sum(0) + pen).min(1)
                f = kl[k, : g + 1].sum(0)[:, 2]  # d = -0.05, the injected value
                print(f"exact, truth {t}, floor {c}, F814W < {edges[g + 1]}: expected Delta R<30 eta fixed {f[0] - f[1]:+.1f}, fitted {q[0] - q[1]:+.1f}", flush=True)
            for s in range(2):
                for g in range(2):
                    q = ll[k, s, : g + 1].sum(0) + pen
                    print(f"exact, mock {t}_s{s}, floor {c}, F814W < {edges[g + 1]}: Delta R<30 eta fixed {q[0, 2] - q[1, 2]:+.1f}, fitted {q[0].min() - q[1].min():+.1f}, "
                          f"best d {ds[q[0].argmin()]:+.2f} {ds[q[1].argmin()]:+.2f}", flush=True)
    sys.stdout.flush()


if __name__ == "__main__":
    import sys

    exact() if "exact" in sys.argv[1:] else check()
