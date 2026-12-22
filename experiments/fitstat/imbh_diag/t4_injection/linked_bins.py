#!/usr/bin/env python3
"""Which summary of a veldist HST histogram reproduces the exact star likelihood? No MCMC, no orbit re-solve.

For the four Test 4 mocks, scores the two fixed model histograms (IMBH, null; truth/truth_*.npz) with each statistic and
prints Delta = S(IMBH) - S(null). "exact" is the reference: -2 sum_s log(m_s . h) with the pack's own star rows. The mocks
draw stars uniformly inside cells, which is what the rows assume, so that mock flaw does not enter here.
  diag      production: veldist median and floored error per cell, cells independent
  postcov   (h-d)' C^-1 (h-d), C = Ledoit-Wolf covariance of the veldist 100 stored posterior samples (prior included; shrunk because 100 < 529)
  laplace   existing fitstat.laplace_terms: star curvature sum m m'/p0^2 and score, expanded at the veldist fit
  fisher    same score, but the expected curvature sum_q N_q B' diag(1/(B h0)) B (B = error blur between cells)
  noscore   fisher curvature without the score: treats the veldist fit as unbiased data
  counts    Pearson: binned stars against the blurred model, variances from the blurred veldist fit
  poisson   exact likelihood of the same binned stars, 2 sum(mu - c ln mu) (is the loss binning or the Gaussian form?)
  merge<m>  counts, with tail cells merged outside-in until each expects >= m stars (usual chi2 rule)
  pool<k>   fisher at the star-weighted mean veldist fit of the k nearest apertures, the aperture itself left out
  mix_<ref> fisher at the mean of that orbit model and pool30 (no empty cells: the safeguard for a second pass)
  np_own, np30, np100   no veldist prior anywhere: fisher at the maximum-likelihood histogram (error blur included) of the
            aperture's own stars, or of its 30 / 100 nearest neighbours without it; one star spread evenly keeps cells non-empty
  cpois     poisson with 1% of the stars from a flat background, so empty model cells stay finite (the form used in the A2 refits)
  at_<ref>  fisher, but score and curvature expanded at an orbit model (imbh, null, or their mean) instead of veldist
Usage: linked_bins.py NAME SEED | read
"""
import json
import pickle
import sys

import numpy as np
from scipy.special import ndtr
from scipy.sparse import csr_matrix

import t4

K = t4.K_HST
OUT = t4.HERE / "linked_bins"
STATS = ("exact", "diag", "postcov", "laplace", "fisher", "noscore", "counts", "poisson", "merge1", "merge5", "at_imbh", "at_null", "at_mean", "pool8", "pool30", "mix_imbh", "mix_null", "mix_mean", "np_own", "np30", "np100", "cpois")


def blur(edges, s):
    """P(observed in cell k | uniform in cell j, Gaussian error s), shape (k, j)."""
    w = edges[1] - edges[0]
    g = lambda x: x * ndtr(x / s) + s * np.exp(-0.5 * (x / s) ** 2) / np.sqrt(2 * np.pi)
    d = edges[:, None] - edges[None, :]
    c = (g(d[:, :-1]) - g(d[:, 1:])) / w  # P(observed < edge | cell j)
    return np.diff(c, axis=0)


def ml_hist(c, A, it=300):
    """Prior-free histogram: EM for counts c ~ Poisson(A h); one star spread evenly keeps every cell > 0."""
    h, eff = np.full(A.shape[1], 1 / A.shape[1]), A.sum(0)
    for _ in range(it):
        h = h * (A.T @ (c / np.maximum(A @ h, 1e-300))) / eff
    n = c.sum()
    return (h / h.sum() * n + 1 / len(h)) / (n + 1)


def merge(mu, cen, mn):
    """Group index per cell: cells expecting < mn stars are pooled in order of decreasing speed until each pool has >= mn."""
    v = np.hypot(*(cen - mu @ cen / mu.sum()).T)
    grp = np.arange(len(mu))
    low = np.flatnonzero(mu < mn)
    low = low[np.argsort(-v[low])]
    k = np.floor(np.cumsum(mu[low]) / mn).astype(int)
    k = np.minimum(k, max(int(mu[low].sum() // mn) - 1, 0))
    grp[low] = len(mu) + k
    return np.unique(grp, return_inverse=True)[1]


def samples(ck):
    """Posterior cell masses [draw, cell] in the x-East frame, or None."""
    sol = pickle.loads(ck.read_bytes())["solver"]
    if sol is None:
        return None
    p = np.asarray(sol.samples["intrinsic_pdf"], float).reshape(-1, K, K)[:, :, ::-1]
    return p.reshape(len(p), -1)


def run(name, seed):
    from sklearn.covariance import ledoit_wolf

    d = t4.vdir(name, seed)
    z = np.load(d / "pack/hst_veldist_pm_2dhist.npz")
    M = csr_matrix((z["PM_star_mass"].astype(float), z["PM_star_cell"], z["PM_star_indptr"]), shape=(len(z["PM_star_aperture"]), K * K))
    H = {t: np.maximum(np.load(t4.HERE / f"truth/truth_{t}.npz")["h_hst_pm"], 1e-12) for t in ("imbh", "null")}
    H = {t: h / h.sum(1, keepdims=True) for t, h in H.items()}
    st, members = t4.hst_stars()
    obs = np.load(d / "mock_stars.npz")["hst_obs"] * [1, -1]  # x-West -> x-East
    half = float(z["vxrange"]) / 2
    if half * 2 / K < 5:
        half *= 2  # vxrange stored as a half width
    e = np.linspace(-half, half, K + 1)
    cc = (e[1:] + e[:-1]) / 2
    cen = np.stack(np.meshgrid(cc, cc, indexing="ij"), -1).reshape(-1, 2)
    s = z["PM_2dhist"].sum((1, 2))[:, None]
    D, E = z["PM_2dhist"].reshape(-1, K * K) / s, z["PM_2dhist_sigma"].reshape(-1, K * K) / s
    h0 = z["PM_lap_h0"].reshape(-1, K * K)
    h0 = h0 / h0.sum(1, keepdims=True)
    from scipy.spatial import cKDTree
    xy = np.stack([z["xbin"], z["ybin"]], 1)
    near = cKDTree(xy).query(xy, 101)[1][:, 1:]
    w = np.asarray(z["nstarbin"], float)
    pool = {k: np.stack([w[j[:k]] @ h0[j[:k]] / w[j[:k]].sum() for j in near]) for k in (8, 30)}
    ap = np.asarray(z["PM_star_aperture"])
    from veldist.fitstat import sharpen_matrix
    unsharp = np.linalg.inv(sharpen_matrix(K)) if z["PM_star_sharpened"] else np.eye(K * K)  # mocks are flat inside cells
    order = np.argsort(ap, kind="stable")
    ptr = np.searchsorted(ap[order], np.arange(len(h0) + 1))
    res = {k: np.full((len(h0), 2), np.nan) for k in STATS}
    info = {"half": half, "min_h0": float(h0.min()), "sharpened": bool(z["PM_star_sharpened"]), "n_samples": 0, "bad_layout": 0, "min_row": 0.0}
    cnt, bl = np.zeros((len(h0), K * K)), np.zeros((len(h0), K * K, K * K), np.float32)  # star counts and summed error blur
    for a, idx in enumerate(members):
        sg = np.sqrt(np.diagonal(st["cov"][idx], axis1=1, axis2=2))
        cnt[a] = np.histogram2d(obs[idx, 0], obs[idx, 1], bins=[e, e])[0].ravel()
        for i in np.array_split(np.argsort(sg.sum(1)), min(5, len(idx))) if len(idx) else ():
            bl[a] += len(i) * np.kron(blur(e, sg[i, 0].mean()), blur(e, sg[i, 1].mean()))
    for a, idx in enumerate(members):
        m = M[order[ptr[a]:ptr[a + 1]]].toarray() @ unsharp
        info["min_row"] = min(info["min_row"], float(m.min(initial=0)))
        m = np.maximum(m, 0)
        n = len(m)
        f = d / f"hst_ckpt/bin_{a:04d}.pkl"
        P = samples(f) if f.exists() and n >= 10 else None
        if P is None:
            continue
        assert n == len(idx), (a, n, len(idx))
        info["n_samples"] = len(P)
        info["bad_layout"] += int(np.corrcoef(P.mean(0), h0[a])[0, 1] < 0.99)
        hs = np.stack([H["imbh"][a], H["null"][a]])
        x = hs - h0[a]
        p0 = m @ h0[a]
        g = n - m.T @ (1 / p0)
        Fl = m.T @ (m / p0[:, None] ** 2)
        sg = np.sqrt(np.diagonal(st["cov"][idx], axis1=1, axis2=2))
        q = np.array_split(np.argsort(sg.sum(1)), min(5, n))
        Fe, mean = np.zeros((K * K, K * K)), np.zeros((K * K, K * K))
        for i in q:
            B = np.kron(blur(e, sg[i, 0].mean()), blur(e, sg[i, 1].mean()))
            Fe += len(i) * (B.T / (B @ h0[a])) @ B
            mean += len(i) * B
        c = np.histogram2d(obs[idx, 0], obs[idx, 1], bins=[e, e])[0].ravel()
        mu0 = mean @ h0[a]
        C = ledoit_wolf(P)[0]
        r = hs - D[a]
        quad = lambda v, A: np.einsum("ij,jk,ik->i", v, A, v)
        refs = {}
        res["exact"][a] = -2 * np.log(np.maximum(m @ hs.T, 1e-300)).sum(0)
        res["diag"][a] = ((r / E[a]) ** 2).sum(1)
        res["postcov"][a] = np.einsum("ij,ij->i", r, np.linalg.solve(C, r.T).T)
        res["laplace"][a] = 2 * x @ g + quad(x, Fl)
        res["fisher"][a] = 2 * x @ g + quad(x, Fe)
        res["noscore"][a] = quad(x, Fe)
        mu = hs @ mean.T
        res["counts"][a] = (((c - mu) ** 2) / mu0).sum(1)
        res["poisson"][a] = 2 * (mu - c * np.log(mu)).sum(1)
        muc = (0.99 * hs + 0.01 / K**2) @ mean.T
        res["cpois"][a] = 2 * (muc - c * np.log(muc)).sum(1)
        for mn in (1, 5):
            gr = merge(mu0, cen, mn)
            s0, sc = np.bincount(gr, mu0), np.bincount(gr, c)
            res[f"merge{mn}"][a] = [((sc - np.bincount(gr, u)) ** 2 / s0).sum() for u in mu]
        for lab, j in (("np_own", [a]), ("np30", near[a, :30]), ("np100", near[a])):
            refs[lab] = ml_hist(cnt[j].sum(0), bl[j].sum(0, dtype=float))
        for lab, ref in (*refs.items(), ("at_imbh", hs[0]), ("at_null", hs[1]), ("at_mean", hs.mean(0)), ("pool8", pool[8][a]), ("pool30", pool[30][a]),
                         ("mix_imbh", (hs[0] + pool[30][a]) / 2), ("mix_null", (hs[1] + pool[30][a]) / 2),
                         ("mix_mean", (hs.mean(0) + pool[30][a]) / 2)):
            y, F = hs - ref, np.zeros((K * K, K * K))
            for i in q:
                B = np.kron(blur(e, sg[i, 0].mean()), blur(e, sg[i, 1].mean()))
                F += len(i) * (B.T / (B @ ref)) @ B
            res[lab][a] = 2 * y @ (n - m.T @ (1 / (m @ ref))) + quad(y, F)
    OUT.mkdir(exist_ok=True)
    np.savez(OUT / f"{name}_s{seed}.npz", **res, n=z["nstarbin"], r=np.hypot(z["xbin"], z["ybin"]))
    (OUT / f"{name}_s{seed}.json").write_text(json.dumps(info))
    print(name, seed, info, flush=True)


def read():
    v = [(t, k) for t in ("imbh", "null") for k in (0, 1)]
    Z = {x: np.load(OUT / f"{x[0]}_s{x[1]}.npz") for x in v}
    print(f"{'statistic':9s}" + "".join(f"{t}_s{k:<6d}" for t, k in v) + "   gap  midpoint | per-aperture vs exact: slope corr | Delta by shell <30,30-100,100-300,>300 (imbh_s0; null_s0)")
    for s in STATS:
        dl = {x: Z[x][s][:, 0] - Z[x][s][:, 1] for x in v}
        ex = np.concatenate([Z[x]["exact"][:, 0] - Z[x]["exact"][:, 1] for x in v])
        al = np.concatenate([dl[x] for x in v])
        ok = np.isfinite(ex) & np.isfinite(al)
        t = [np.nansum(dl[x]) for x in v]
        i, n = np.mean(t[:2]), np.mean(t[2:])
        sh = [[round(float(np.nansum(dl[x][(Z[x]["r"] >= lo) & (Z[x]["r"] < hi)])), 1) for lo, hi in ((0, 30), (30, 100), (100, 300), (300, 1e9))] for x in (v[0], v[2])]
        print(f"{s:9s}" + "".join(f"{y:+9.1f} " for y in t) + f"{n - i:8.1f} {(n + i) / 2:+8.1f} | {np.polyfit(ex[ok], al[ok], 1)[0]:.2f} {np.corrcoef(ex[ok], al[ok])[0, 1]:.2f} | {sh[0]} ; {sh[1]}")


if __name__ == "__main__":
    read() if sys.argv[1] == "read" else run(sys.argv[1], int(sys.argv[2]))
