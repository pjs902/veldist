"""GP-surrogate profile likelihood over the three nuisances (rscale, mscale, ml), identical for both dark families.

Replaces "min over hand-picked models per M_BH rung". Objective = total_m2lnL_reg. Noise variance of the GP is fixed to the
measured sigma_mc^2 (replicate groups). Writes data/gp_profile_v5.json.
"""

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
from fast_star_per_model import load_inputs, m2lnp_variants
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.stats import chi2

DATA = Path(__file__).parent / "data"
FAMILY = {"cored": (2.10, 1.0e5), "compact": (1.00, 46782.5)}  # best rscale, M0 of the dark MGE
LO = np.array([2.0, 2.0 / 3.0, 1.9, 2.10])
HI = np.array([4.7, 4.0 / 3.0, 3.2, 2.26])
VARIANTS = ("g26_z0", "g26_zmarg", "g26_bw_cusp", "avdm_z0")
HEAVY = ("g26_zmarg", "g26_bw_cusp")
LOGM = np.linspace(2.0, 4.7, 55)
_G: dict = {}  # worker state, set before fork


# ---------------------------------------------------------------- data
def coords(m: dict, fam: str) -> np.ndarray:
    r_best, m0 = FAMILY[fam]
    s = m["spec"]
    return np.array([np.log10(s["m_bh"]), s["rscale_sbh"] / r_best, s["mscale_sbh"] * m0 / 1e5, s["ml"]])


def spec_of(x: np.ndarray, fam: str) -> dict:
    r_best, m0 = FAMILY[fam]
    return {
        "m_bh": 10 ** x[0],
        "rscale_sbh": x[1] * r_best,
        "mscale_sbh": x[2] * 1e5 / m0,
        "ml": x[3],
        "q": 0.42,
        "p": 0.99,
    }


def select(models: list[dict], fam: str, *, allow_uncertified: bool) -> list[dict]:
    def ok(m: dict) -> bool:
        s = m["spec"]
        base = m["family"] == fam and s["p"] == 0.99 and s["q"] == 0.42 and s["m_bh"] > 0
        if allow_uncertified:
            return base and bool(m["converged"])
        return base and m.get("gap_definition") == "lagrange_dual_v3" and m["kkt_gap_m2lnL"] <= 0.1

    return [m for m in models if ok(m)]


def sigma_mc(models: list[dict], fam: str) -> dict | None:
    groups: dict[str, list[float]] = {}
    for m in models:
        if m["family"] == fam:
            key = json.dumps({k: v for k, v in m["spec"].items() if k not in ("id", "seed")}, sort_keys=True)
            groups.setdefault(key, []).append(m["total_m2lnL_reg"])
    reps = [np.array(v) for v in groups.values() if len(v) > 1]
    if not reps:
        return None
    ss = sum(float(np.sum((v - v.mean()) ** 2)) for v in reps)
    dof = sum(len(v) - 1 for v in reps)
    sd = np.sqrt(ss / dof)
    lo, hi = np.sqrt(ss / chi2.ppf([0.975, 0.025], dof))
    return {"sd": float(sd), "dof": dof, "n_groups": len(reps), "ci95": [float(lo), float(hi)]}


# ---------------------------------------------------------------- GP
def matern52(a: np.ndarray, b: np.ndarray, ls: np.ndarray, sf2: float) -> np.ndarray:
    s = np.sqrt(5.0) * np.sqrt(cdist(a / ls, b / ls, "sqeuclidean"))
    return sf2 * (1.0 + s + s * s / 3.0) * np.exp(-s)


def gls_mean(cf: tuple, y: np.ndarray) -> float:
    one = np.ones_like(y)
    return float(one @ cho_solve(cf, y) / (one @ cho_solve(cf, one)))


def nlml(theta: np.ndarray, x: np.ndarray, y: np.ndarray, noise: float) -> float:
    ls, sf2 = np.exp(theta[:-1]), float(np.exp(theta[-1]))
    k = matern52(x, x, ls, sf2) + (noise + 1e-8 * sf2) * np.eye(len(y))
    try:
        cf = cho_factor(k, lower=True)
    except np.linalg.LinAlgError:
        return 1e25
    r = y - gls_mean(cf, y)
    return float(0.5 * r @ cho_solve(cf, r) + np.sum(np.log(np.diag(cf[0]))))


class GP:
    """Matern-5/2 ARD GP with constant (GLS) mean and fixed noise variance."""

    def __init__(self, x: np.ndarray, y: np.ndarray, noise: float, n_start: int = 12, seed: int = 0) -> None:
        self.x, self.y, self.noise = x, y, noise
        rng = np.random.default_rng(seed)
        bnd = [(np.log(0.1), np.log(20.0))] * x.shape[1] + [(np.log(1.0), np.log(1e6))]
        starts = [np.array([rng.uniform(*b) for b in bnd]) for _ in range(n_start)]
        fits = [minimize(nlml, t0, args=(x, y, noise), method="L-BFGS-B", bounds=bnd) for t0 in starts]
        self.theta = min(fits, key=lambda f: f.fun).x
        self.ls, self.sf2 = np.exp(self.theta[:-1]), float(np.exp(self.theta[-1]))
        k = matern52(x, x, self.ls, self.sf2) + (noise + 1e-8 * self.sf2) * np.eye(len(y))
        self.cf = cho_factor(k, lower=True)
        self.mu = gls_mean(self.cf, y)
        self.alpha = cho_solve(self.cf, y - self.mu)

    def mean(self, xs: np.ndarray) -> np.ndarray:
        return self.mu + matern52(np.atleast_2d(xs), self.x, self.ls, self.sf2) @ self.alpha

    def cov(self, xs: np.ndarray) -> np.ndarray:
        ks = matern52(xs, self.x, self.ls, self.sf2)
        return matern52(xs, xs, self.ls, self.sf2) - ks @ cho_solve(self.cf, ks.T)

    def sd(self, xs: np.ndarray) -> np.ndarray:
        ks = matern52(np.atleast_2d(xs), self.x, self.ls, self.sf2)
        return np.sqrt(np.maximum(self.sf2 - np.sum(ks * cho_solve(self.cf, ks.T).T, axis=1), 0.0))

    def loo_z(self) -> np.ndarray:
        kinv_d = np.diag(cho_solve(self.cf, np.eye(len(self.y))))
        return self.alpha / np.sqrt(kinv_d)


# ---------------------------------------------------------------- profiles
def box_min(fun, starts: list[np.ndarray], maxiter: int) -> tuple[np.ndarray, float]:
    """Minimise fun over the 3 nuisances (unit-scaled box coordinates) from several starts."""
    bnd = [(0.0, 1.0)] * 3
    fits = [
        minimize(fun, u0, method="L-BFGS-B", bounds=bnd, options={"maxiter": maxiter, "eps": 1e-3}) for u0 in starts
    ]
    best = min(fits, key=lambda f: f.fun)
    return best.x, float(best.fun)


def to_x(lm: float, u: np.ndarray) -> np.ndarray:
    return np.concatenate([[lm], LO[1:] + np.asarray(u) * (HI[1:] - LO[1:])])


def to_u(x: np.ndarray) -> np.ndarray:
    return np.clip((x[1:] - LO[1:]) / (HI[1:] - LO[1:]), 0.0, 1.0)


def slice_job(args: tuple) -> dict:
    """Minimise GP mean (+ fast-star term of variant) over the nuisances at one M_BH rung."""
    i, variant, n_starts = args
    gp = _G["gp"]
    lm = LOGM[i]
    fast = (lambda x: 0.0) if variant is None else (lambda x: _G["fast"](x, variant))

    def fun(u: np.ndarray) -> float:
        x = to_x(lm, u)
        return float(gp.mean(x)[0]) + fast(x)

    rng = np.random.default_rng(1000 + i)
    starts = [to_u(_G["x_best"]), *_G["extra_starts"][i]]
    starts += [rng.uniform(size=3) for _ in range(max(n_starts - len(starts), 0))]
    u, val = box_min(fun, starts[:n_starts], 60 if variant is None or variant not in HEAVY else 25)
    x = to_x(lm, u)
    return {"x": x.tolist(), "val": val, "sd": float(gp.sd(x)[0])}


def fast_job(args: tuple) -> float:
    x, variant = args
    return _G["fast"](np.asarray(x), variant)


def pool_map(fn, jobs: list, n_workers: int) -> list:
    with mp.get_context("fork").Pool(n_workers) as p:
        return p.map(fn, jobs, chunksize=1)


def interval(logm: np.ndarray, delta: np.ndarray, t: float) -> dict:
    """Contiguous region around the minimum with delta <= t (linear interpolation at crossings)."""
    i0 = int(np.argmin(delta))
    lo = hi = i0
    while lo > 0 and delta[lo - 1] <= t:
        lo -= 1
    while hi < len(delta) - 1 and delta[hi + 1] <= t:
        hi += 1

    def cross(a: int, b: int) -> float:
        return float(logm[a] + (t - delta[a]) * (logm[b] - logm[a]) / (delta[b] - delta[a]))

    lower = logm[0] if lo == 0 else cross(lo, lo - 1)
    upper = logm[-1] if hi == len(delta) - 1 else cross(hi, hi + 1)
    return {"best_log10_mbh": float(logm[i0]), "lo_log10_mbh": float(lower), "hi_log10_mbh": float(upper),
            "lo_mbh": float(10**lower), "hi_mbh": float(10**upper), "hits_lower_edge": lo == 0, "hits_upper_edge": hi == len(delta) - 1}  # fmt: skip


def candidates(gp: GP, mins: list[dict], n_rand: int, n_keep: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Per rung: all optimiser minimisers + n_keep best-by-GP-mean of n_rand random box points + 5 random others."""
    rng = np.random.default_rng(seed)
    xs, sl = [], []
    for i, lm in enumerate(LOGM):
        r = np.array([to_x(lm, u) for u in rng.uniform(size=(n_rand, 3))])
        order = np.argsort(gp.mean(r))
        pts = [r[order[:n_keep]], r[rng.choice(order[n_keep:], 5, replace=False)], np.array([m[i]["x"] for m in mins])]
        xs.append(np.vstack(pts))
        sl += [i] * len(xs[-1])
    return np.vstack(xs), np.array(sl)


def sample_profile(gp: GP, xc: np.ndarray, sl: np.ndarray, fast: np.ndarray, n_samp: int, seed: int) -> np.ndarray:
    """Per-sample profile (n_samp, n_rungs) of latent GP + fast term on the candidate set."""
    c = gp.cov(xc) + 1e-6 * gp.sf2 * np.eye(len(xc))
    f = np.random.default_rng(seed).multivariate_normal(gp.mean(xc), c, size=n_samp, method="cholesky") + fast
    return np.array([[f[s, sl == i].min() for i in range(len(LOGM))] for s in range(n_samp)])


def summarise(prof_mean: np.ndarray, samp: np.ndarray, thresholds: dict, offset: float) -> dict:
    """Delta-profile bands, minimum location bands, and intervals from the optimiser profile."""
    delta = prof_mean - prof_mean.min()
    ds = samp - samp.min(axis=1, keepdims=True)
    q = {k: np.percentile(ds, p, axis=0) for k, p in (("p16", 16), ("p50", 50), ("p84", 84))}
    loc = LOGM[np.argmin(samp, axis=1)]
    t = thresholds["t"]
    return {
        "abs_min": float(prof_mean.min() + offset), "delta": delta.tolist(), "delta_p16": q["p16"].tolist(),
        "delta_p50": q["p50"].tolist(), "delta_p84": q["p84"].tolist(),
        "argmin_log10_mbh_pcts": np.percentile(loc, [16, 50, 84]).tolist(),
        "abs_min_sample_sd": float(np.std(samp.min(axis=1))),
        "threshold": t, "threshold_source": thresholds["source"],
        "interval_mean": interval(LOGM, delta, t), "interval_p84_band": interval(LOGM, q["p84"], t),
    }  # fmt: skip


# ---------------------------------------------------------------- driver
def fit_family(fam: str, sel: list[dict], noise: float, a: argparse.Namespace, thr: dict) -> dict:
    x = np.array([coords(m, fam) for m in sel])
    y0 = np.array([m["total_m2lnL_reg"] for m in sel])
    y = y0 - y0.min()
    gp = GP(x, y, noise)
    z = gp.loo_z()
    out = {"ids": [m["id"] for m in sel], "n": len(sel), "ls_unit": gp.ls.tolist(), "sf2": gp.sf2, "mean_const": gp.mu,
           "loo": {"mean": float(z.mean()), "sd": float(z.std(ddof=1)), "max_abs": float(np.abs(z).max())}}  # fmt: skip
    xb = x[np.argmin(y)]
    stars, mges = load_inputs()
    _G.update(gp=gp, fam=fam, x_best=xb, extra_starts=[[] for _ in LOGM],
              fast=lambda xx, v: m2lnp_variants(spec_of(xx, fam), fam, stars, mges, only=v)[v])  # fmt: skip
    nw = a.workers
    bulk = pool_map(slice_job, [(i, None, a.starts) for i in range(len(LOGM))], nw)
    for i, b in enumerate(bulk):
        _G["extra_starts"][i] = [to_u(np.array(b["x"]))]
    joint = {v: pool_map(slice_job, [(i, v, a.starts_heavy if v in HEAVY else a.starts) for i in range(len(LOGM))], nw) for v in VARIANTS}  # fmt: skip
    xc, sl = candidates(gp, [bulk, *joint.values()], 400, 20, 7)
    fast = {v: np.array(pool_map(fast_job, [(r, v) for r in xc], nw)) for v in VARIANTS}
    res = {"bulk": None}
    for key, mins, fv in [("bulk", bulk, np.zeros(len(xc))), *[(v, joint[v], fast[v]) for v in VARIANTS]]:
        pm = np.array([m["val"] for m in mins])
        samp = sample_profile(gp, xc, sl, fv, a.samples, 11)
        res[key] = summarise(pm, samp, {"t": thr[key], "source": thr["source"]}, y0.min())
        res[key]["minimisers"] = [
            {"log10_mbh": float(LOGM[i]), "x": m["x"], "gp_sd": m["sd"]} for i, m in enumerate(mins)
        ]
        res[key]["_samp_min"] = samp.min(axis=1)
    out["profiles"] = res
    return out


def thresholds_for(fam: str, spec: dict | None) -> dict:
    keys = ("bulk", *VARIANTS)
    if spec is None:
        return {**dict.fromkeys(keys, 3.84), "source": "wilks_uncalibrated"}
    return {**{k: spec[fam][k] for k in keys}, "source": "mock_calibrated"}


def compare(res: dict) -> dict:
    out = {}
    for k in ("bulk", *VARIANTS):
        a, b = res["cored"]["profiles"][k], res["compact"]["profiles"][k]
        sd = float(np.hypot(a["abs_min_sample_sd"], b["abs_min_sample_sd"]))
        out[k] = {"delta_cored_minus_compact": a["abs_min"] - b["abs_min"], "gp_sd": sd}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=str(DATA / "grid_v4_exact_master_bundle.json"))
    ap.add_argument("--out", default=str(DATA / "gp_profile_v5.json"))
    ap.add_argument("--allow-uncertified", action="store_true")
    ap.add_argument("--thresholds", default=None)
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--starts", type=int, default=16)
    ap.add_argument("--starts-heavy", type=int, default=3)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    t0 = time.time()
    models = json.loads(Path(a.bundle).read_text())["models"]
    thr = json.loads(Path(a.thresholds).read_text()) if a.thresholds else None
    sig = {f: sigma_mc(models, f) for f in FAMILY}
    flag = {}
    for f in FAMILY:
        if sig[f] is None:
            other = next(g for g in FAMILY if g != f)
            sig[f], flag[f] = sig[other], f"sigma_mc borrowed from {other}"
    res = {}
    for fam in FAMILY:
        sel = select(models, fam, allow_uncertified=a.allow_uncertified)
        res[fam] = fit_family(fam, sel, sig[fam]["sd"] ** 2, a, thresholds_for(fam, thr))
        res[fam]["sigma_mc"], res[fam]["sigma_mc_flag"] = sig[fam], flag.get(fam)
    cmp_ = compare(res)
    for fam in res:
        for p in res[fam]["profiles"].values():
            p.pop("_samp_min")
    out = {"status": "TEST_UNCERTIFIED" if a.allow_uncertified else "certified", "log10_mbh_grid": LOGM.tolist(),
           "box_lo": LO.tolist(), "box_hi": HI.tolist(), "families": res, "family_comparison": cmp_,
           "runtime_s": time.time() - t0}  # fmt: skip
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(summary(out))


def summary(o: dict) -> str:
    lines = [f"status {o['status']}  runtime {o['runtime_s']:.0f}s"]
    for fam, r in o["families"].items():
        lines.append(f"{fam}: n={r['n']} sigma_mc={r['sigma_mc']['sd']:.3f} ({r['sigma_mc_flag']}) loo={r['loo']} ls={np.round(r['ls_unit'], 2).tolist()}")  # fmt: skip
        for k, p in r["profiles"].items():
            iv = p["interval_mean"]
            lines.append(f"  {k:12s} abs_min={p['abs_min']:.2f} best={10 ** iv['best_log10_mbh']:.0f} int=[{iv['lo_mbh']:.0f},{iv['hi_mbh']:.0f}] edge={iv['hits_lower_edge']},{iv['hits_upper_edge']} argmin16/50/84={np.round(p['argmin_log10_mbh_pcts'], 2).tolist()}")  # fmt: skip
    lines += [
        f"cmp {k}: {v['delta_cored_minus_compact']:+.2f} +- {v['gp_sd']:.2f}" for k, v in o["family_comparison"].items()
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
