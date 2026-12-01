"""Exact per-star likelihood fit of the orbit weights, without the Gram / Laplace machinery (prototype).

Objective, -2 ln L of the whole fit:
    F(w) = sum_rows (A w - b)^2                                  mass rows + diag-chi2 sets (LVM), as DYNAMITE builds them
         + sum_sets 2 [ -sum_s ln p_s + sum_a (n_a / Ma_a) S_a ]  per-star sets (HST, Gaia, MUSE)
    h = H w (cell masses), S_a = sum of h over aperture a,  p_s = (1 - f) (M h)_s + f S_a m_s / K2
with w >= 0 and sum(w) = total mass (DYNAMITE's row 0, kept as an exact equality). M = each star's error kernel
integrated over the cells (unsharpened, >= 0); f = background fraction (uniform over the grid, scaled by the model's
aperture mass; placeholder for the physical field-star fraction). F is convex in w; the Frank-Wolfe gap
g.w - M_tot min(g) bounds F(w) - min F from above, so convergence is certified, not assumed.

    python direct_exact.py capture CONFIG MODEL_DIR CACHE        one orbit-library read: H per set, quadratic rows
    python direct_exact.py stars   CONFIG CACHE TAG               star rows M of CONFIG's packs -> CACHE/stars_TAG.npz
    python direct_exact.py eval    CACHE TAG W.npz [--f F] [--clip] [--split OUT.npz]   F parts at W's weights
    python direct_exact.py solve   CACHE TAG W0.npz OUT.npz [--f F] [--maxiter N] [--threads T]
W*.npz: any file with w_new (regrid_one result, pass_files output, a previous solve). --clip: p <= 0 -> 0 before the
floor, as hst_split / floor_exact score sharpened rows. --split: hst_split-compatible per-star file (t1_score.py).
"""
import sys

sys.path.insert(0, "/nexus/posix0/MIA-astro-env/nneum/pesmith")

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402
import types  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

LAP_SETS = ("veldist", "hst_pm", "gaia_pm")


def load_config(cfg):
    import grid_env  # noqa: F401
    import dynamite as dyn
    os.chdir(Path(cfg).parent)
    return dyn, dyn.config_reader.Configuration(cfg, reset_logging=True, user_logfile=False,
                                                reset_existing_output=False)


def capture(cfg, mdir, cache):
    dyn, c = load_config(cfg)
    from dynamite import weight_solvers as wsmod
    rows = [i for i, d in enumerate(c.all_models.table["directory"]) if d.rstrip("/") == mdir.rstrip("/")]
    assert len(rows) == 1, mdir
    model = c.all_models.get_model_from_row(rows[0])
    orblib = dyn.orblib.LegacyOrbitLibrary(config=c, mod_dir=model.directory_noml, parset=model.parset)
    assert orblib._orblib_marker_matches_parset()
    ws = wsmod.NNLS(config=c, model=model)
    H, quad = {}, []

    def lap_block(self, kins, obs, orb, prj_mass_i, ap0):
        slabs = wsmod._aperture_major(orb)
        d = H.setdefault(kins.name, {})
        for a in range(orb.shape[1]):
            d[ap0 + a] = sp.csr_matrix(np.asarray(slabs[a]).reshape(orb.shape[0], -1).T)  # (K2, n_orbs)
        return np.zeros(np.shape(obs)), np.ones(np.size(obs)), None

    add0 = wsmod.NormalEquationAccumulator.add

    def add(acc, A_block, b_block):
        quad.append((acc.tag, np.array(A_block, dtype=np.float64), np.array(b_block, dtype=np.float64)))
        return add0(acc, A_block, b_block)

    ws._laplace_pm_block = types.MethodType(lap_block, ws)
    wsmod.NormalEquationAccumulator.add = add
    t0 = time.time()
    with orblib.hold_decompressed():
        gp = ws.construct_gram_and_rhs_blockwise(orblib, rhs_only=True)
    wsmod.NormalEquationAccumulator.add = add0
    print(f"read {(time.time() - t0) / 60:.1f} min", flush=True)
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    kin = c.system.get_unique_triaxial_visible_component().kinematic_data
    meta, ap0 = dict(sets={}, total_mass=float(ws.total_mass), n_orbs=int(orblib.n_orbs)), 0
    row0 = np.asarray(gp.row0_vec, float)
    assert np.allclose(row0, row0[0]), "row 0 is not a plain sum"
    meta["sum_w"] = float(gp.b0 / row0[0])  # row 0: sum(w) / econ0 = b0
    for k in kin:
        n = k.n_spatial_bins
        if k.name in H:
            Hs = sp.vstack([H[k.name][a] for a in range(n)], format="csr")
            del H[k.name]
            sp.save_npz(cache / f"H_{k.name}.npz", Hs, compressed=False)
            meta["sets"][k.name] = dict(ap0=ap0, n_ap=n, K2=Hs.shape[0] // n, nnz=int(Hs.nnz),
                                        Ma=[float(x) for x in ws.projected_masses[ap0:ap0 + n]])
            print(f"{k.name}: H {Hs.shape}, nnz {Hs.nnz:.3e}", flush=True)
            del Hs
        ap0 += n
    A = np.concatenate([q[1] for q in quad])
    b = np.concatenate([q[2] for q in quad])
    tags = np.concatenate([np.full(len(q[2]), q[0]) for q in quad])
    np.savez(cache / "quad.npz", A=A, b=b, tags=tags)
    print(f"quadratic rows {A.shape}, tags {sorted(set(tags))}", flush=True)
    (cache / "meta.json").write_text(json.dumps(meta))


def stars(cfg, cache, tag):
    _, c = load_config(cfg)
    meta = json.loads((Path(cache) / "meta.json").read_text())
    kin = {k.name: k for k in c.system.get_unique_triaxial_visible_component().kinematic_data}
    out = {}
    for name, m in meta["sets"].items():
        k = kin[name]
        lap = k._lap
        ptr, cell, mass, ap = (np.asarray(lap[x]) for x in ("star_indptr", "star_cell", "star_mass", "star_aperture"))
        K2 = m["K2"]
        assert k._lap_cells == K2 and k.n_spatial_bins == m["n_ap"]
        cols = np.repeat(ap.astype(np.int64), np.diff(ptr)) * K2 + cell
        M = sp.csr_matrix((mass.astype(np.float64), cols, ptr), shape=(ap.size, m["n_ap"] * K2))
        out[f"{name}_data"], out[f"{name}_indices"], out[f"{name}_indptr"] = M.data, M.indices, M.indptr
        out[f"{name}_ap"] = ap.astype(np.int32)
        out[f"{name}_sharpened"] = bool(lap.get("star_sharpened", False)) if isinstance(lap, dict) else False
        out[f"{name}_neg"] = int((mass < 0).sum())
        pack = Path(k.input_directory) / k.datafile
        if pack.suffix == ".npz" and "xbin" in np.load(pack).files:  # PM packs carry the aperture centres
            z = np.load(pack)
            assert len(z["xbin"]) == m["n_ap"]
            out[f"{name}_x"], out[f"{name}_y"] = np.asarray(z["xbin"], float), np.asarray(z["ybin"], float)
        print(f"{name}: {ap.size} stars, {mass.size} entries, {out[f'{name}_neg']} negative", flush=True)
    np.savez(Path(cache) / f"stars_{tag}.npz", **out)


class Problem:
    def __init__(self, cache, tag, f, threads=1, clip=False):
        cache = Path(cache)
        self.meta = json.loads((cache / "meta.json").read_text())
        Q = np.load(cache / "quad.npz")
        self.A, self.b, self.tags = Q["A"], Q["b"], Q["tags"]
        S = np.load(cache / f"stars_{tag}.npz")
        self.f, self.clip, self.sets = f, clip, {}
        self.pool = ThreadPoolExecutor(threads) if threads > 1 else None
        self.threads = threads
        for name, m in self.meta["sets"].items():
            Hs = sp.load_npz(cache / f"H_{name}.npz").astype(np.float64)
            M = sp.csr_matrix((S[f"{name}_data"], S[f"{name}_indices"], S[f"{name}_indptr"]),
                              shape=(S[f"{name}_ap"].size, Hs.shape[0]))
            ap = S[f"{name}_ap"]
            n_a = np.bincount(ap, minlength=m["n_ap"]).astype(float)
            chunks = np.linspace(0, Hs.shape[0], threads + 1).astype(int)
            self.sets[name] = dict(
                H=[Hs[chunks[i]:chunks[i + 1]] for i in range(threads)], cuts=chunks, M=M, MT=M.T.tocsr(),
                ap=ap, n_a=n_a, Ma=np.asarray(m["Ma"]), K2=m["K2"], n_ap=m["n_ap"],
                mk=np.asarray(M.sum(axis=1)).ravel() / m["K2"],
                x=S[f"{name}_x"] if f"{name}_x" in S.files else None,
                y=S[f"{name}_y"] if f"{name}_y" in S.files else None)
            del Hs

    def _map(self, fn, items):
        return list(self.pool.map(fn, items)) if self.pool else [fn(x) for x in items]

    def set_terms(self, name, w, grad=True):
        s = self.sets[name]
        h = np.concatenate(self._map(lambda Hc: Hc @ w, s["H"]))
        Sa = h.reshape(s["n_ap"], s["K2"]).sum(1)
        p = s["M"] @ h
        if self.clip:
            p = np.maximum(p, 0.0)
        pm = (1 - self.f) * p + self.f * Sa[s["ap"]] * s["mk"]
        E = 2.0 * (-np.log(pm).sum() + (s["n_a"] / s["Ma"] * Sa).sum())
        out = dict(E=E, h=h, p=p, pm=pm, Sa=Sa)
        if grad:
            inv = 1.0 / pm
            gh = -2.0 * (1 - self.f) * (s["MT"] @ inv)
            per_ap = 2.0 * (s["n_a"] / s["Ma"] - self.f * np.bincount(s["ap"], s["mk"] * inv, minlength=s["n_ap"]))
            gh += np.repeat(per_ap, s["K2"])
            parts = self._map(lambda i: s["H"][i].T @ gh[s["cuts"][i]:s["cuts"][i + 1]], range(self.threads))
            out["g"] = np.sum(parts, axis=0)
        return out

    def value_grad(self, w, grad=True):
        r = self.A @ w - self.b
        parts = {t: float((r[self.tags == t] ** 2).sum()) for t in np.unique(self.tags)}
        F, g = float(r @ r), (2.0 * (self.A.T @ r) if grad else None)
        for name in self.sets:
            t = self.set_terms(name, w, grad)
            parts[name] = t["E"]
            F += t["E"]
            if grad:
                g += t["g"]
        return F, g, parts

    def diag_hessian(self, w):
        d = 2.0 * np.einsum("ij,ij->j", self.A, self.A)
        for name, s in self.sets.items():
            t = self.set_terms(name, w, grad=False)
            q = (s["M"].multiply(s["M"])).T @ (1.0 / t["pm"] ** 2) * 2.0 * (1 - self.f) ** 2
            for i, Hc in enumerate(s["H"]):
                d += (Hc.multiply(Hc)).T @ q[s["cuts"][i]:s["cuts"][i + 1]]
        return d

    def split_file(self, w, path):
        """hst_split-compatible per-star file at w (floor-free log p; t1_score.py / floor_exact.py apply the floor)."""
        out = {}
        for name, s in self.sets.items():
            t = self.set_terms(name, w, grad=False)
            ok = t["p"] > 0
            out.update({f"{name}_star_ap": s["ap"], f"{name}_star_logp": np.where(ok, np.log(np.where(ok, t["p"], 1)), np.nan).astype(np.float32),
                        f"{name}_star_m": (s["mk"] * s["K2"]).astype(np.float32), f"{name}_K2": s["K2"],
                        f"{name}_capt": t["Sa"] / s["Ma"], f"{name}_Ma": s["Ma"], f"{name}_lap": np.zeros(s["n_ap"])})
            if s["x"] is not None:
                out[f"{name}_x"], out[f"{name}_y"] = s["x"], s["y"]
        np.savez(path, **out)


def fw_gap(g, w, total):
    return float(g @ w - total * g.min())


def kkt(g, w):
    """KKT of min F, w >= 0, sum(w) = T: nu = mass-weighted mean gradient; on the support |g - nu| should vanish,
    off it g - nu >= 0. Returned in units of F per unit (sum(w) = T) relative weight change."""
    nu = float(g @ w / w.sum())
    on = w > 0
    return dict(nu=nu, supp=int(on.sum()), rms_on=float(np.sqrt(np.average((g[on] - nu) ** 2, weights=w[on]))),
                min_off=float((g[~on] - nu).min()) if (~on).any() else 0.0)


def solve(P, w0, maxiter, out):
    """min F(w) over w >= 0, sum(w) = T, via w = T u / sum(u), u >= 0 (L-BFGS-B on u). The map is a submersion onto
    the feasible set, so a stationary point in u is a KKT point of the convex problem: a global minimum."""
    T = P.meta["sum_w"]
    n = w0.size
    w = np.maximum(w0, 0.0) * (T / w0.sum())
    t0 = time.time()
    F0, g, parts0 = P.value_grad(w)
    print(f"start: F {F0:.3f}  kkt {kkt(g, w)}  ({time.time() - t0:.1f} s/eval)  {parts0}", flush=True)
    s = 1.0 / np.sqrt(np.maximum(P.diag_hessian(w), 1e-300))
    s = np.minimum(s, 10.0 * T / n * 1e3)  # orbits no star or mass row sees: bounded scale
    cnt, t1 = [0], time.time()

    def fun(x):
        u = x * s
        su = u.sum()
        ww = T * u / su
        F, gw, _ = P.value_grad(ww)
        gu = (T / su) * (gw - float(gw @ ww) / T)
        cnt[0] += 1
        if cnt[0] % 50 == 0:
            print(f"  eval {cnt[0]}: F {F:.3f} (start {F0:.3f}), zero orbits {int((u <= 0).sum())}, "
                  f"{(time.time() - t1) / 60:.1f} min", flush=True)
        return F, gu * s

    # L-BFGS-B can stop on "relative reduction" far from the optimum here (ill-conditioned): restart with fresh
    # memory until a restart gains < 1 or the iteration budget is spent
    x, used, Fprev, runs = w / s, 0, np.inf, []
    while used < maxiter:
        r = minimize(fun, x, jac=True, method="L-BFGS-B", bounds=[(0, None)] * n,
                     options=dict(maxiter=maxiter - used, maxcor=30, ftol=1e-15, gtol=1e-10, maxfun=2 * maxiter))
        x, used = r.x, used + int(r.nit)
        runs.append(dict(nit=int(r.nit), F=float(r.fun), msg=str(r.message)))
        print(f"  restart {len(runs)}: {runs[-1]}", flush=True)
        if Fprev - r.fun < 1.0 or int(r.nit) == 0:
            break
        Fprev = r.fun
    u = x * s
    w = T * u / u.sum()
    F, g, parts = P.value_grad(w)
    info = dict(nit=used, runs=runs, minutes=(time.time() - t1) / 60, kkt=kkt(g, w))
    print(f"final: F {F:.3f} (start {F0:.3f}, gain {F0 - F:.3f}); {json.dumps(info)}; {parts}", flush=True)
    np.savez(out, w_new=w, F=F, parts=json.dumps(parts), info=json.dumps(info), F0=F0, parts0=json.dumps(parts0))
    return w


def report_rss():
    import resource
    print(f"peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.1f} GB", flush=True)


if __name__ == "__main__":
    import atexit
    atexit.register(report_rss)
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("args", nargs="+")
    ap.add_argument("--f", type=float, default=1e-3)
    ap.add_argument("--clip", action="store_true")
    ap.add_argument("--split")
    ap.add_argument("--maxiter", type=int, default=3000)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--fdcheck", action="store_true", help="eval: finite-difference check of the gradient")
    a = ap.parse_args()
    if a.cmd == "capture":
        capture(*a.args)
    elif a.cmd == "stars":
        stars(*a.args)
    else:
        P = Problem(a.args[0], a.args[1], a.f, a.threads, a.clip)
        w = np.asarray(np.load(a.args[2])["w_new"], float)
        if a.cmd == "eval":
            t0 = time.time()
            F, g, parts = P.value_grad(w)
            print(f"F {F:.3f}  kkt {kkt(g, w)}  FW gap {fw_gap(g, w, P.meta['sum_w']):.3f}  sum(w)/total {w.sum() / P.meta['sum_w']:.9f}"
                  f"  ({time.time() - t0:.1f} s)\n{json.dumps(parts, indent=1)}", flush=True)
            if a.fdcheck:  # directional derivative along a feasible direction vs central differences
                rng = np.random.default_rng(0)
                d = rng.standard_normal(w.size) * w
                d -= d.sum() / w.size
                eps = 1e-4
                Fp, Fm = P.value_grad(w + eps * d, False)[0], P.value_grad(w - eps * d, False)[0]
                fd, an = (Fp - Fm) / (2 * eps), float(g @ d)
                print(f"fdcheck: analytic {an:.6e} numeric {fd:.6e} rel {abs(an - fd) / abs(fd):.2e}", flush=True)
                assert abs(an - fd) < 1e-4 * abs(fd) + 1e-3
            if a.split:
                P.split_file(w, a.split)
        elif a.cmd == "solve":
            w = solve(P, w, a.maxiter, a.args[3])
            if a.split:
                P.split_file(w, a.split)
