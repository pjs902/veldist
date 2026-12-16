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
    python direct_exact.py capture CONFIG MODEL_DIR CACHE --quad-tag TAG   quadratic rows only -> CACHE/quad_TAG.npz
           (Upsilon data stretch: CONFIG's packs stretched, same library; H is unchanged, the LVM GH rows are not)
    python direct_exact.py stars   CONFIG CACHE TAG               star rows M of CONFIG's packs -> CACHE/stars_TAG.npz
    python direct_exact.py fallback LIST.npz TAG CACHE [CACHE ...]  sharpened rows: stars with p <= 0 at uniform weights
           in ANY of the libraries (pass --fallback LIST.npz [--fallback-rows us] to every eval/solve compared)
    python direct_exact.py eval    CACHE TAG W.npz [--f F] [--clip] [--split OUT.npz]   F parts at W's weights
    python direct_exact.py solve   CACHE TAG W0.npz OUT.npz [--f F] [--maxiter N] [--threads T] [--quad TAG]
Stretched packs (ml_stretch_pack.py) carry a per-set 'jacobian'; stars stores it, and solve/eval report
F + jacobian as F_cmp, the value comparable across Upsilon on one library.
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
GAUGE = 1e2  # curvature of the gauge term along sum(u) (F units at sum(u) = 2T: GAUGE / 2)


def load_config(cfg):
    import grid_env  # noqa: F401
    import dynamite as dyn
    os.chdir(Path(cfg).parent)
    return dyn, dyn.config_reader.Configuration(cfg, reset_logging=True, user_logfile=False,
                                                reset_existing_output=False)


def capture(cfg, mdir, cache, quad_tag=None):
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
    if quad_tag:  # quadratic rows of a stretched config on the cached library: H must not change
        old = json.loads((cache / "meta.json").read_text())
        assert old["n_orbs"] == int(orblib.n_orbs) and np.isclose(old["sum_w"], float(gp.b0 / np.asarray(gp.row0_vec, float)[0])), "not the cached library"
        A = np.concatenate([q[1] for q in quad])
        assert A.shape[1] == old["n_orbs"]
        np.savez(cache / f"quad_{quad_tag}.npz", A=A, b=np.concatenate([q[2] for q in quad]),
                 tags=np.concatenate([np.full(len(q[2]), q[0]) for q in quad]))
        print(f"quad_{quad_tag}: rows {A.shape}", flush=True)
        return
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
        elif "xbin" in getattr(getattr(k, "data", None), "colnames", []):  # LOS sets: the ECSV table
            assert len(k.data) == m["n_ap"]
            out[f"{name}_x"], out[f"{name}_y"] = np.asarray(k.data["xbin"], float), np.asarray(k.data["ybin"], float)
        out[f"{name}_jacobian"], out[f"{name}_stretch"] = 0.0, 1.0
        for f in (getattr(k, "star_file", None), k.datafile, Path(k.datafile).stem + "_stars.npz"):
            p = Path(k.input_directory) / str(f)
            if f and p.suffix == ".npz" and p.exists():
                z = np.load(p)
                if "jacobian" in z.files:
                    out[f"{name}_jacobian"], out[f"{name}_stretch"] = float(z["jacobian"]), float(z["stretch"])
                    break
        print(f"{name}: {ap.size} stars, {mass.size} entries, {out[f'{name}_neg']} negative, "
              f"stretch {out[f'{name}_stretch']:.6f} jacobian {out[f'{name}_jacobian']:.1f}", flush=True)
    np.savez(Path(cache) / f"stars_{tag}.npz", **out)


class Problem:
    def __init__(self, cache, tag, f, threads=1, clip=False, quad=None, fallback=None, fallback_rows=None, eq_tag=None):
        cache = Path(cache)
        self.meta = json.loads((cache / "meta.json").read_text())
        Q = np.load(cache / (f"quad_{quad}.npz" if quad else "quad.npz"))
        self.A, self.b, self.tags = Q["A"], Q["b"], Q["tags"]
        self.C = self.d = None
        if eq_tag:  # rows tagged eq_tag* become exact equalities C w = d (unit-norm rows) and leave F (barrier_eq)
            m = np.char.startswith(self.tags.astype(str), eq_tag)
            nr = np.linalg.norm(self.A[m], axis=1)
            self.C, self.d = np.ascontiguousarray(self.A[m] / nr[:, None]), self.b[m] / nr
            self.A, self.b, self.tags = np.ascontiguousarray(self.A[~m]), self.b[~m], self.tags[~m]
            print(f"equality rows ({eq_tag}): {int(m.sum())}, raw norms {nr.min():.2e}..{nr.max():.2e}", flush=True)
        S = np.load(cache / f"stars_{tag}.npz")
        st = {float(S[k]) for k in S.files if k.endswith("_stretch")}
        assert len(st) <= 1, f"sets stretched differently: {st}"
        self.stretch = st.pop() if st else 1.0
        self.jac = float(sum(float(S[k]) for k in S.files if k.endswith("_jacobian")))
        print(f"stretch {self.stretch:.6f}, jacobian {self.jac:.1f}, quad {quad or 'native'}", flush=True)
        self.f, self.clip, self.sets = f, clip, {}
        self.pool = ThreadPoolExecutor(threads) if threads > 1 else None
        self.threads = threads
        for name, m in self.meta["sets"].items():
            Hs = sp.load_npz(cache / f"H_{name}.npz").astype(np.float64)
            M = sp.csr_matrix((S[f"{name}_data"], S[f"{name}_indices"], S[f"{name}_indptr"]),
                              shape=(S[f"{name}_ap"].size, Hs.shape[0]))
            ap = S[f"{name}_ap"]
            # cells no star's kernel touches enter only through the aperture mass S_a: sum them into one tail
            # row per aperture (exact: E and its gradient are unchanged)
            K2, n_ap, nc = m["K2"], m["n_ap"], Hs.shape[0]
            used = np.bincount(M.indices, minlength=nc) > 0
            n_used = int(used.sum())
            new = np.empty(nc, np.int64)
            new[used] = np.arange(n_used)
            new[~used] = n_used + np.arange(nc)[~used] // K2
            R = sp.csr_matrix((np.ones(nc), (new, np.arange(nc))), shape=(n_used + n_ap, nc))
            nnz0 = Hs.nnz
            Hs = (R @ Hs).tocsr()
            ap_row = np.concatenate([np.arange(nc)[used] // K2, np.arange(n_ap)])
            M = sp.csr_matrix(M[:, used])
            print(f"{name}: {n_used}/{nc} cells touched by stars; H nnz {nnz0:.3e} -> {Hs.nnz:.3e}", flush=True)
            if (M.data < 0).any():
                # sharpened rows: stars listed in the fallback file (p_s <= 0 at uniform weights in ANY library of
                # the comparison: fallback_list) get their unsharpened row (stars_<fallback_rows>, same stars) or,
                # without one, the positive part of their row rescaled to the row's sum. The list must be the same
                # for every library compared, or the libraries are scored on different data.
                if fallback is None:
                    raise ValueError("sharpened rows need --fallback LIST.npz (direct_exact.py fallback ...)")
                FB = np.load(fallback)
                bad = FB[f"{name}_stars"] if f"{name}_stars" in FB.files else np.zeros(0, int)
                assert int(FB[f"{name}_n"]) == M.shape[0], (name, int(FB[f"{name}_n"]), M.shape[0])
                if bad.size:
                    M = M.tolil()
                    if fallback_rows:
                        U = np.load(cache / f"stars_{fallback_rows}.npz")
                        assert np.array_equal(U[f"{name}_ap"], S[f"{name}_ap"]), "fallback rows: other stars"
                        Mu = sp.csr_matrix((U[f"{name}_data"], U[f"{name}_indices"], U[f"{name}_indptr"]),
                                           shape=(U[f"{name}_ap"].size, nc))[:, used]
                        assert (Mu.data >= 0).all()
                        lost = np.asarray(Mu[bad].sum(axis=1)).ravel()
                        full = np.asarray(sp.csr_matrix((U[f"{name}_data"], U[f"{name}_indices"], U[f"{name}_indptr"]),
                                          shape=(U[f"{name}_ap"].size, nc))[bad].sum(axis=1)).ravel()
                        print(f"{name}: fallback rows keep {np.min(lost / np.maximum(full, 1e-300)):.6f} (min) of their mass on used cells", flush=True)
                        for i in bad:
                            M[i] = Mu[i]
                    else:
                        for i in bad:
                            r = np.asarray(M[i].toarray()).ravel()
                            pos = np.clip(r, 0, None)
                            M[i] = pos * (max(r.sum(), 1e-3 * pos.sum()) / pos.sum())
                    M = M.tocsr()
                print(f"{name}: sharpened rows, {bad.size} fallback stars ({'rows ' + fallback_rows if fallback_rows else 'positive part'})", flush=True)
                self.n_fallback = getattr(self, "n_fallback", 0) + int(bad.size)
            n_a = np.bincount(ap, minlength=m["n_ap"]).astype(float)
            chunks = np.linspace(0, Hs.shape[0], threads + 1).astype(int)
            self.sets[name] = dict(
                H=[Hs[chunks[i]:chunks[i + 1]] for i in range(threads)], cuts=chunks, M=M, MT=M.T.tocsr(),
                ap=ap, n_a=n_a, Ma=np.asarray(m["Ma"]), K2=m["K2"], n_ap=m["n_ap"], ap_row=ap_row, n_used=n_used,
                mk=np.asarray(M.sum(axis=1)).ravel() / m["K2"], sharpened=bool(S[f"{name}_neg"] > 0),
                x=S[f"{name}_x"] if f"{name}_x" in S.files else None,
                y=S[f"{name}_y"] if f"{name}_y" in S.files else None)
            del Hs

    def sub(self, S):
        """The same problem over orbits S only (columns of H and A); M and the per-set constants are shared."""
        import copy
        Q = copy.copy(self)
        Q.A = np.ascontiguousarray(self.A[:, S])
        Q.sets = {}
        for name, s in self.sets.items():
            Q.sets[name] = dict(s, H=self._map(lambda Hc: Hc[:, S].tocsr(), s["H"]))
        return Q

    def _map(self, fn, items):
        return list(self.pool.map(fn, items)) if self.pool else [fn(x) for x in items]

    def set_terms(self, name, w, grad=True):
        s = self.sets[name]
        h = np.concatenate(self._map(lambda Hc: Hc @ w, s["H"]))
        Sa = np.bincount(s["ap_row"], h, minlength=s["n_ap"])
        p = s["M"] @ h[:s["n_used"]]
        if self.clip:
            p = np.maximum(p, 0.0)
        pm = (1 - self.f) * p + self.f * Sa[s["ap"]] * s["mk"]
        if (pm <= 0).any():  # outside the domain (sharpened rows): F = +inf, the solvers' line searches step back
            return dict(E=np.inf, h=h, p=p, pm=pm, Sa=Sa, g=np.zeros(sum(Hc.shape[1] for Hc in s["H"][:1])))
        E = 2.0 * (-np.log(pm).sum() + (s["n_a"] / s["Ma"] * Sa).sum())
        s["pm_last"] = pm  # hess_vec expands about the last evaluated point
        out = dict(E=E, h=h, p=p, pm=pm, Sa=Sa)
        if grad:
            inv = 1.0 / pm
            gh = np.zeros(h.size)
            gh[:s["n_used"]] = -2.0 * (1 - self.f) * (s["MT"] @ inv)
            per_ap = 2.0 * (s["n_a"] / s["Ma"] - self.f * np.bincount(s["ap"], s["mk"] * inv, minlength=s["n_ap"]))
            gh += per_ap[s["ap_row"]]
            parts = self._map(lambda i: s["H"][i].T @ gh[s["cuts"][i]:s["cuts"][i + 1]], range(self.threads))
            out["g"] = np.sum(parts, axis=0)
        return out

    def value_grad(self, w, grad=True, parts=True):
        r = self.A @ w - self.b
        parts = {t: float((r[self.tags == t] ** 2).sum()) for t in np.unique(self.tags)} if parts else {}
        F, g = float(r @ r), (2.0 * (self.A.T @ r) if grad else None)
        for name in self.sets:
            t = self.set_terms(name, w, grad)
            parts[name] = t["E"]
            F += t["E"]
            if grad:
                g += t["g"]
        return F, g, parts

    def hess_vec(self, v):
        """Exact Hessian of F times v, about the point of the last value_grad (F is quadratic in A w and a sum of
        -2 ln p_s with p linear in w: H v = 2 A'A v + sum_s 2 a_s (a_s . v) / p_s^2)."""
        out = 2.0 * (self.A.T @ (self.A @ v))
        for s in self.sets.values():
            dh = np.concatenate(self._map(lambda Hc: Hc @ v, s["H"]))
            dSa = np.bincount(s["ap_row"], dh, minlength=s["n_ap"])
            dpm = (1 - self.f) * (s["M"] @ dh[:s["n_used"]]) + self.f * dSa[s["ap"]] * s["mk"]
            r = dpm / s["pm_last"] ** 2
            gh = np.zeros(dh.size)
            gh[:s["n_used"]] = 2.0 * (1 - self.f) * (s["MT"] @ r)
            gh += 2.0 * self.f * np.bincount(s["ap"], s["mk"] * r, minlength=s["n_ap"])[s["ap_row"]]
            parts = self._map(lambda i: s["H"][i].T @ gh[s["cuts"][i]:s["cuts"][i + 1]], range(self.threads))
            out += np.sum(parts, axis=0)
        return out

    def repair(self, w, log, rounds=30):
        """Feasible point near w for sharpened rows: for every star with pm_s <= 0, add to the orbit with the largest
        positive (M H)_sj enough mass to lift pm_s above 0 (twice the deficit), renormalise to sum(w) (pm is
        homogeneous of degree 1 in w, so the sign survives), repeat. Keeps the warm start, unlike mixing in uniform."""
        T = w.sum()
        for it in range(rounds):
            add, nbad = np.zeros_like(w), 0
            for name, s in self.sets.items():
                t = self.set_terms(name, w, grad=False)
                bad = np.flatnonzero(t["pm"] <= 0)
                if not bad.size:
                    continue
                nbad += bad.size
                Mb = s["M"][bad]
                C = np.zeros((bad.size, w.size))
                for i, Hc in enumerate(s["H"]):
                    a, b = s["cuts"][i], min(s["cuts"][i + 1], s["n_used"])
                    if a < b:
                        C += (Mb[:, a:b] @ Hc[:b - a]).toarray() if sp.issparse(Mb) else Mb[:, a:b] @ Hc[:b - a]
                j = C.argmax(axis=1)
                c = C[np.arange(bad.size), j]
                ok = c > 0
                d = 2.0 * (-t["pm"][bad][ok] + 1e-300) / ((1 - self.f) * c[ok]) + 1e-9 * T / w.size
                np.maximum.at(add, j[ok], d)
                if (~ok).any():
                    log(f"    repair: {name}: {(~ok).sum()} stars with no orbit giving p > 0")
            if nbad == 0:
                log(f"    repair: feasible after {it} rounds")
                return w
            w = (w + add) * (T / (w + add).sum())
            log(f"    repair round {it + 1}: {nbad} stars with pm <= 0, added mass {add.sum() / T:.2e} of total")
        return w

    def diag_hessian(self, w):
        d = 2.0 * np.einsum("ij,ij->j", self.A, self.A)
        for name, s in self.sets.items():
            t = self.set_terms(name, w, grad=False)
            q = np.zeros(sum(Hc.shape[0] for Hc in s["H"]))
            q[:s["n_used"]] = (s["M"].multiply(s["M"])).T @ (1.0 / t["pm"] ** 2) * 2.0 * (1 - self.f) ** 2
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


def fallback_list(out, tag, caches):
    """Stars with p_s <= 0 at uniform weights in any of the caches' libraries (sharpened rows), per set; the same
    star sets in every cache (asserted). Saves {set}_stars, {set}_n, plus per-star aperture and aperture x/y."""
    res, info = {}, {}
    for c in caches:
        c, t = c.split(":") if ":" in c else (c, tag)  # CACHE:TAG for a different star-row tag (stretched rows)
        S = np.load(Path(c) / f"stars_{t}.npz")
        meta = json.loads((Path(c) / "meta.json").read_text())
        for name, m in meta["sets"].items():
            M = sp.csr_matrix((S[f"{name}_data"], S[f"{name}_indices"], S[f"{name}_indptr"]))
            if not (M.data < 0).any():
                continue
            Hs = sp.load_npz(Path(c) / f"H_{name}.npz")
            hu = Hs @ np.full(Hs.shape[1], 1.0 / Hs.shape[1])
            M = sp.csr_matrix(M, shape=(M.shape[0], Hs.shape[0]))
            bad = set(np.flatnonzero(M @ hu <= 0).tolist())
            ap = S[f"{name}_ap"]
            if name in info:
                assert info[name]["n"] == ap.size and np.array_equal(info[name]["ap"], ap), f"{name}: other stars in {c}"
            info.setdefault(name, dict(n=ap.size, ap=ap, x=S[f"{name}_x"] if f"{name}_x" in S.files else None,
                                       y=S[f"{name}_y"] if f"{name}_y" in S.files else None))
            print(f"{c}: {name}: {len(bad)} stars p <= 0 at uniform weights", flush=True)
            res[name] = res.get(name, set()) | bad
            del Hs
    out_d = {}
    for name, i in info.items():
        b = np.array(sorted(res[name]), dtype=np.int64)
        out_d[f"{name}_stars"], out_d[f"{name}_n"], out_d[f"{name}_ap"] = b, i["n"], i["ap"][b]
        if i["x"] is not None:
            r = np.hypot(i["x"], i["y"])[i["ap"][b]]
            out_d[f"{name}_R"] = r
            print(f"union {name}: {b.size} stars, {np.unique(i['ap'][b]).size} apertures, aperture R quantiles "
                  f"{np.round(np.quantile(r, [0, .25, .5, .75, 1]), 1) if b.size else '-'}", flush=True)
    np.savez(out, **out_d)


def fw_gap(g, w, total):
    return float(g @ w - total * g.min())


def kkt(g, w):
    """KKT of min F, w >= 0, sum(w) = T: nu = mass-weighted mean gradient; on the support |g - nu| should vanish,
    off it g - nu >= 0. Returned in units of F per unit (sum(w) = T) relative weight change."""
    nu = float(g @ w / w.sum())
    on = w > 0
    return dict(nu=nu, supp=int(on.sum()), rms_on=float(np.sqrt(np.average((g[on] - nu) ** 2, weights=w[on]))),
                min_off=float((g[~on] - nu).min()) if (~on).any() else 0.0)


def lbfgs(P, w, T, maxiter, chunk, tol, log):
    """min F(w), w >= 0, sum(w) = T on problem P, by L-BFGS-B on w = T u / sum(u) with a gauge term. Runs in chunks of
    `chunk` iterations, each with a fresh preconditioner (diagonal Hessian at the current point); stops when a chunk
    gains < tol or after maxiter iterations."""
    n, used, runs = w.size, 0, []
    F = P.value_grad(w, grad=False, parts=False)[0]
    while used < maxiter:
        s = 1.0 / np.sqrt(np.maximum(P.diag_hessian(w), 1e-300))
        s = np.minimum(s, 10.0 * T / n * 1e3)  # orbits no star or mass row sees: bounded scale

        def fun(x):
            u = x * s
            su = u.sum()
            ww = T * u / su
            Fx, gw, _ = P.value_grad(ww, parts=False)
            gu = (T / su) * (gw - float(gw @ ww) / T) + GAUGE / T ** 2 * (su - T)
            return Fx + 0.5 * GAUGE / T ** 2 * (su - T) ** 2, gu * s

        r = minimize(fun, w / s, jac=True, method="L-BFGS-B", bounds=[(0, None)] * n,
                     options=dict(maxiter=min(chunk, maxiter - used), maxcor=30, ftol=1e-15, gtol=1e-12,
                                  maxfun=3 * chunk))
        used += int(r.nit)
        u = r.x * s
        w = T * u / u.sum()
        Fn = P.value_grad(w, grad=False, parts=False)[0]
        runs.append(dict(nit=int(r.nit), F=Fn, gain=F - Fn))
        log(f"    chunk {len(runs)}: {int(r.nit)} it, F {Fn:.3f}, gain {F - Fn:.3f}, support {int((w > 0).sum())}")
        done = F - Fn < tol or int(r.nit) == 0
        F = Fn
        if done:
            break
    return w, F, used, runs


def proj_simplex(y, T):
    """Euclidean projection onto {w >= 0, sum(w) = T}."""
    u = np.sort(y)[::-1]
    css = np.cumsum(u) - T
    k = np.nonzero(u - css / np.arange(1, y.size + 1) > 0)[0][-1]
    return np.maximum(y - css[k] / (k + 1), 0.0)


def newton(P, w, T, tol, log, max_newton=40, max_cg=150):
    """Projected Newton-CG for min F, w >= 0, sum(w) = T. Free set: positive weights plus zeros whose reduced
    gradient is negative. Direction: preconditioned projected CG on H_FF d = -(g_F - nu), sum(d) = 0 (diagonal
    preconditioner D, projection in the D^-1 metric). Step: Armijo along the projection of w + a d onto the feasible
    set. Certificate: the Newton decrement lam2 = d' H d estimates 2 (F - F*) near the optimum (F is a sum of
    -2 ln(linear) and a quadratic). Stops when lam2 / 2 < tol."""
    D = np.maximum(P.diag_hessian(w), 1e-300)  # preconditioner, once per call (squaring H is costly)
    F, g, _ = P.value_grad(w, parts=False)  # also sets pm_last for hess_vec
    hist = []
    for it in range(max_newton):
        nu0 = float(g @ w) / T
        free = (w > 0) | (g - nu0 < 0)
        Di = np.where(free, 1.0 / D, 0.0)
        nu = float((Di * g).sum() / Di.sum())
        rF = np.where(free, g - nu, 0.0)

        def prec(v):  # D^-1 v projected onto sum = 0, restricted to the free set
            z = Di * v
            return z - Di * (z.sum() / Di.sum())

        d, res = np.zeros_like(w), -rF
        z = prec(res)
        p, rz = z.copy(), float(res @ z)
        rz0, ncg = rz, 0
        while ncg < max_cg and rz > 1e-4 * rz0:
            Hp = np.where(free, P.hess_vec(p), 0.0)
            pHp = float(p @ Hp)
            if pHp <= 0:
                break
            a = rz / pHp
            d += a * p
            res -= a * Hp
            z = prec(res)
            rzn = float(res @ z)
            p, rz = z + (rzn / rz) * p, rzn
            ncg += 1
        lam2 = float(-(rF @ d))
        a, ok = 1.0, False
        for _ in range(40):
            wt = proj_simplex(w + a * d, T)
            Ft = P.value_grad(wt, grad=False, parts=False)[0]
            if Ft <= F + 1e-4 * float(g @ (wt - w)):
                ok = True
                break
            a *= 0.5
        hist.append(dict(it=it, F=F, lam2_half=lam2 / 2, cg=ncg, step=a if ok else 0.0, free=int(free.sum())))
        log(f"    newton {it + 1}: F {F:.3f}, est F-F* {lam2 / 2:.3f}, cg {ncg}, step {a if ok else 0:.3g}, "
            f"free {int(free.sum())}")
        if lam2 / 2 < tol or not ok:
            break
        w = wt
        F, g, _ = P.value_grad(w, parts=False)
    P.value_grad(w, grad=False, parts=False)
    return w, F, hist


def barrier_newton(P, w, T, gap_tol, log, mu0=None, shrink=10.0, max_newton=400, max_cg=300, start_gap=None):
    """Log-barrier interior-point Newton for min F(w), w >= 0, sum(w) = T (F convex on its domain, +inf outside it,
    e.g. sharpened rows where some p_s <= 0). For each mu: minimise Phi = F - mu sum ln w by Newton steps, the
    direction from preconditioned projected CG on (H + mu W^-2) d = -(grad Phi - nu), sum(d) = 0, the step kept
    strictly inside w > 0 (fraction to the boundary 0.99) and inside dom F (Armijo rejects +inf). Then mu /= shrink.
    Certificate: on the central path F(w_mu) - F* <= n mu (n bound constraints), so stopping at n mu < gap_tol is a
    guarantee, given each centring is converged (Newton decrement of Phi small)."""
    n = w.size
    if not np.isfinite(P.value_grad(w, grad=False, parts=False)[0]):
        w = P.repair(w, log)
    th = 1e-6  # strictly interior; mix in more uniform weight until every p_s > 0 (sharpened rows)
    while True:
        wt = (1 - th) * w + th * T / n
        F = P.value_grad(wt, grad=False, parts=False)[0]
        if np.isfinite(F) or th >= 0.999:
            break
        th = min(th * 4, 0.999)   # never past 1: th > 1 would make (1 - th) w negative
    if not np.isfinite(F):
        raise ValueError("no feasible start (some p_s <= 0 even at 99.9% uniform weights)")
    if th > 1e-6:
        log(f"    barrier: feasible start needed {th:.2g} uniform weight")
    w = wt
    F, g, _ = P.value_grad(w, parts=False)
    D0 = np.maximum(P.diag_hessian(w), 0.0)  # (diag_hessian also sets pm_last at w for hess_vec)
    if mu0 is not None:
        mu = mu0
    elif start_gap is not None:  # warm start: begin where n mu matches the expected distance to the optimum
        mu = start_gap / n
        # lift near-zero weights to their central-path value w_j = mu / r_j (r = reduced gradient); left at th*T/n they
        # give mu/w^2 ~ 1e19 in the barrier Hessian and the first Newton step throws away the warm start
        r_ = g - float(g @ w) / T
        wl = np.maximum(w, np.minimum(np.where(r_ > 0, mu / np.maximum(r_, 1e-300), T / n), T / n))
        wl *= T / wl.sum()
        Fl = P.value_grad(wl, grad=False, parts=False)[0]
        if np.isfinite(Fl) and Fl - F <= start_gap:  # a lift that costs more than the gap undoes the warm start
            log(f"    barrier: warm start lifted {int((wl > 1.5 * w).sum())} weights to the central path at mu {mu:.3g}")
            w = wl
            F, g, _ = P.value_grad(w, parts=False)
            D0 = np.maximum(P.diag_hessian(w), 0.0)
    else:
        on = w > 1e-3 * T / n
        mu = float(np.median(np.abs(g[on] - float(g @ w) / T) * w[on]))
    its, hist = 0, []
    while True:
        final = n * mu < gap_tol  # last mu: centre tightly (certificate); before: loosely (stay in the basin)
        cen_tol, cg_tol = (1e-2, 1e-8) if final else (0.25, 1e-4)
        for _ in range(50):  # centring at this mu
            G = g - mu / w
            Dinv = 1.0 / (D0 + mu / w ** 2)
            nu = float((Dinv * G).sum() / Dinv.sum())
            r = G - nu

            def prec(v):
                z = Dinv * v
                return z - Dinv * (z.sum() / Dinv.sum())

            d, res = np.zeros(n), -r
            z = prec(res)
            p, rz = z.copy(), float(res @ z)
            rz0, ncg = rz, 0
            while ncg < max_cg and rz > cg_tol * rz0:  # rz ~ residual^2: 1e-4 = 1e-2 relative residual
                Hp = P.hess_vec(p) + mu * p / w ** 2
                pHp = float(p @ Hp)
                if pHp <= 0:
                    break
                a = rz / pHp
                d += a * p
                res -= a * Hp
                z = prec(res)
                rzn = float(res @ z)
                p, rz = z + (rzn / rz) * p, rzn
                ncg += 1
            lam2 = float(-(r @ d))
            neg = d < 0
            amax = min(1.0, 0.99 * float(np.min(-w[neg] / d[neg]))) if neg.any() else 1.0
            phi = F - mu * np.log(w).sum()
            a, ok = amax, False
            for _ in range(60):
                wt = w + a * d
                Ft = P.value_grad(wt, grad=False, parts=False)[0]
                if np.isfinite(Ft) and Ft - mu * np.log(wt).sum() <= phi - 1e-4 * a * lam2:
                    ok = True
                    break
                a *= 0.5
            its += 1
            if not ok:
                log(f"    barrier: line search failed at mu {mu:.3g} (lam2/2 {lam2 / 2:.3g}); stopping")
                return w, F, hist
            w = wt
            wsum = w.sum()
            w *= T / wsum  # sum(d) = 0 in exact arithmetic; remove round-off drift
            F, g, _ = P.value_grad(w, parts=False)
            if lam2 / 2 < cen_tol or its >= max_newton:
                break
        D0 = np.maximum(P.diag_hessian(w), 0.0)
        centred = lam2 / 2 < cen_tol and ncg < max_cg   # the n*mu bound holds only for a converged centring
        hist.append(dict(mu=mu, F=F, its=its, bound=n * mu, lam2_half=lam2 / 2, centred=centred))
        log(f"    barrier mu {mu:.3g}: F {F:.4f}, bound n*mu {n * mu:.3g}" + ("" if centred else " NOT CERTIFIED (centring not converged)")
            + f", newton its so far {its}, last cg {ncg}")
        if final or its >= max_newton:
            return w, F, hist
        mu = max(mu / shrink, 0.999 * gap_tol / n)  # land exactly on the final mu


def barrier_eq(P, w, gap_tol, log, mu0=1.0, shrink=10.0, max_newton=400, max_cg=300, feas_tol=1e-9, ridge=1e-14, verbose=False):
    """Log-barrier Newton for min F(w), w >= 0, C w = d (P.C: unit-norm rows, P.d; sum(w) = T must be implied by C, or
    be one of its rows). Infeasible start: every Newton step also removes the residual rp = C w - d (a full step makes
    it 0; the fraction-to-boundary step shrinks it by 1 - a); while ||rp|| / ||d|| > feas_tol the step is not line-
    searched on Phi (only kept inside w > 0 and dom F), after that Armijo on Phi = F - mu sum ln w.
    Direction: projected PCG (constraint preconditioner) on (H + mu W^-2) dz = -(r + H d0) over null(C), the projection
    P v = D^-1 v - D^-1 C' S^-1 C D^-1 v with D = diag(H) + mu W^-2 and S = C D^-1 C' (dense Cholesky, once per step);
    d0 = -D^-1 C' S^-1 rp. Certificate (feasible, centred): F - F* <= n mu."""
    from scipy.linalg import cho_factor, cho_solve
    C, dd = P.C, P.d
    n, dn = w.size, float(np.linalg.norm(P.d))
    mu, its, hist = mu0, 0, []
    F, g, _ = P.value_grad(w, parts=False)
    if not np.isfinite(F):
        raise ValueError("barrier_eq: start outside dom F")
    while True:
        final = n * mu < gap_tol
        cen_tol, cg_tol = (1e-2, 1e-10) if final else (0.25, 1e-6)
        for _ in range(200):
            D = np.maximum(P.diag_hessian(w), 0.0) + mu / w ** 2
            P.value_grad(w, grad=False, parts=False)  # hess_vec expands about w
            Dinv = 1.0 / D
            S = (C * Dinv) @ C.T
            sd = np.sqrt(np.diag(S))  # Jacobi-scale S before factoring: D^-1 spans many decades
            S = S / sd[:, None] / sd[None, :]
            S[np.diag_indices_from(S)] += ridge
            cf = cho_factor(S, lower=True, check_finite=False)
            Ssolve = lambda y: cho_solve(cf, y / sd, check_finite=False) / sd  # noqa: E731

            def corr(v, x):  # x - D^-1 C' S^-1 (C x - v): the nearest (D metric) x with C x = v; applied twice (refinement)
                for _ in range(2):
                    x = x - Dinv * (C.T @ Ssolve(C @ x - v))
                return x
            proj = lambda v: corr(0.0, Dinv * v)  # noqa: E731
            # residual update (Gould, Hribar & Nocedal 2001): most of the rhs lies in range(C') (94% at the 005 warm
            # start, diag_eqrhs.py) and is absorbed by the multipliers; without removing it every iteration, the
            # projection's round-off swamps the null-space part and PCG stalls (rz/rz0 ~1 after 300 its)
            rupd = lambda r: r - C.T @ Ssolve(C @ (Dinv * r))  # noqa: E731
            rp = C @ w - dd
            feas = float(np.linalg.norm(rp)) / dn
            d0 = corr(-rp, np.zeros(n))
            G = g - mu / w
            Hv = lambda v: P.hess_vec(v) + mu * v / w ** 2  # noqa: E731
            res = rupd(-(G + Hv(d0)))
            dz = np.zeros(n)
            z = proj(res)
            p, rz = z.copy(), float(res @ z)
            rz0, ncg = abs(rz), 0
            while ncg < max_cg and rz > cg_tol * rz0:
                Hp = Hv(p)
                pHp = float(p @ Hp)
                if pHp <= 0:
                    break
                a = rz / pHp
                dz += a * p
                res = rupd(res - a * Hp)
                z = proj(res)
                rzn = float(res @ z)
                p, rz = z + (rzn / rz) * p, rzn
                ncg += 1
            dz = corr(0.0, dz)  # CG round-off leaves null(C) slowly; put it back
            dstep = d0 + dz
            lin = float(np.linalg.norm(C @ dstep + rp)) / dn  # should be ~0: the step solves C dstep = -rp
            lam2 = float(-(G @ dz) - (dz @ Hv(d0)))  # Newton decrement of Phi on null(C) (= -G.d when feasible)
            neg = dstep < 0
            amax = min(1.0, 0.99 * float(np.min(-w[neg] / dstep[neg]))) if neg.any() else 1.0
            phi = F - mu * np.log(w).sum()
            a, ok = amax, False
            for _ in range(60):
                wt = w + a * dstep
                Ft = P.value_grad(wt, grad=False, parts=False)[0]
                ft = float(np.linalg.norm(C @ wt - dd)) / dn
                if np.isfinite(Ft) and ft <= max(feas_tol, (1 - 0.5 * a) * feas) and (
                        feas > feas_tol or Ft - mu * np.log(wt).sum() <= phi - 1e-4 * a * max(lam2, 0.0)):
                    ok = True
                    break
                a *= 0.5
            its += 1
            if not ok:
                log(f"    barrier_eq: line search failed at mu {mu:.3g} (lam2/2 {lam2 / 2:.3g}, feas {feas:.2e}); stopping")
                return w, F, hist
            w = wt
            F, g, _ = P.value_grad(w, parts=False)
            feas_new = float(np.linalg.norm(C @ w - dd)) / dn
            if verbose:
                log(f"      step {its}: mu {mu:.3g} F {F:.4f} feas {feas:.1e}->{feas_new:.1e} dec/2 {lam2 / (2 * mu):.3g} cg {ncg} (rz/rz0 {rz / max(rz0, 1e-300):.1e}) a {a:.3g} lin {lin:.1e}")
            # self-concordance: the decrement of Phi / mu (scale-free), not of Phi; lam2/2 < tol alone passes at any small mu
            if feas_new <= feas_tol and lam2 / (2 * mu) < cen_tol or its >= max_newton:
                break
        centred = lam2 / (2 * mu) < cen_tol and ncg < max_cg and feas_new <= feas_tol
        hist.append(dict(mu=mu, F=F, its=its, bound=n * mu, dec_half=lam2 / (2 * mu), feas=feas_new, centred=centred, cg=ncg))
        log(f"    barrier_eq mu {mu:.3g}: F {F:.6f}, bound n*mu {n * mu:.3g}, dec/2 {lam2 / (2 * mu):.2g}, feas {feas_new:.2e}"
            + ("" if centred else " NOT CERTIFIED") + f", newton its {its}, last cg {ncg}, step {a:.3g}, lin resid {lin:.1e}")
        if final or its >= max_newton:
            return w, F, hist
        mu = max(mu / shrink, 0.999 * gap_tol / n)


def solve_eq(P, w0, out, gap_tol=1.0, start_gap=1000.0, floor=1e-4):
    """Equality mode (P.C set): warm start from w0 (e.g. the soft-penalty L-BFGS solution), lift zero / tiny weights to
    their central-path value at mu0 = start_gap / n (as barrier_newton), then barrier_eq (infeasible start)."""
    T, n = P.meta["sum_w"], w0.size
    t0 = time.time()
    log = lambda m: print(f"[{(time.time() - t0) / 60:6.1f} min] {m}", flush=True)  # noqa: E731
    w = np.maximum(w0, 0.0) * (T / w0.sum())
    F0, g, parts0 = P.value_grad(np.maximum(w, 1e-300))
    mu = start_gap / n
    # small floor, not the central-path lift: lifting ~38k zero orbits towards T/n moved 85% of the mass (F x 4.6)
    w = np.maximum(w, floor * T / n)
    w *= T / w.sum()
    log(f"start: F(w0) {F0:.3f}  F(lifted) {P.value_grad(w, grad=False, parts=False)[0]:.3f}  infeasibility {np.linalg.norm(P.C @ w - P.d) / np.linalg.norm(P.d):.2e}  mu0 {mu:.3g}")
    w, F, hist = barrier_eq(P, w, gap_tol, log, mu0=mu, verbose=True)
    F, g, parts = P.value_grad(w)
    info = dict(hist=hist, minutes=(time.time() - t0) / 60, feas=float(np.linalg.norm(P.C @ w - P.d) / np.linalg.norm(P.d)))
    log(f"final: F {F:.3f}; {json.dumps(info)}; {parts}")
    np.savez(out, w_new=w, F=F, F_cmp=F + P.jac, jacobian=P.jac, stretch=P.stretch, parts=json.dumps(parts),
             info=json.dumps(info), F0=F0, parts0=json.dumps(parts0))
    return w


def solve(P, w0, maxiter, out, ws=True, chunk=300, tol=0.5, add=2000, newton_tol=1.0, warm_gain=50.0, start_gap=None):
    """Working set: solve on S = support + the `add` orbits with the most negative reduced gradient g_j - nu (KKT
    violators: adding mass there lowers F), recompute the full gradient, add the new violators, repeat until a round
    gains < tol. Without ws: one L-BFGS-B over all orbits."""
    T = P.meta["sum_w"]
    t0 = time.time()
    log = lambda m: print(f"[{(time.time() - t0) / 60:6.1f} min] {m}", flush=True)  # noqa: E731
    w = np.maximum(w0, 0.0) * (T / w0.sum())
    F0, g, parts0 = P.value_grad(w)
    log(f"start: F {F0:.3f}  kkt {kkt(g, w)}  {parts0}")
    F, used, rounds = F0, 0, []
    if newton_tol > 0:  # L-BFGS while it gains fast (skipped for sharpened rows: no +inf in L-BFGS-B), then barrier
        if not any(s.get("sharpened") for s in P.sets.values()):
            w, F, used, runs = lbfgs(P, w, T, maxiter, chunk, warm_gain, log)
            rounds.append(dict(phase="lbfgs", runs=runs))
        w, F, hist = barrier_newton(P, w, T, newton_tol, log, start_gap=start_gap)
        rounds.append(dict(phase="barrier", hist=hist))
        for rnd in range(0):  # the projected-Newton working-set rounds (stalled on the real problem; kept for reference)
            Fw, g, _ = P.value_grad(w, parts=False)
            nu = float(g @ w / T)
            red = np.where(w > 0, np.inf, g - nu)
            S = (w > 0)
            cand = np.argsort(red)[:add]
            S[cand[red[cand] < 0]] = True
            idx = np.flatnonzero(S)
            log(f"newton round {rnd + 1}: |S| {idx.size}, violators added {int((red[cand] < 0).sum())}")
            Q = P.sub(idx)
            wS, F, hist = newton(Q, w[idx], T, newton_tol, log)
            w = np.zeros_like(w)
            w[idx] = wS
            rounds.append(dict(phase="newton", m=int(idx.size), hist=hist))
            del Q
            Fn, g, _ = P.value_grad(w, parts=False)
            nviol = int(((g - float(g @ w / T)) < 0)[w <= 0].sum())
            log(f"newton round {rnd + 1} done: F {Fn:.3f}, zero orbits with negative reduced gradient {nviol}")
            if Fw - Fn < tol:
                break
    elif not ws:
        w, F, used, runs = lbfgs(P, w, T, maxiter, chunk, tol, log)
        rounds.append(dict(m=w.size, runs=runs))
    else:
        S = np.zeros(w.size, bool)
        for rnd in range(20):
            nu = float(g @ w / T)
            red = np.where(w > 0, np.inf, g - nu)
            cand = np.argsort(red)[:add]
            new = cand[(red[cand] < 0) & ~S[cand]]
            S |= w > 0
            S[new] = True
            idx = np.flatnonzero(S)
            log(f"round {rnd + 1}: |S| {idx.size} (+{new.size} violators; most negative g - nu {red.min():.3e})")
            Q = P.sub(idx)
            wS, FS, it, runs = lbfgs(Q, w[idx], T, maxiter - used, chunk, tol, log)
            used += it
            w = np.zeros_like(w)
            w[idx] = wS
            Fn, g, _ = P.value_grad(w, parts=False)
            rounds.append(dict(m=int(idx.size), added=int(new.size), it=it, F=Fn, gain=F - Fn))
            log(f"round {rnd + 1} done: F {Fn:.3f} (gain {F - Fn:.3f}), kkt {kkt(g, w)}")
            gain, F = F - Fn, Fn
            del Q
            if (gain < tol and rnd > 0) or used >= maxiter:
                break
    F, g, parts = P.value_grad(w)
    info = dict(it=used, rounds=rounds, minutes=(time.time() - t0) / 60, kkt=kkt(g, w))
    log(f"final: F {F:.3f} (start {F0:.3f}, gain {F0 - F:.3f}); {json.dumps(info)}; {parts}")
    np.savez(out, w_new=w, F=F, F_cmp=F + P.jac, jacobian=P.jac, stretch=P.stretch, parts=json.dumps(parts),
             info=json.dumps(info), F0=F0, parts0=json.dumps(parts0))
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
    ap.add_argument("--no-ws", action="store_true", help="solve: all orbits at once (no working set)")
    ap.add_argument("--chunk", type=int, default=300, help="solve: L-BFGS-B iterations per restart")
    ap.add_argument("--tol", type=float, default=0.5, help="solve: stop when a chunk / round gains less")
    ap.add_argument("--newton-tol", type=float, default=1.0, help="solve: barrier until certified F - F* <= n mu < this (0: off)")
    ap.add_argument("--start-gap", type=float, default=None, help="solve: warm start, initial n mu (expected F - F*)")
    ap.add_argument("--warm-gain", type=float, default=50.0, help="solve: L-BFGS warm phase until a chunk gains less")
    ap.add_argument("--fdcheck", action="store_true", help="eval: finite-difference check of the gradient")
    ap.add_argument("--quad", default=None, help="eval/solve: quadratic rows quad_TAG.npz (stretched config)")
    ap.add_argument("--quad-tag", default=None, help="capture: quadratic rows only, to quad_TAG.npz")
    ap.add_argument("--fallback", default=None, help="eval/solve: fallback star list (sharpened rows)")
    ap.add_argument("--eq", default=None, help="solve: quadratic rows with this tag prefix become exact equalities (barrier_eq)")
    ap.add_argument("--fallback-rows", default=None, help="eval/solve: stars_TAG with the fallback stars' rows (unsharpened)")
    a = ap.parse_args()
    if a.cmd == "capture":
        capture(*a.args, quad_tag=a.quad_tag)
    elif a.cmd == "stars":
        stars(*a.args)
    elif a.cmd == "fallback":  # fallback OUT.npz TAG CACHE [CACHE ...]
        fallback_list(a.args[0], a.args[1], a.args[2:])
    else:
        P = Problem(a.args[0], a.args[1], a.f, a.threads, a.clip, a.quad, a.fallback, a.fallback_rows, eq_tag=a.eq)
        w = np.asarray(np.load(a.args[2])["w_new"], float)
        if a.cmd == "eval":
            t0 = time.time()
            F, g, parts = P.value_grad(w)
            print(f"F {F:.3f}  F_cmp {F + P.jac:.3f}  kkt {kkt(g, w)}  FW gap {fw_gap(g, w, P.meta['sum_w']):.3f}  sum(w)/total {w.sum() / P.meta['sum_w']:.9f}"
                  f"  ({time.time() - t0:.1f} s)\n{json.dumps(parts, indent=1)}", flush=True)
            if a.fdcheck:  # directional derivative along a feasible direction vs central differences
                rng = np.random.default_rng(0)
                d = rng.standard_normal(w.size) * w
                d -= d.sum() / w.size
                eps = 1e-4
                Fp, Fm = P.value_grad(w + eps * d, False)[0], P.value_grad(w - eps * d, False)[0]
                fd, an = (Fp - Fm) / (2 * eps), float(g @ d)
                print(f"fdcheck: analytic {an:.6e} numeric {fd:.6e} rel {abs(an - fd) / abs(fd):.2e}", flush=True)
                P.value_grad(w, grad=False, parts=False)
                Hd = P.hess_vec(d)
                gp, gm = P.value_grad(w + eps * d, parts=False)[1], P.value_grad(w - eps * d, parts=False)[1]
                fdh = float(d @ (gp - gm)) / (2 * eps)
                print(f"hess fdcheck: d'Hd analytic {float(d @ Hd):.6e} numeric {fdh:.6e} rel {abs(float(d @ Hd) - fdh) / abs(fdh):.2e}", flush=True)
                assert abs(float(d @ Hd) - fdh) < 1e-3 * abs(fdh)
                assert abs(an - fd) < 1e-4 * abs(fd) + 1e-3
            if a.split:
                P.split_file(w, a.split)
        elif a.cmd == "solve" and a.eq:
            w = solve_eq(P, w, a.args[3], gap_tol=a.newton_tol, start_gap=a.start_gap or 1000.0)
        elif a.cmd == "solve":
            w = solve(P, w, a.maxiter, a.args[3], ws=not a.no_ws, chunk=a.chunk, tol=a.tol,
                      newton_tol=a.newton_tol, warm_gain=a.warm_gain, start_gap=a.start_gap)
            if a.split:
                P.split_file(w, a.split)
