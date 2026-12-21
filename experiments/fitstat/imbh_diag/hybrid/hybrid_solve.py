#!/usr/bin/env python3
"""Hybrid weight solve (doc 17): production veldist chi2 everywhere except a central region, where a per-star
extended-Poisson likelihood with field and bad-measurement mixtures is used. One convex problem:

    J(w) = 0.5 chi2_bulk(w) + 0.5 sum_j d_j w_j^2 + f_c(w),   w >= 0, sum w = M_tot
    f_c(w) = sum_a N_a (L_a(w)/Lobs_a - 1 + ln Lobs_a) - sum_s ln q_s(w),   q_s = m_s.w + C_s

chi2_bulk, the KL ridge d and the simplex are exactly the production MF-WSEQP problem with the central
apertures' kinematic rows removed (their projected-mass rows stay). m_s = K_s^T P: star s's error kernel
integrated over the model's own orbit histogram cells of its aperture (no DF / isotropy assumption);
L_a = 1^T P_a w. K_s already mixes in the calibrated error-inflation component (build_central_pack.py).
C_s = Lobs_a h^2 [eps_a f_field(v_s) + f_s g_bad(v_s)] / (1 - eps_a - f_s) > 0, f_s = per-star catastrophic rate.

Solver: sequential QP. At w_k, -ln q_s -> 0.5 (m_s.w / q_k - (2 - C_s/q_k))^2 (exact gradient and
Hessian) and the linear N_a L_a/Lobs_a -> 0.5 (sqrt(N_a) (L_a - L_a,k + Lobs_a)/Lobs_a)^2 (exact gradient,
curvature N_a/Lobs^2 = that of the conditional normalisation). These rows are appended to the production
problem, the production MF-WSEQP solves the QP exactly, an exact line search on J follows, and the rows are
truncated again. A fixed point is a KKT point of J (gradients match at w_k). Certificate: the Frank-Wolfe
gap over the simplex, 2 (g.w - M_tot min_j g_j) >= 2 (J(w) - J*) for convex J, in -2 ln L units.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_PROC_BIND", "false")
os.environ.setdefault("GOMP_SPINCOUNT", "0")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import numpy as np
from scipy import sparse
from scipy.optimize import minimize_scalar

HERE = Path(__file__).resolve().parent
W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
SO = HERE / "libmf_hybrid.so"
VPAD = 1.0e-300


# ----------------------------------------------------------------------------- central term (pure numpy)
class CentralTerm:
    """f_c(w) and its Newton rows. M: (n_orbs, N + n_ap) = [m_s | 1^T P_a]; star_ap: aperture of each star."""

    def __init__(self, M: np.ndarray, star_ap: np.ndarray, l_obs: np.ndarray, c_s: np.ndarray):
        self.M = np.ascontiguousarray(M, dtype=np.float64)
        self.star_ap = np.asarray(star_ap, dtype=np.int64)
        self.n_star = len(self.star_ap)
        self.l_obs = np.asarray(l_obs, dtype=np.float64)
        self.n_ap = len(self.l_obs)
        assert self.M.shape[1] == self.n_star + self.n_ap
        self.n_a = np.bincount(self.star_ap, minlength=self.n_ap).astype(np.float64)
        self.c = np.asarray(c_s, dtype=np.float64)
        assert np.all(self.c >= 0), "C_s must be >= 0"  # C_s = 0 only for confirmed members (haeberle_member)
        self.M32 = np.ascontiguousarray(self.M, dtype=np.float32)

    def parts(self, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        y = w @ self.M
        return y[: self.n_star] + self.c, y[self.n_star :]

    def value(self, w: np.ndarray) -> float:
        q, lm = self.parts(w)
        return float(np.sum(self.n_a * (lm / self.l_obs - 1.0 + np.log(self.l_obs))) - np.sum(np.log(np.maximum(q, VPAD))))

    def grad(self, w: np.ndarray) -> np.ndarray:
        q, _ = self.parts(w)
        return self.M @ np.r_[-1.0 / q, self.n_a / self.l_obs]

    def newton_rows(self, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(inv_e, b) for the rows M[:, r] * inv_e[r] with targets b[r]."""
        q, lm = self.parts(w)
        sn = np.sqrt(self.n_a)
        return np.r_[1.0 / q, sn / self.l_obs], np.r_[2.0 - self.c / q, sn * (lm - self.l_obs) / self.l_obs]

    def report(self, w: np.ndarray) -> dict[str, Any]:
        q, lm = self.parts(w)
        per_ap = np.bincount(self.star_ap, weights=-np.log(q), minlength=self.n_ap) + self.n_a * (
            lm / self.l_obs - 1.0 + np.log(self.l_obs))
        shape = np.bincount(self.star_ap, weights=-np.log(q), minlength=self.n_ap) + self.n_a * np.log(lm)
        return {"m2lnL_ext": 2.0 * float(per_ap.sum()), "m2lnL_shape": 2.0 * float(shape.sum()),
                "m2lnL_ext_ap": (2.0 * per_ap).round(4).tolist(), "L_mod_over_obs": (lm / self.l_obs).round(5).tolist(),
                "m2lnq_star": (-2.0 * np.log(q)).astype(np.float32)}


# ----------------------------------------------------------------------------- SQP driver (backend-agnostic)
def solve_hybrid(backend: Any, central: CentralTerm, w0: np.ndarray, max_iter: int = 30, gap_tol: float = 0.05,
                 log=print) -> tuple[np.ndarray, dict[str, Any]]:
    """backend: value_grad(w) -> (J_bulk, grad, info); solve_qp(M32, inv_e, b) -> (w, ok); total_mass."""
    m_tot = backend.total_mass
    w = np.maximum(np.asarray(w0, dtype=np.float64), 0.0)
    w *= m_tot / w.sum()
    hist = []
    jb, gb, info = backend.value_grad(w)
    for it in range(max_iter + 1):
        fc = central.value(w)
        g = gb + central.grad(w)
        fw = 2.0 * max(0.0, float(g @ w) - m_tot * float(g.min()))
        rec = {"it": it, "J_m2": 2.0 * (jb + fc), "bulk_m2": 2.0 * jb, "central_m2": 2.0 * fc, "fw_gap": fw,
               "nnz": int((w > 0).sum())}
        if fw <= gap_tol or it == max_iter:
            hist.append(rec)
            log(json.dumps(rec))
            break
        inv_e, b = central.newton_rows(w)
        t0 = time.perf_counter()
        w_qp, ok = backend.solve_qp(central.M32, inv_e, b)
        d = w_qp - w
        jb1, _, _ = backend.value_grad(w_qp)
        gd = float(gb @ d)
        a2 = jb1 - jb - gd  # exact: J_bulk is quadratic along the segment

        def phi(t: float) -> float:
            return jb + t * gd + t * t * a2 + central.value(w + t * d)

        res = minimize_scalar(phi, bounds=(0.0, 1.0), method="bounded", options={"xatol": 1e-10})
        t = float(res.x) if res.fun < phi(1.0) else 1.0
        rec.update({"qp_ok": bool(ok), "decrement_m2": -2.0 * float(g @ d), "step": t, "qp_s": time.perf_counter() - t0})
        hist.append(rec)
        log(json.dumps(rec))
        w = np.maximum(w + t * d, 0.0)
        jb, gb, info = backend.value_grad(w)
    return w, {"history": hist, "converged": hist[-1]["fw_gap"] <= gap_tol, "bulk_info": info}


# ----------------------------------------------------------------------------- production backend
class MfBackend:
    """Production MF-WSEQP problem without the central kinematic rows; Newton rows appended per QP."""

    def __init__(self, cfg: Any, model: Any, mdir: Path, central_aps: dict[str, list[int]], n_threads: int):
        import dynamite as dyn
        from dynamite import _mf_nnls as mfm

        self.dyn, self.mfm = dyn, mfm
        orig = mfm._SO_PATH
        mfm._SO_PATH = str(SO)
        lib = mfm._load_lib()
        mfm._SO_PATH = orig
        assert lib is not None, f"cannot load {SO} (run build_ext.sh)"
        vp, i64 = ctypes.c_void_p, ctypes.c_int64
        lib.mf_asym_rows.argtypes, lib.mf_asym_rows.restype = [vp], i64
        lib.mf_truncate_asym_rows.argtypes, lib.mf_truncate_asym_rows.restype = [vp, i64], ctypes.c_int
        lib.mf_matvec_AT_Aw.argtypes, lib.mf_matvec_AT_Aw.restype = [vp, vp, vp, vp], None
        lib.load_pm_csr_subset.argtypes = [ctypes.c_char_p, i64, i64, vp, vp, vp, vp, i64, vp, vp, vp]
        lib.load_pm_csr_subset.restype = ctypes.c_int
        self.lib = lib
        self.ws = ws = dyn.weight_solvers.NNLS(config=cfg, model=model)
        ws.get_observed_mass_constraints()
        orblib = dyn.orblib.LegacyOrbitLibrary(config=cfg, mod_dir=str(mdir) + "/", parset=model.parset)
        stars = cfg.system.get_unique_triaxial_visible_component()
        assert abs(float(getattr(orblib, "velocity_scaling_factor", 1.0)) - 1.0) < 1e-12, "no M/L orblib reuse"
        obs_values = [k.get_observed_values_and_uncertainties(ws.settings) for k in stars.kinematic_data]
        # central apertures: kinematic rows dropped (err = 0 -> inv_e = 0), projected-mass rows kept
        self.central = []  # (set name, aperture, global aperture index, K, hist_width)
        pm_ap_offsets, cursor, idx_ap = [], 0, 0
        for si, k in enumerate(stars.kinematic_data):
            n_ap = int(k.n_spatial_bins)
            hb = getattr(k, "hist_bins", None)
            is_pm = hb is not None and not isinstance(hb, (int, np.integer))
            for a in sorted(central_aps.get(k.name, [])):  # file order = compact-cell order
                assert is_pm, f"central set {k.name} must be a ProperMotions set"
                kk = int(hb[0])
                assert int(hb[1]) == kk
                self.central.append((k.name, a, idx_ap + a, kk, float(np.asarray(k.hist_width).ravel()[0])))
            if is_pm:
                cen = set(central_aps.get(k.name, []))
                if cen:
                    o, e = (np.array(x, dtype=np.float64, copy=True) for x in obs_values[si])
                    o[sorted(cen)] = 0.0
                    e[sorted(cen)] = 0.0
                    obs_values[si] = (o, e)
                nc = int(hb[0]) * int(hb[1])
                for a in range(n_ap):
                    if a in cen:
                        pm_ap_offsets.append(cursor)
                        cursor += nc
                    else:
                        pm_ap_offsets.append(-1)
            idx_ap += n_ap
        order = {(n, a): i for i, (n, a, *_r) in enumerate(self.central)}
        self.n_cc = cursor
        excluded = {str(x) for x in ((ws.settings or {}).get("fit_exclude_sets") or ())}
        sets_1d = [si for si, k in enumerate(stars.kinematic_data) if isinstance(getattr(k, "hist_bins", None), (int, np.integer))]
        t0 = time.perf_counter()
        handle = None
        names = ("orblib_pm_hist.dat", "orblibbox_pm_hist.dat", "orblib_losvd_hist.dat", "orblibbox_losvd_hist.dat")
        with mfm._resolve_dat_files(orblib, names) as paths:
            lay = mfm._populate_1d_and_density(lib, ws, orblib, stars, sets_1d, paths)
            assert lay.mirror, "mirror layout assumed (w = [tube+, tube-, ..., box])"
            handle = lib.mf_create_problem(lay.n_tube, lay.n_box, 1)
            mfm._load_2d_pm_block(lib, handle, ws, stars, obs_values, (lay, paths, excluded, orblib))
            mfm._append_intrinsic_and_1d_blocks(lib, handle, ws, orblib, obs_values, (lay, set(sets_1d), excluded))
            self.P = self._central_hist(paths, lay, stars, pm_ap_offsets)
        self.handle, self.lay = handle, lay
        self.n_orbs = lay.n_orbs
        self.n_keep = int(lib.mf_asym_rows(handle))
        diag = self._finalize()
        self.d_raw = np.ascontiguousarray(mfm._build_raw_regularisation(ws, orblib, diag), dtype=np.float64)
        self.total_mass = float(ws.total_mass)
        self.l_obs = np.array([ws.projected_masses[g] for (_n, _a, g, _k, _hw) in self.central], dtype=np.float64)
        self.order = order
        self.tol = float(getattr(ws, "mf_wseqp_tol", 1e-10))
        self.method = mfm._METHOD_MIXED if getattr(ws, "mf_wseqp_precision", "mixed") == "mixed" else mfm._METHOD_F64
        self.max_rounds = int(getattr(ws, "mf_wseqp_max_rounds", 40) or 40)
        self.max_add = int(getattr(ws, "mf_wseqp_max_add", -1) or -1)
        self.load_s = time.perf_counter() - t0
        self.nnz_ws = []

    def _central_hist(self, paths: dict[str, str], lay: Any, stars: Any, offs: list[int]) -> sparse.csr_matrix:
        """P: (n_orbs, n_cc) in w order: rows 2i / 2i+1 = tube i / its mirror (both velocity axes reversed), then box."""
        nv0, nv1 = [], []
        for k in stars.kinematic_data:
            hb = getattr(k, "hist_bins", None)
            if hb is not None and not isinstance(hb, (int, np.integer)):
                nv0 += [int(hb[0])] * int(k.n_spatial_bins)
                nv1 += [int(hb[1])] * int(k.n_spatial_bins)
        a_nv0, a_nv1 = np.array(nv0, np.int32), np.array(nv1, np.int32)
        a_off = np.array(offs, np.int64)
        mats = []
        for key, norb in (("orblib_pm_hist.dat", lay.n_tube), ("orblibbox_pm_hist.dat", lay.n_box)):
            cap = int(min(norb * max(self.n_cc, 1), 400_000_000))
            ind = np.zeros(norb + 1, np.int64)
            col = np.empty(cap, np.int32)
            val = np.empty(cap, np.float32)
            nnz = ctypes.c_int64(0)
            rc = self.lib.load_pm_csr_subset(f"cat {paths[key]}".encode(), norb, len(a_off), a_nv0.ctypes.data,
                                             a_nv1.ctypes.data, a_off.ctypes.data, ind.ctypes.data, cap,
                                             col.ctypes.data, val.ctypes.data, ctypes.byref(nnz))
            assert rc == 0, f"load_pm_csr_subset({key}) rc={rc}"
            n = nnz.value
            mats.append(sparse.csr_matrix((val[:n].astype(np.float64), col[:n].copy(), ind), shape=(norb, self.n_cc)))
        tube, box = mats
        mirror = np.empty(self.n_cc, np.int64)  # within each central aperture, cell c -> K^2 - 1 - c
        for i, (_n, _a, _g, kk, _hw) in enumerate(self.central):
            base = i * kk * kk  # central apertures are contiguous in file order == self.central order
            mirror[base : base + kk * kk] = base + kk * kk - 1 - np.arange(kk * kk)
        tube_m = tube[:, np.argsort(mirror)]  # tube_m[:, mirror[c]] = tube[:, c]
        inter = sparse.vstack([tube, tube_m]).tocsr()
        perm = np.empty(2 * lay.n_tube, np.int64)
        perm[0::2] = np.arange(lay.n_tube)
        perm[1::2] = lay.n_tube + np.arange(lay.n_tube)
        return sparse.vstack([inter[perm], box]).tocsr()

    def _finalize(self) -> np.ndarray:
        diag = np.zeros(self.n_orbs)
        v = np.zeros(self.n_orbs)
        st = np.zeros(4)
        self.lib.mf_finalize_precompute(self.handle, diag.ctypes.data, v.ctypes.data, st.ctypes.data)
        return diag

    def value_grad(self, w: np.ndarray) -> tuple[float, np.ndarray, dict[str, float]]:
        assert int(self.lib.mf_asym_rows(self.handle)) == self.n_keep
        w = np.ascontiguousarray(w, dtype=np.float64)
        g = np.zeros(self.n_orbs)
        c2 = np.zeros(3)
        self.lib.mf_matvec_AT_Aw(self.handle, w.ctypes.data, g.ctypes.data, c2.ctypes.data)
        ridge = float(np.dot(self.d_raw * w, w))
        info = {"chi2_bulk": float(c2[0]), "chi2_mass": float(c2[1]), "chi2_kin": float(c2[2]), "ridge": ridge}
        return 0.5 * (float(c2[0]) + ridge), g + self.d_raw * w, info

    def solve_qp(self, M32: np.ndarray, inv_e: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, bool]:
        lib, h = self.lib, self.handle
        ie = np.ascontiguousarray(inv_e, dtype=np.float64)
        bb = np.ascontiguousarray(b, dtype=np.float64)
        lib.mf_append_dense_orbs_x_rows_f32(h, 0, 0, 0, M32.ctypes.data, self.n_orbs, M32.shape[1], ie.ctypes.data, bb.ctypes.data)
        diag = self._finalize()
        s = np.ascontiguousarray(1.0 / np.sqrt(np.maximum(diag + self.d_raw, 1e-30)))
        w = np.zeros(self.n_orbs)
        st = np.zeros(16)
        rc = int(lib.mf_solve_nnls(h, self.d_raw.ctypes.data, self.total_mass, self.tol, self.method, s.ctypes.data,
                                   0, 0, 0, self.max_rounds, self.max_add, w.ctypes.data, st.ctypes.data))
        assert int(lib.mf_truncate_asym_rows(h, self.n_keep)) == 0
        self._finalize()
        return np.maximum(w, 0.0), rc == 0


# ----------------------------------------------------------------------------- pack -> central term
def bad_terms(pack: dict[str, Any], spec: str) -> tuple[np.ndarray, np.ndarray]:
    """(f_s, g_s h^2) of the bad-measurement term for every pack star. spec: 'model' (per-star calibrated
    f_cat with N(0, s_cat^2 + S)), 'model*X' (f_cat scaled by X), or a number (global rate with N(0, 60^2 + S))."""
    if spec.startswith("model"):
        scale = float(spec.split("*")[1]) if "*" in spec else 1.0
        return np.minimum(scale * pack["f_cat"], 0.5), pack["cat_h2"]
    return np.full(len(pack["ap"]), float(spec)), pack["bad_h2"]


def build_central(be: MfBackend, pack: dict[str, Any], star_mask: np.ndarray, fb_spec: str,
                  member: np.ndarray | None = None) -> tuple[CentralTerm, np.ndarray]:
    """Stars of the pack in the backend's central apertures -> CentralTerm. Returns (term, star index array)."""
    ap_pos = np.array([be.order[(str(pack["set_name"]), int(a))] for a in pack["ap"]])
    idx = np.flatnonzero(star_mask)
    kk = be.central[0][3]
    assert int(pack["K"]) == kk and abs(float(pack["K"]) * float(pack["h"]) - be.central[0][4]) < 1e-6 * kk, "grid mismatch"
    ptr, cell, mass = pack["indptr"], pack["cell"], pack["mass"]
    rows, cols, vals = [], [], []
    for j, s in enumerate(idx):
        sl = slice(ptr[s], ptr[s + 1])
        cols.append(ap_pos[s] * kk * kk + cell[sl])
        vals.append(mass[sl].astype(np.float64))
        rows.append(np.full(ptr[s + 1] - ptr[s], j))
    n_star, n_ap = len(idx), len(be.central)
    kt = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n_star, be.n_cc))
    ones = sparse.csr_matrix((np.ones(be.n_cc), (np.repeat(np.arange(n_ap), kk * kk), np.arange(be.n_cc))), shape=(n_ap, be.n_cc))
    M = (be.P @ sparse.vstack([kt, ones]).T.tocsc()).toarray()
    star_ap = ap_pos[idx]
    n_a = np.bincount(star_ap, minlength=n_ap).astype(np.float64)
    eps = np.array([pack["n_field_ap"][i] for i in range(n_ap)]) / np.maximum(n_a, 1.0)
    e_s, l_s = eps[star_ap], be.l_obs[star_ap]
    f_all, g_all = bad_terms(pack, fb_spec)
    f_s = f_all[idx]
    c_s = l_s * (e_s * pack["field_h2"][idx] + f_s * g_all[idx]) / (1.0 - e_s - f_s)
    if member is not None:  # confirmed members: no field or bad-measurement explanation (HB26)
        c_s = np.where(member[idx], 0.0, c_s)
    return CentralTerm(M, star_ap, be.l_obs, c_s), idx


def tail_counts(be: MfBackend, w: np.ndarray, kk: int, h: float, n_a: np.ndarray) -> dict[str, Any]:
    """Model-expected numbers of stars with |v| > 50/60/70/80 per central aperture (number = N_a x mass fraction)."""
    hc = np.asarray(be.P.T @ w).reshape(len(be.central), kk, kk)
    c = (np.arange(kk) - (kk - 1) / 2) * h
    sp = np.hypot(c[:, None], c[None, :])
    frac = {f">{v}": (hc * (sp > v)).sum((1, 2)) / hc.sum((1, 2)) for v in (50, 60, 70, 80)}
    return {k: (v * n_a).round(3).tolist() for k, v in frac.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--model-dir", required=True, help="the ml directory (holds orbit_weights.ecsv); datfil is its parent's")
    ap.add_argument("--row", type=int, default=0)
    ap.add_argument("--pack", required=True, help="central_pack.npz from build_central_pack.py")
    ap.add_argument("--fbad", default="model", help="comma list of model | model*X | number; one SQP per value")
    ap.add_argument("--star-sets", default="selected", help="comma list of selected, minus_haeberle, haeberle_member")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--max-iter", type=int, default=30)
    ap.add_argument("--gap-tol", type=float, default=0.05)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()
    import logging

    logging.disable(logging.WARNING)
    import dynamite as dyn
    from astropy.table import Table

    cfg = dyn.config_reader.Configuration(args.config, reset_logging=False, reset_existing_output=False)
    model = cfg.all_models.get_model_from_row(args.row)
    pk = dict(np.load(args.pack, allow_pickle=True))
    pk["n_field_ap"] = pk["n_field_ap"].tolist()
    central = {str(pk["set_name"]): [int(a) for a in pk["central_aps"]]}
    mdir = Path(args.model_dir)
    t0 = time.perf_counter()
    be = MfBackend(cfg, model, mdir.parent, central, args.threads)
    print(f"[load] {be.load_s:.1f}s n_orbs={be.n_orbs} n_cc={be.n_cc} P.nnz={be.P.nnz} asym_rows={be.n_keep}", flush=True)
    w_prod = np.asarray(Table.read(mdir / "orbit_weights.ecsv")["weights"], dtype=np.float64)
    out: dict[str, Any] = {"config": args.config, "model_dir": str(mdir), "row": args.row, "pack": args.pack,
                           "load_s": be.load_s, "runs": {}}
    jb0, _, info0 = be.value_grad(w_prod)
    out["production_weights_bulk"] = info0
    for sset in args.star_sets.split(","):
        mask = pk["selected"] & ~pk["haeberle"] if sset == "minus_haeberle" else pk["selected"].copy()
        member = pk["haeberle"] if sset == "haeberle_member" else None
        for fb in args.fbad.split(","):
            ct, idx = build_central(be, pk, mask, fb, member)
            rep0 = ct.report(w_prod)
            ms = ct.M[:, : ct.n_star]
            dead = np.flatnonzero((ct.c == 0) & (ms.max(0) <= 0))
            if dead.size:  # no orbit reaches a member star's kernel: the model cannot host it, -2 ln L = +inf
                out["runs"][f"{sset}_fbad{fb}"] = {"excluded": True,
                                                    "unhosted": [str(pk["haeberle_letter"][idx[j]]) for j in dead]}
                Path(args.out_json).write_text(json.dumps(out, indent=1))
                continue
            w0 = w_prod.copy()
            if np.any(ct.parts(w0)[0] <= 0):  # strictly feasible start: tiny uniform admixture
                w0 = (1.0 - 1e-6) * w0 + 1e-6 * w0.sum() / len(w0)
            w, res = solve_hybrid(be, ct, w0, args.max_iter, args.gap_tol, log=lambda s: print(s, flush=True))
            rep = ct.report(w)
            fast = {str(pk["haeberle_letter"][s]): float(rep["m2lnq_star"][j]) for j, s in enumerate(idx) if pk["haeberle"][s]}
            jb, _, info = be.value_grad(w)
            key = f"{sset}_fbad{fb}"
            out["runs"][key] = {
                "n_star": int(len(idx)), "n_a": ct.n_a.tolist(),
                "S_hybrid": info["chi2_kin"] + rep["m2lnL_ext"],  # model-comparison statistic (-2 ln L units)
                "chi2_kin_bulk": info["chi2_kin"], "chi2_mass": info["chi2_mass"], "ridge": info["ridge"],
                "central": {k: v for k, v in rep.items() if k != "m2lnq_star"},
                "central_at_production_w": {k: v for k, v in rep0.items() if k != "m2lnq_star"},
                "haeberle_m2lnq": fast, "tail_expected": tail_counts(be, w, be.central[0][3], float(pk["h"]), ct.n_a),
                "converged": res["converged"], "history": res["history"], "nnz": int((w > 0).sum()),
            }
            np.save(Path(args.out_json).with_suffix(f".{key}.w.npy"), w)
            Path(args.out_json).write_text(json.dumps(out, indent=1))
    out["wall_s"] = time.perf_counter() - t0
    Path(args.out_json).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: {kk: v[kk] for kk in ("S_hybrid", "chi2_kin_bulk", "converged")} for k, v in out["runs"].items()}, indent=1))


if __name__ == "__main__":
    main()
