#!/usr/bin/env python3
"""Refit orbit weights with the full bin-to-bin covariance of the HST veldist histograms (Test 4 mocks, fixed model pair).

Per aperture the HST term is Q(h) = (h - h0)' F (h - h0) + 2 g'(h - h0), i.e. chi2 = (h - d)' F (h - d) up to a constant
with d = h0 - F^-1 g: F is the full 529 x 529 inverse covariance of the cell masses.
  h0  star-weighted mean veldist fit of the 30 nearest apertures, this aperture left out (linked_bins.py: pool30)
  g   score of the aperture's own stars at h0
  F   expected information, sum_q N_q B' diag(1/(B h0)) B, B = error blur between cells
Other sets are unchanged (independent cells). The HST rows are transformed by the Cholesky factor of F before the standard Gram
solve (NNLS._prepare_kinematic_block wrapped in this process only; nothing in dynamite-prod is edited).
MODE control: F = diag(1/err^2), g = 0, h0 = data. Must reproduce the mf_wseqp kinchi2 of the same pack (asimov/results).
Usage: resolve_linked.py MODE PACK MODEL    MODE in {control, linked}, PACK e.g. G_imbh_s0, MODEL in {imbh, null}
       resolve_linked.py read
"""
import json
import sys
import time

import numpy as np

import asimov
import t4
from linked_bins import blur

K = t4.K_HST
OUT = t4.HERE / "linked_refit"


def linked_terms(z, st, members):
    """(Lt, g, h0) per aperture for unit aperture mass; -log L units for g, as fitstat_pm."""
    from scipy.sparse import csr_matrix
    from scipy.spatial import cKDTree
    from veldist.fitstat import sharpen_matrix

    ap = np.asarray(z["PM_star_aperture"])
    M = csr_matrix((z["PM_star_mass"].astype(float), z["PM_star_cell"], z["PM_star_indptr"]), shape=(len(ap), K * K))
    # the mocks draw stars flat inside cells: undo the sharpening meant for real stars
    un = np.linalg.inv(sharpen_matrix(K)) if z["PM_star_sharpened"] else np.eye(K * K)
    v = z["PM_lap_h0"].reshape(-1, K * K)
    v = v / v.sum(1, keepdims=True)
    xy, w = np.stack([z["xbin"], z["ybin"]], 1), np.asarray(z["nstarbin"], float)
    h0 = np.stack([w[j] @ v[j] / w[j].sum() for j in cKDTree(xy).query(xy, 31)[1][:, 1:]])
    e = np.linspace(-float(z["vxrange"]), float(z["vxrange"]), K + 1)
    order = np.argsort(ap, kind="stable")
    ptr = np.searchsorted(ap[order], np.arange(len(h0) + 1))
    Lt, g = np.zeros((len(h0), K * K, K * K)), np.zeros_like(h0)
    for a, idx in enumerate(members):
        m = np.maximum(M[order[ptr[a]:ptr[a + 1]]].toarray() @ un, 0)
        n = len(m)
        assert n == len(idx) > 0, (a, n, len(idx))
        g[a] = n - m.T @ (1 / (m @ h0[a]))
        sg = np.sqrt(np.diagonal(st["cov"][idx], axis1=1, axis2=2))
        F = 1e-3 * n * np.eye(K * K)  # DYNAMITE's own ridge (fitstat_pm.default_delta)
        for i in np.array_split(np.argsort(sg.sum(1)), min(5, n)):
            B = np.kron(blur(e, sg[i, 0].mean()), blur(e, sg[i, 1].mean()))
            F += len(i) * (B.T / (B @ h0[a])) @ B
        Lt[a] = np.linalg.cholesky(F).T
    return Lt, g, h0


def run(mode, pack, model):
    f = OUT / f"{mode}_{pack}_{model}.json"
    if f.exists():
        return
    sys.path[:0] = [str(t4.W / "dynamite_analysis-prod"), str(t4.W / "dynamite-prod")]
    import dynamite as dyn
    import resolve_t3 as R
    import yaml

    t0 = time.perf_counter()
    pdir = asimov.OUT / "packs" / pack
    if mode == "linked":
        with np.load(pdir / "hst_veldist_pm_2dhist.npz") as z:
            terms = linked_terms({k: z[k] for k in z.files}, *t4.hst_stars())
        print(f"terms built {time.perf_counter() - t0:.0f}s", flush=True)
    else:
        terms = None

    prepare = dyn.weight_solvers.NNLS._prepare_kinematic_block

    def prepare_linked(self, kins, orb_veldist, tmp, prj, ap0=0):
        """HST rows -> Lt h / mass against Lt h0 - Lt^-T g, unit errors: |row w - target|^2 = Q(h) + const (same for all models)."""
        nonlocal terms
        obs, err, orb = prepare(self, kins, orb_veldist, tmp, prj, ap0)
        if kins.name != "hst_pm":
            return obs, err, orb
        if terms is None:  # control
            o, s = (np.asarray(x, float).reshape(-1, K * K) for x in kins.get_observed_values_and_uncertainties(self.settings))
            terms = (np.divide(1.0, s, out=np.zeros_like(s), where=s != 0), np.zeros_like(o), o)
        n_o, n_a = orb.shape[:2]
        out, tgt = np.empty_like(orb), np.empty((n_a, K * K))
        for a in range(n_a):
            L, g, h0 = (t[ap0 + a] for t in terms)
            L = np.diag(L) if mode == "control" else L
            tgt[a] = L @ h0 - (np.linalg.solve(L.T, g) if mode == "linked" else 0)
            out[:, a] = (orb[:, a].reshape(n_o, -1) @ (L.T / prj[a])).reshape(out[:, a].shape)
        return tgt.ravel(), np.ones(tgt.size), out

    dyn.weight_solvers.NNLS._prepare_kinematic_block = prepare_linked
    write = R.write_config

    def write_config(out, run_dir, p):
        c = write(out, run_dir, p)
        y = yaml.safe_load(c.read_text())
        y["weight_solver_settings"].update(nnls_solver="admm", admm_polish_gap=1e-6)
        c.write_text(yaml.safe_dump(y, sort_keys=False))
        return c

    R.write_config = write_config
    R.HERE = OUT
    tag = f"{mode}_{pack}"
    R.PACKS = {tag: pdir}
    dirs = [str(d).strip().rstrip("/").replace("/", "_") for d in R.load_table()["directory"]]
    cfg = R.solve(dirs.index(asimov.PAIR[model]), tag, dyn)
    s = json.loads((cfg.parent / "solved.json").read_text())
    OUT.mkdir(exist_ok=True)
    f.write_text(json.dumps({"mode": mode, "pack": pack, "model": model, "solved": s,
                             "wall_s": time.perf_counter() - t0}, indent=1))
    print(mode, pack, model, "kinchi2", s["kinchi2"], "chi2", s["chi2"], s["meta"], f"{time.perf_counter() - t0:.0f}s", flush=True)


def read():
    for mode in ("control", "linked"):
        for p in ("G_imbh_s0", "G_imbh_s1", "G_null_s0", "G_null_s1"):
            f = {m: OUT / f"{mode}_{p}_{m}.json" for m in asimov.PAIR}
            r = {m: json.loads(x.read_text()) for m, x in f.items() if x.exists()}
            for m, x in r.items() if mode == "control" else ():
                ref = json.loads((asimov.OUT / "results" / p / f"{asimov.PAIR[m]}.json").read_text())["solved"]
                print(f"control {p} {m}: kinchi2 {x['solved']['kinchi2']:.2f} vs mf {ref['kinchi2']:.2f}; chi2 {x['solved']['chi2']:.2f} vs {ref['chi2']:.2f}")
            if len(r) == 2:
                print(f"{mode} {p}: IMBH-null kinematic {r['imbh']['solved']['kinchi2'] - r['null']['solved']['kinchi2']:+.1f}  with mass {r['imbh']['solved']['chi2'] - r['null']['solved']['chi2']:+.1f}")


if __name__ == "__main__":
    read() if sys.argv[1] == "read" else run(*sys.argv[1:4])
