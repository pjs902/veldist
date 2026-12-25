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
MODE linked: ADMM. Its direct finish (_AdmmPolish) adds every violating orbit at once and never settles for the null model
(60 of 60 rounds in every attempt, support 20k against ~6k), so those runs stop at 4000 iterations without a gap.
MODE wseqp: same problem and statistic, solved by the monotone working-set solver (_qp_gram) with a certified chi2 gap.
MODE wseqpown / controlown: as wseqp / control (both with the working-set solver), but the mass targets (projected and
intrinsic) are those of the model that made the mock instead of the real MGE. The mocks otherwise mix model kinematics with
real masses, so not even the true model can fit them. controlown on the noise-free packs A_<t>_prod: the truth must reach ~0.
MODE controlownB: controlown with the independent orbit libraries of a5_library.py (doc 24, A5/A6).
MODE controlownC: the same with twice the orbits (A5b, A4c).
MODE wseqpownB: noisy mocks with the independent libraries (A8).
MODE strayownB, ignorownB: as wseqpownB with field stars and bad measurements added to the mocks at R < 30", modelled / ignored (A13).
MODE asiown, asiownB: noise-free full-covariance statistic, same / independent library (A6b).
MODE etaownB, then eta2ownB: noisy mocks with sped-up faint stars, eta inside the model (B5, eta_groups.py).
MODE asiownG: asiownB with only the stars at F814W < 18.5 (B1).
MODE asiownE, MODEL ext2 or ext7: as asiownB, the IMBH model with its central mass widened to 2" or 7.5" (A10).
MODE asiownF, MODEL riv2 or riv4: rival dark clusters of 2" and 4" that bind the fast stars (A12).
MODE asiownJ, MODEL c00, c15, c27, c39, c55 or c75: cored remnants plus a black hole (B15, read by enclosed.py cored).
MODE asiownH, MODEL m15, m27, m55 or m75: black holes of other masses (B7, read by mass_scan.py).
MODE asiown, MODEL LIB:ROW: noise-free pack fitted with row ROW of any library (doc 25, R1-6).
MODE asi: the same with the mass targets of the pack instead of the true ones (doc 25, R1-9).
MODE real, PACK LIB, MODEL ROW (B16): the observed data and the real masses, HST terms of eta_groups.build("real"), model ROW of library LIB, e.g. real a5_lib10 2.
MODE fullreal: as real, with the full covariance of the Gaia, MUSE and RVS stars too (full_terms.py; doc 25, R2-5).
MODE controlreal: the same with the pack's own errors; must repeat the kinchi2 of the library run.
MODE controlownD: controlown with mass targets multiplied by new/old density (mass_shift.py; doc 24, A7).
MODE pois<k>own, k = 1, 2, ...: HST by the Poisson likelihood of the binned stars, model blurred by the measurement errors plus EPS flat
background; no veldist. Each pass expands it to second order at the model of the previous pass (pass 1: the wseqpown weights), so the
converged weights maximise the Poisson likelihood itself. "poisson" in the json holds P at the expansion point and the constant
of the rows: kinchi2 - const + P is the kinematic -2 ln L of this pass, up to terms equal for both models.
Usage: resolve_linked.py masses {imbh,null}   intrinsic masses of the true model (needed once by the *own modes)
       resolve_linked.py MODE PACK MODEL    PACK e.g. G_imbh_s0, MODEL in {imbh, null}
       resolve_linked.py read | straycheck | brightscan
"""
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

import asimov
import t4
from veldist.fitstat import error_blur as blur

K = t4.K_HST
OUT = Path(os.environ.get("RL_OUT", t4.HERE / "linked_refit"))  # RL_OUT: another output folder (tests of the solver)


def stray_stars(pack, z, st, members, model=True):
    """Test A13: {aperture: (rows, c, eps, bg)} at R < 30 arcsec. Field stars and bad measurements (rates and shapes of contamination_scan.py,
    velocities inside the grid) replace random mock stars. p_s = (1 - eps) m_s h + c_s; bg(s) = expected stray fraction per cell for errors s.
    model=False: the same stars, but c = eps = bg = 0 (stray stars ignored)."""
    import build_core_tail as CT
    import contamination_scan as C
    from veldist.veldist2d import precompute_design_matrix_2d, setup_grid_2d

    half = float(z["vxrange"])
    grid = setup_grid_2d((0.0, 0.0), (2 * half, 2 * half), (K, K))
    e = np.linspace(-half, half, K + 1)
    flip = np.array([[1, -1], [-1, 1]])
    mu, cov, sig = CT.field_model()
    mu, cov = mu * [1, -1], cov * flip
    d = asimov.OUT / "packs" / pack
    pix = np.array((d / "hst_veldist_bins.dat").read_text().split("\n", 2)[2].split(), int)
    area = 25.0 * np.bincount(pix, minlength=len(members) + 1)[1:]
    name, seed = pack[2:].split("_s")
    rng = np.random.default_rng([77, int(seed), t4.TRUTH[name]])
    with np.load(t4.vdir(name, int(seed)) / "mock_stars.npz") as s:
        obs = s["hst_obs"] * [1, -1]
    scov, out, count = st["cov"] * flip, {}, np.zeros(2, int)
    for a in np.flatnonzero(np.hypot(z["xbin"], z["ybin"]) < 30):
        idx = members[a]
        n, v, sc = len(idx), obs[idx].copy(), scov[idx]
        clean = precompute_design_matrix_2d(*v.T, sc, grid)
        k = rng.permutation(n)
        for kind, rate, m0, c0 in ((0, sig * area[a] / n, mu, cov), (1, C.F_BAD, np.zeros(2), np.eye(2) * C.S_BAD**2)):
            for i in range(rng.poisson(rate * n)):
                u = rng.multivariate_normal(m0, c0 + sc[k[i]])
                if np.abs(u).max() < half:
                    v[k[i]] = u
                    count[kind] += 1
            k = k[::-1]
        rates = (sig * area[a] / n, C.F_BAD)

        def bg(s, r=rates):
            return r[0] * C.gauss_cells(e, mu, cov + np.diag(s**2)) + r[1] * C.gauss_cells(e, np.zeros(2), np.diag(C.S_BAD**2 + s**2))

        w2 = (e[1] - e[0]) ** 2
        c = w2 * np.array([rates[0] * CT.gauss2(x, mu, cov + q) + rates[1] * CT.gauss2(x, np.zeros(2), np.eye(2) * C.S_BAD**2 + q) for x, q in zip(v, sc, strict=True)])
        eps = float(bg(np.sqrt(np.diagonal(sc, axis1=1, axis2=2)).mean(0)).sum())
        rows = precompute_design_matrix_2d(*v.T, sc, grid).astype(float)
        out[a] = (rows, c, eps, bg, clean) if model else (rows, np.zeros(n), 0.0, lambda s: 0.0, clean)
    print(f"stray stars in {pack}: {count[0]} field, {count[1]} bad, modelled={model}", flush=True)
    return out


def linked_terms(z, st, members, stray=None, only=None):
    """(Lt, g, h0) per aperture for unit aperture mass; -log L units for g, as fitstat_pm. stray: see stray_stars; only: apertures to do."""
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
        if only is not None and a not in only:
            continue
        m = np.maximum(M[order[ptr[a]:ptr[a + 1]]].toarray() @ un, 0)
        n = len(m)
        assert n == len(idx) > 0, (a, n, len(idx))
        c, eps, bg = 0.0, 0.0, lambda s: 0.0
        if stray and a in stray:
            assert np.abs(m - stray[a][4]).max() < 0.02, "rebuilt rows differ from the pack"
            m, c, eps, bg = stray[a][:4]
        g[a] = (1 - eps) * (n - m.T @ (1 / ((1 - eps) * (m @ h0[a]) + c)))
        sg = np.sqrt(np.diagonal(st["cov"][idx], axis1=1, axis2=2))
        F = 1e-3 * n * np.eye(K * K)  # DYNAMITE's own ridge (fitstat_pm.default_delta)
        for i in np.array_split(np.argsort(sg.sum(1)), min(5, n)):
            B = np.kron(blur(e, sg[i, 0].mean()), blur(e, sg[i, 1].mean()))
            F += len(i) * (1 - eps) ** 2 * (B.T / ((1 - eps) * (B @ h0[a]) + bg(sg[i].mean(0)))) @ B
        Lt[a] = np.linalg.cholesky(F).T
    return Lt, g, h0


def stray_check():
    """Fixed weights, truth histograms: HST Delta(IMBH - null) at R < 30 arcsec without stray stars, with them modelled, and ignored."""
    st, members = t4.hst_stars()
    h = [np.maximum(np.load(t4.HERE / f"truth/truth_{t}.npz")["h_hst_pm"], 0) for t in asimov.PAIR]
    h = [x / x.sum(1, keepdims=True) for x in h]
    for pack in ("G_imbh_s0", "G_imbh_s1", "G_null_s0", "G_null_s1"):
        with np.load(asimov.OUT / "packs" / pack / "hst_veldist_pm_2dhist.npz") as z:
            z = {k: z[k] for k in z.files}
        rad = np.hypot(z["xbin"], z["ybin"])
        for tag, s in (("clean", None), ("modelled", stray_stars(pack, z, st, members)), ("ignored", stray_stars(pack, z, st, members, model=False))):
            Lt, g, h0 = linked_terms(z, st, members, s, np.flatnonzero(rad < 30))
            q = np.array([[((L @ x) ** 2).sum() + 2 * gg @ x for L, gg, x in zip(Lt, g, y - h0, strict=True)] for y in h])
            d = q[0] - q[1]
            print(f"{pack} {tag}: Delta <10 {d[rad < 10].sum():+.1f}  10-30 {d[(rad >= 10) & (rad < 30)].sum():+.1f}  R<30 {d[rad < 30].sum():+.1f}", flush=True)


def bright_scan():
    """B1 forecast: HST chi2 of the wrong and the right model of the asiownB fits (weights fixed) for brighter star samples."""
    from astropy.table import Table

    for t in asimov.PAIR:
        h = {}
        for d in (OUT / f"resolve/asiownB_A_{t}_prod").iterdir():
            if (d / "hst_h.npy").exists():
                m = float(Table.read(d / "NGC5139_output/all_models.ecsv")["m-bh"][0])
                h["imbh" if m > 1e4 else "null"] = np.load(d / "hst_h.npy")
        assert len(h) == 2, h.keys()
        with np.load(asimov.OUT / f"packs/A_{t}_prod/hst_veldist_pm_2dhist.npz") as z:
            z = {k: z[k] for k in ("xbin", "ybin", "vxrange")}
        rad = np.hypot(z["xbin"], z["ybin"])
        for sel in ("cut18.0", "cut18.5", "cut19.0", "cut19.5", "cut20.0", "prod"):
            st, members = t4.hst_stars(sel)
            Lt, _, x = asimov_terms(z, st, members, np.load(t4.HERE / f"truth/truth_{t}.npz")["h_hst_pm"])
            q = {k: np.array([((L @ e) ** 2).sum() for L, e in zip(Lt, v - x, strict=True)]) for k, v in h.items()}
            gap = (q["imbh"] - q["null"]) * (1 if t == "null" else -1)
            print(f"truth {t} {sel}: stars {sum(map(len, members))}, R<30 {sum(len(i) for i, r in zip(members, rad) if r < 30)}; right model better by <10 {gap[rad < 10].sum():.1f}  R<30 {gap[rad < 30].sum():.1f}  all {gap.sum():.1f}", flush=True)


def asimov_terms(z, st, members, h, floor=1e-3):
    """Noise-free full-covariance terms: Q = (x - h)' F (x - h), F the expected information at the truth pooled over 30 neighbours."""
    from scipy.spatial import cKDTree

    w = np.array([len(i) for i in members], float)
    h = h / h.sum(1, keepdims=True)
    h0 = np.stack([w[j] @ h[j] / w[j].sum() for j in cKDTree(np.stack([z["xbin"], z["ybin"]], 1)).query(np.stack([z["xbin"], z["ybin"]], 1), 31)[1][:, 1:]])
    h0 = np.maximum(h0, 0) * (1 - floor) + floor / K**2  # orbit-sum truths have empty cells even after pooling
    e = np.linspace(-float(z["vxrange"]), float(z["vxrange"]), K + 1)
    Lt = np.zeros((len(h), K * K, K * K))
    for a, idx in enumerate(members):
        sg = np.sqrt(np.diagonal(st["cov"][idx], axis1=1, axis2=2))
        F = 1e-3 * len(idx) * np.eye(K * K)
        for i in np.array_split(np.argsort(sg.sum(1)), min(5, len(idx))):
            B = np.kron(blur(e, sg[i, 0].mean()), blur(e, sg[i, 1].mean()))
            F += len(i) * (B.T / (B @ h0[a])) @ B
        Lt[a] = np.linalg.cholesky(F).T
    return Lt, np.zeros_like(h), h


def hst_q(R, cfg, Lt, g, h):
    """Q (+ a constant equal for all models) per HST aperture of a solved model (model histogram x mass ratio, as fitted), captured in the Grid v3 audit contractor."""
    import decomp_test1 as D

    got, suite = {}, D.exact_star_nll_suite

    def spy(mm, h_norm, m_ratio):
        got[next(k for k, v in D._G["star_meta"].items() if v is mm)] = np.array(h_norm, float) * np.array(m_ratio, float)[:, None]
        return suite(mm, h_norm, m_ratio)

    D.exact_star_nll_suite = spy
    try:
        R.decompose(cfg, 0)
    except AssertionError as err:  # the contractor compares with the pack's own errors, which this mode replaces
        if "kinchi2 mismatch" not in str(err):
            raise
        print("contractor chi2 differs as expected:", str(err)[:120], flush=True)
    finally:
        D.exact_star_nll_suite = suite
    np.save(cfg.parent / "hst_h.npy", got["hst_pm"])  # for floor_scan.py
    return np.array([((L @ d + np.linalg.solve(L.T, b)) ** 2).sum() for L, b, d in zip(Lt, g, got["hst_pm"] - h, strict=True)])


EPS = 1e-4  # flat background fraction (0.01 biases Delta by +40, doc 24)


def poisson_terms(c, A, h):
    """Second-order terms of P(h) = 2 sum(mu - c ln mu), mu = A ((1 - EPS) h + EPS/K^2), at h: (Lt, g, P)."""
    mu = A @ ((1 - EPS) * h + EPS / K**2 * h.sum())
    J = (1 - EPS) * A + EPS / K**2 * A.sum(1, keepdims=True)
    F = (J.T / mu) @ J + 1e-3 * c.sum() * np.eye(K * K)
    return np.linalg.cholesky(F).T, J.T @ (1 - c / mu), 2 * float((mu - c * np.log(mu)).sum())


def star_counts(z, st, members):
    """Observed star counts [ap, cell] and summed error blur [ap, cell, cell] in the frame of the pack (x-East)."""
    e = np.linspace(-float(z["vxrange"]), float(z["vxrange"]), K + 1)
    obs = z["obs"] * [1, -1]
    c, A = np.zeros((len(members), K * K)), np.zeros((len(members), K * K, K * K), np.float32)
    for a, idx in enumerate(members):
        c[a] = np.histogram2d(obs[idx, 0], obs[idx, 1], bins=[e, e])[0].ravel()
        sg = np.sqrt(np.diagonal(st["cov"][idx], axis1=1, axis2=2))
        for i in np.array_split(np.argsort(sg.sum(1)), min(5, len(idx))):
            A[a] += len(i) * np.kron(blur(e, sg[i, 0].mean()), blur(e, sg[i, 1].mean()))
    return c, A


class WorkingSet:
    """Stands in for weight_solvers.AdmmNonNegSolver: same QP, solved by _qp_gram. The Gram problem is kept for retries."""

    keep = None
    save_gram = True

    def __init__(self, P, q, eq_coeff, eq_rhs, *, chi2_scale, ridge_shift, polish_tol, logger, **_):
        from dynamite import _qp_gram

        P.flat[:: len(q) + 1] -= ridge_shift  # the solver takes the ridge separately
        if self.save_gram:
            np.save(self.keep.with_suffix(".P.npy"), P)
        np.savez(self.keep.with_suffix(".npz"), q=q, a=eq_coeff, m=eq_rhs, scale=chi2_scale, ridge=ridge_shift)
        for add in (1000, 500, 250, -1):  # orbits added per round: the default (-1, up to 4000) cycled in 3 of 11 independent-library fits
            r = _qp_gram.solve_gram_wseqp(
                _qp_gram.WseqpProblem(P=P, q=q, d_reg=ridge_shift, eq_coeff=eq_coeff, eq_rhs=eq_rhs, chi2_scale=chi2_scale),
                _qp_gram.WseqpConfig(tol=polish_tol, max_rounds=200, max_add=add),
            )
            logger.info(f"working set: {add=} {r.certified=} {r.gap=:.3e} {r.rounds=} {r.nnz=} {r.max_support=} {r.elapsed_s=:.0f}")
            if r.certified:
                break
        else:
            np.save(self.keep.with_suffix(".P.npy"), P)  # keep the problem for diagnosis
        np.save(self.keep.with_suffix(".x.npy"), r.x)
        self.beta, self.iterations, self.elapsed, self.polish_gap = r.x, r.rounds, r.elapsed_s, r.gap
        self.success = self.polished = r.certified
        self.status = "optimal" if r.certified else "unknown"
        self.rho = self.r_pri = self.r_dual = 0.0
        self.polish_enabled, self.polish_attempts = True, 1


def true_masses(name):
    """Intrinsic masses of a truth model: its Grid v3 weights times its orbit library. Checked against truth_<name>.npz."""
    sys.path[:0] = [str(t4.W / "dynamite_analysis-prod"), str(t4.W / "dynamite-prod")]
    import dynamite as dyn
    import resolve_t3 as R
    from astropy.table import Table

    R.HERE = OUT
    dirs = [str(d).strip().rstrip("/").replace("/", "_") for d in R.load_table()["directory"]]
    cfg = R.link_original(dirs.index(asimov.PAIR[name]))
    c = dyn.config_reader.Configuration(str(cfg), reset_logging=True, user_logfile=str(OUT / f"masses_{name}"), reset_existing_output=False)
    model = c.all_models.get_model_from_row(0)
    w = np.asarray(Table.read(f"{model.directory}/orbit_weights.ecsv")["weights"], float)
    lib = dyn.orblib.LegacyOrbitLibrary(config=c, mod_dir=model.directory_noml, parset=model.parset)
    lib.read_vel_histograms(kin_sets=[0])
    m = np.tensordot(w, np.asarray(lib.intrinsic_masses, float), 1)
    prj = w @ np.asarray(lib.projected_masses[0], float)
    np.savez(OUT / f"masses_{name}.npz", intrinsic=m, prj0=prj)
    print("masses", name, "sum w", w.sum(), "sum intrinsic", m.sum(), "shape", m.shape, "prj0 sum", prj.sum(), flush=True)


_LIB_MODEL_ORDER = {
    "a5_lib": ("imbh", "null"),
    "a5_lib4": ("ext2", "ext7"),
    "a5_lib5": ("riv2", "riv4"),
    "a5_lib8": ("m15", "m27", "m55", "m75"),
    "a5_lib9": ("c00", "c15", "c27", "c39", "c55", "c75"),
}


def _select_lib_row(tbl, model, new_lib, real, any_lib):
    """Select the exact row index in ``all_models.ecsv`` for ``model``."""
    if real or any_lib:
        dirs = [str(d).strip().rstrip("/") for d in tbl["directory"]]
        m_str = str(model).strip().rstrip("/")
        if m_str in dirs:
            return dirs.index(m_str)
        idx = int(model)
        if 0 <= idx < len(tbl):
            return idx
        matches = [i for i, d in enumerate(dirs) if d.startswith(f"orblib_000_{idx:03d}/")]
        if len(matches) == 1:
            return matches[0]
        msg = f"Model {model!r} not found in all_models.ecsv ({len(tbl)} rows)"
        raise IndexError(msg)
    if new_lib in _LIB_MODEL_ORDER:
        return _LIB_MODEL_ORDER[new_lib].index(model)
    return 0


def _collect_terms_files(mode, base, pack, model, mock, own, pdir, prev_wf=None):
    """Return input term / data files that determine this refit's objective."""
    files = []
    if mode.endswith("fullreal") and not mock:
        files.extend(OUT / f"full_terms_{name}.npz" for name in ("gaia", "muse", "rvs"))
    if base == "real":
        tpack = f"mock_{mock[1]}" if mock else "real"
        files.extend(OUT / f"eta_terms_{tpack}_{g}.npz" for g in range(2))
        if mock and (OUT / f"mock_{mock[1]}.npz").exists():
            files.append(OUT / f"mock_{mock[1]}.npz")
    elif base in ("eta", "eta2"):
        files.extend(OUT / f"eta_terms_{pack}_{g}.npz" for g in range(2))
        if base == "eta2":
            files.append(OUT / f"etaownB_{pack}_{model}.json")
    elif base == "asi":
        files.extend([pdir / "hst_veldist_pm_2dhist.npz", t4.HERE / "truth" / f"truth_{pack.split('_')[1]}.npz"])
    elif base.startswith("pois"):
        files.extend([pdir / "hst_veldist_pm_2dhist.npz", t4.HERE / "mocks" / pack[2:] / "mock_stars.npz"])
        if prev_wf is not None:
            files.append(prev_wf)
    else:
        files.append(pdir / "hst_veldist_pm_2dhist.npz")
    if own:
        name = pack.split("_")[1]
        files.extend([t4.HERE / f"truth/truth_{name}.npz", OUT / f"masses_{name}.npz"])
        if mode.endswith("D"):
            files.append(OUT / f"mass_shift_{name}.npz")
    return files


def _compute_input_hash(mode, pot_path, orblib_settings, terms_files):
    """SHA-256 digest of (terms files, parameters_pot.in, orblib_settings, mode)."""
    h = hashlib.sha256()
    h.update(json.dumps({"mode": mode, "orblib_settings": orblib_settings}, sort_keys=True).encode())
    for label, path in [("pot", Path(pot_path)), *[(p.name, Path(p)) for p in sorted({Path(x) for x in terms_files})]]:
        h.update(f"\0{label}\0".encode())
        with path.open("rb") as fh:
            while chunk := fh.read(4 << 20):
                h.update(chunk)
    return h.hexdigest()


def run(mode, pack, model):
    new_lib = {"B": "a5_lib", "G": "a5_lib", "C": "a5_lib2" if model == "imbh" else "a5_lib3", "E": "a5_lib4", "F": "a5_lib5", "H": "a5_lib8", "J": "a5_lib9"}.get(mode[-1])
    own, real = "own" in mode, mode.endswith("real")
    if real:
        new_lib = pack
    any_lib = ":" in model  # MODEL LIB:ROW, doc 25 R1-6
    if any_lib:
        new_lib, model = model.split(":")
    base = mode.removesuffix("J").removesuffix("H").removesuffix("G").removesuffix("F").removesuffix("E").removesuffix("B").removesuffix("C").removesuffix("D").removesuffix("own")
    mock = re.fullmatch(r"mock_(\w+)real", mode)  # doc 25, R3-6: HST stars of mock_refit.py and the mass terms
    base = "real" if mock else {"controlreal": "control", "fullreal": "real", "etafullreal": "real", "hstreal": "real", "e2fullreal": "real", "e05fullreal": "real"}.get(mode, base)
    model_key = str(model).strip().rstrip("/").replace("/", "_")
    f = OUT / f"{mode}_{pack}_{new_lib + '_' if any_lib else ''}{model_key}.json"
    sys.path[:0] = [str(t4.W / "dynamite_analysis-prod"), str(t4.W / "dynamite-prod")]  # unified dynamite master (includes native 1D+2D full covariance & hash guards)
    import resolve_t3 as R
    import yaml

    t0 = time.perf_counter()
    pdir = asimov.OUT / "packs" / pack
    if real:  # the cored libraries have the production pack plus their remnant profile
        pdir = p if (p := t4.HERE / new_lib / "part0/input").exists() else t4.PROD_PACK
    R.HERE = OUT
    tag = f"{mode}_{pack}{'_' + new_lib if any_lib else ''}"
    R.PACKS = {tag: pdir}
    if new_lib:  # doc 24 test A5: same potentials, independent orbit libraries (a5_library.py)
        R.G3_CFG, R.G3_OUT = t4.HERE / new_lib / "part0/config.yaml", t4.HERE / new_lib / "part0/NGC5139_output"

        def load_new():
            t = R.Table.read(R.G3_OUT / "all_models.ecsv")
            t["grid_v3_row"] = -1
            return t

        R.load_table = load_new
        tbl = R.load_table()
        row = _select_lib_row(tbl, model, new_lib, real, any_lib)
    else:
        tbl = R.load_table()
        dirs = [str(d).strip().rstrip("/").replace("/", "_") for d in tbl["directory"]]
        row = dirs.index(asimov.PAIR[model])
    pois, w0, prev_wf, info = base.startswith("pois"), None, None, {"P": 0.0, "const": 0.0}
    if pois:
        k = int(base[4:])
        prev = OUT / "resolve" / f"{'wseqp' if k == 1 else f'pois{k - 1}'}own_{pack}" / asimov.PAIR[model]
        (prev_wf,) = prev.glob("NGC5139_output/models/*/*/orbit_weights.ecsv")
    orb_dir = str(tbl["directory"][row]).strip().rstrip("/").split("/")[0]
    pot_path = R.G3_OUT / "models" / orb_dir / "infil/parameters_pot.in"
    orblib_settings = yaml.safe_load(R.G3_CFG.read_text()).get("orblib_settings", {})
    terms_files = _collect_terms_files(mode, base, pack, model, mock, own, pdir, prev_wf=prev_wf)
    input_hash = _compute_input_hash(mode, pot_path, orblib_settings, terms_files)
    if f.exists() and not os.environ.get("REDO"):  # REDO=1: repeat the evaluation
        existing = json.loads(f.read_text())
        old_hash = existing.get("input_hash")
        if old_hash != input_hash:
            msg = (
                f"Input hash mismatch for {f}: stored={old_hash!r} != current={input_hash!r}; "
                "refusing to silently reuse stale JSON (remove stale file or set REDO=1)."
            )
            raise RuntimeError(msg)
        return
    import dynamite as dyn

    full = {}  # {set: (Lt, target)} with unit mass per aperture
    if mode.endswith("fullreal") and not mock:
        for name, kin in (("gaia", "gaia_pm"), ("muse", "veldist"), ("rvs", "rvs")):
            with np.load(OUT / f"full_terms_{name}.npz") as z:
                full[kin] = z["Lt"], z["target"]
    if pois:
        from astropy.table import Table

        w0 = np.asarray(Table.read(prev_wf)["weights"], float)
        with np.load(pdir / "hst_veldist_pm_2dhist.npz") as z, np.load(t4.HERE / "mocks" / pack[2:] / "mock_stars.npz") as s:
            terms = star_counts({"vxrange": z["vxrange"], "obs": s["hst_obs"]}, *t4.hst_stars())
    elif base == "asi":
        with np.load(pdir / "hst_veldist_pm_2dhist.npz") as z, np.load(t4.HERE / "truth" / f"truth_{pack.split('_')[1]}.npz") as t:
            terms = asimov_terms({k: z[k] for k in ("xbin", "ybin", "vxrange")}, *t4.hst_stars("cut18.5" if mode.endswith("G") else "prod"), t["h_hst_pm"])
    elif base == "real":
        import eta_groups

        terms = eta_groups.Terms(f"mock_{mock[1]}" if mock else "real").solver_terms(-0.10 if mode == "etafullreal" else 0.0)  # doc 25, R3-3
    elif base in ("eta", "eta2"):
        import eta_groups

        eta = eta_groups.Terms(pack)
        shift = json.loads((OUT / f"etaownB_{pack}_{model}.json").read_text())["decomp"]["d"] if base == "eta2" else 0.0
        terms = eta.solver_terms(shift)
    elif base != "control":
        with np.load(pdir / "hst_veldist_pm_2dhist.npz") as z:
            z, hs = {k: z[k] for k in z.files}, t4.hst_stars()
            terms = linked_terms(z, *hs, stray_stars(pack, z, *hs, model=base == "stray") if base in ("stray", "ignor") else None)
        print(f"terms built {time.perf_counter() - t0:.0f}s", flush=True)
    else:
        terms = None

    prepare = dyn.weight_solvers.NNLS._prepare_kinematic_block

    def prepare_linked(self, kins, orb_veldist, tmp, prj, ap0=0):
        """HST rows -> Lt h / mass against Lt h0 - Lt^-T g, unit errors: |row w - target|^2 = Q(h) + const (same for all models)."""
        nonlocal terms
        obs, err, orb = prepare(self, kins, orb_veldist, tmp, prj, ap0)
        if (mock or mode == "hstreal") and kins.name != "hst_pm":  # doc 25, R3-2c: HST alone (and the mass terms)
            return np.zeros_like(obs), err, np.zeros_like(orb)
        if kins.name in full:
            L, target = full[kins.name]
            n_a = orb.shape[1]
            out = np.empty(orb.shape, dtype=np.float64)
            for a in range(n_a):
                out[:, a] = (orb[:, a].reshape(len(orb), -1) @ (L[ap0 + a].T / prj[a])).reshape(out[:, a].shape)
            return target[ap0 : ap0 + n_a].ravel(), np.ones(target[ap0 : ap0 + n_a].size), out
        if kins.name != "hst_pm":
            return obs, err, orb
        if terms is None:  # control
            o, s = (np.asarray(x, float).reshape(-1, K * K) for x in kins.get_observed_values_and_uncertainties(self.settings))
            terms = (np.divide(1.0, s, out=np.zeros_like(s), where=s != 0), np.zeros_like(o), o)
        n_o, n_a = orb.shape[:2]
        out, tgt = np.empty(orb.shape, dtype=np.float64), np.empty((n_a, K * K))
        for a in range(n_a):
            if pois:
                h0 = w0 @ (orb[:, a].reshape(n_o, -1) / prj[a])
                L, g, P = poisson_terms(terms[0][ap0 + a], terms[1][ap0 + a].astype(float), h0)
                y = np.linalg.solve(L.T, g)
                info["P"] += P
                info["const"] += float(y @ y)
            else:
                L, g, h0 = (t[ap0 + a] for t in terms)
            L = np.diag(L) if base == "control" else L
            tgt[a] = L @ h0 - (np.linalg.solve(L.T, g) if base != "control" else 0)
            out[:, a] = (orb[:, a].reshape(n_o, -1) @ (L.T / prj[a])).reshape(out[:, a].shape)
        return tgt.ravel(), np.ones(tgt.size), out

    dyn.weight_solvers.NNLS._prepare_kinematic_block = prepare_linked
    mf = not pois and base != "wseqp"  # matrix-free solver, ~10x faster (doc 25, R1-4); pois needs the weights of the last step in the old path
    dyn.weight_solvers.NNLS.pm_linear_terms = {}
    if mf and terms is not None:
        pm_terms = {
            "hst_pm": (terms[0], np.stack([L @ h - np.linalg.solve(L.T, g) for L, g, h in zip(*terms, strict=True)])),
            **{k: v for k, v in full.items() if k == "gaia_pm"},
        }
        if mock or mode == "hstreal":  # 2D PM sets bypass _prepare_kinematic_block under mf; zero gaia_pm kinematics while keeping projected masses
            with np.load(pdir / "gaia_veldist_pm_2dhist.npz") as gz:
                gshape = gz["PM_2dhist"].shape
            n_ap, nc = int(gshape[0]), int(np.prod(gshape[1:]))
            pm_terms["gaia_pm"] = (np.zeros((n_ap, nc, nc), dtype=np.float64), np.zeros((n_ap, nc), dtype=np.float64))
        dyn.weight_solvers.NNLS.pm_linear_terms = pm_terms
    if own:
        name = pack.split("_")[1]
        z, m = np.load(t4.HERE / f"truth/truth_{name}.npz"), np.load(OUT / f"masses_{name}.npz")
        masses = dyn.weight_solvers.NNLS.get_observed_mass_constraints

        def own_masses(self):
            masses(self)
            names = [k.name for k in self.system.get_unique_triaxial_visible_component().kinematic_data]
            ratio = np.concatenate([z[f"mratio_{k}"] for k in names])
            assert np.allclose(m["prj0"], self.projected_masses[: len(m["prj0"])] * z[f"mratio_{names[0]}"], rtol=1e-3)
            real = np.asarray(self.intrinsic_masses, float)
            assert m["intrinsic"].size == real.size
            self.projected_masses = self.projected_masses * ratio
            self.intrinsic_masses = m["intrinsic"].reshape(real.shape) * real.sum() / m["intrinsic"].sum()
            if mode.endswith("D"):  # A7: targets as if the density were wrong by new/old
                d = np.load(OUT / f"mass_shift_{name}.npz")
                self.projected_masses = self.projected_masses * d["projected"]
                self.intrinsic_masses = self.intrinsic_masses * d["intrinsic"].reshape(real.shape)
                self.intrinsic_masses *= real.sum() / self.intrinsic_masses.sum()
            self.logger.info(f"own masses: projected ratio {ratio.min():.4f}-{ratio.max():.4f}")

        dyn.weight_solvers.NNLS.get_observed_mass_constraints = own_masses
    if own or real or mode == "wseqp":
        (OUT / "gram").mkdir(parents=True, exist_ok=True)
        WorkingSet.keep = OUT / "gram" / (f"own_{base}{'G' if mode.endswith('G') else ''}_{pack}_{new_lib + '_' if any_lib else ''}{model}" if own else f"{pack}_{model}")
        WorkingSet.save_gram = not (own or real)
        dyn.weight_solvers.AdmmNonNegSolver = WorkingSet
    write = R.write_config

    def write_config(out, run_dir, p):
        c = write(out, run_dir, p)
        y = yaml.safe_load(c.read_text())
        y["weight_solver_settings"].update({"nnls_solver": "mf_wseqp", "mf_wseqp_max_rounds": 100} if mf else {"nnls_solver": "admm", "admm_polish_gap": 1e-6})
        for k in ("lum_intr_rel_err", "sb_proj_rel_err", "intrinsic_shell_rel_err", "intrinsic_polar_floor_rel"):  # doc 25, R3-4
            y["weight_solver_settings"][k] *= {"e2fullreal": 2.0, "e05fullreal": 0.5}.get(mode, 1.0)
        c.write_text(yaml.safe_dump(y, sort_keys=False))
        return c

    R.write_config = write_config
    cfg = R.solve(row, tag, dyn, input_hash=input_hash)
    dec = R.decompose(cfg, 0) if base == "control" else None  # chi2 by data set and radius
    s = json.loads((cfg.parent / "solved.json").read_text())
    if mode == "controlreal":
        want = float(R.load_table()["kinchi2"][row])
        assert abs(s["kinchi2"] - want) < 1, (s["kinchi2"], want)
    if base in ("wseqp", "stray", "ignor", "eta", "eta2") and own or base == "asi" or base == "real":
        q = hst_q(R, cfg, *terms)
        with np.load(pdir / "hst_veldist_pm_2dhist.npz") as z:
            r = np.hypot(z["xbin"], z["ybin"])
        dec = {"hst_q": {k: float(q[(r >= a) & (r < b)].sum()) for k, a, b in (("<10", 0, 10), ("10-30", 10, 30), ("30-100", 30, 100), ("100-300", 100, 300), (">300", 300, 1e9))}}
        print("HST Q by radius", dec["hst_q"], "sum", q.sum(), flush=True)
    if base in ("eta", "eta2"):
        d, q30 = eta.fit_d(np.load(cfg.parent / "hst_h.npy"))
        dec.update(d=d, q30=q30, d_used=shift)
        print(f"eta shift used {shift:+.4f}, refitted {d:+.4f}, Q(R<30) + prior {q30:.2f}", flush=True)
    OUT.mkdir(exist_ok=True)
    ok = s["meta"]["certified"] if mf else s["meta"]["admm_converged"]
    (f if ok else f.with_suffix(".unconverged")).write_text(json.dumps({
        "mode": mode, "pack": pack, "model": model, "input_hash": input_hash,
        "solved": s, "poisson": info, "decomp": dec, "wall_s": time.perf_counter() - t0,
    }, indent=1))
    print(mode, pack, model, "kinchi2", s["kinchi2"], "chi2", s["chi2"], s["meta"], f"{time.perf_counter() - t0:.0f}s", flush=True)
    if not ok:
        sys.exit("NOT CONVERGED: result not used")


def read():
    for mode in ("control", "linked", "wseqp", "controlown", "controlownB", "controlownC", "controlownD", "asiown", "asiownB", "asiownG", "wseqpown", "wseqpownB", "strayownB", "ignorownB", "etaownB", "eta2ownB", "pois1own", "pois2own", "pois3own"):
        for p in ("A_imbh_prod", "A_null_prod") if mode.startswith(("controlown", "asiown")) else ("G_imbh_s0", "G_imbh_s1", "G_null_s0", "G_null_s1"):
            f = {m: OUT / f"{mode}_{p}_{m}.json" for m in asimov.PAIR}
            r = {m: json.loads(x.read_text()) for m, x in f.items() if x.exists()}
            for m, x in r.items() if mode != "control" else ():
                i = x["solved"]["meta"]
                print(f"{mode} {p} {m}: kinchi2 {x['solved']['kinchi2']:.4f} chi2 {x['solved']['chi2']:.4f} converged={i.get('certified', i.get('admm_converged'))} gap={i.get('admm_polish_gap')}")
            if mode == "wseqp" and "imbh" not in r and (OUT / f"linked_{p}_imbh.json").exists():  # certified by ADMM already
                r["imbh"] = json.loads((OUT / f"linked_{p}_imbh.json").read_text())
            for m, x in r.items() if mode == "control" else ():
                ref = json.loads((asimov.OUT / "results" / p / f"{asimov.PAIR[m]}.json").read_text())["solved"]
                print(f"control {p} {m}: kinchi2 {x['solved']['kinchi2']:.2f} vs mf {ref['kinchi2']:.2f}; chi2 {x['solved']['chi2']:.2f} vs {ref['chi2']:.2f}")
            if len(r) == 2 and mode.startswith("pois"):
                q = {m: x["solved"]["kinchi2"] - x["poisson"]["const"] + x["poisson"]["P"] for m, x in r.items()}
                step = {m: x["solved"]["kinchi2"] - x["poisson"]["const"] for m, x in r.items()}
                print(f"{mode} {p}: IMBH-null kinematic {q['imbh'] - q['null']:+.1f}  at expansion {r['imbh']['poisson']['P'] - r['null']['poisson']['P']:+.1f} (HST only)  step {step}")
            elif len(r) == 2 and mode.startswith("eta"):
                x = [r[m]["decomp"] for m in ("imbh", "null")]
                print(f"{mode} {p}: R<30 IMBH-null with eta fitted {x[0]['q30'] - x[1]['q30']:+.1f}; eta shift imbh {x[0]['d_used']:+.3f} -> {x[0]['d']:+.3f}, null {x[1]['d_used']:+.3f} -> {x[1]['d']:+.3f}")
            elif len(r) == 2:
                q = [(r[m].get("decomp") or {}).get("hst_q") for m in ("imbh", "null")]
                if all(q):
                    d = {k: q[0][k] - q[1][k] for k in q[0]}
                    print(f"{mode} {p}: HST by radius", {k: round(v, 1) for k, v in d.items()}, f"R<30 {d['<10'] + d['10-30']:+.1f}")
                print(f"{mode} {p}: IMBH-null kinematic {r['imbh']['solved']['kinchi2'] - r['null']['solved']['kinchi2']:+.1f}  with mass {r['imbh']['solved']['chi2'] - r['null']['solved']['chi2']:+.1f}")


if __name__ == "__main__":
    if sys.argv[1] == "read":
        read()
    elif sys.argv[1] == "straycheck":
        stray_check()
    elif sys.argv[1] == "brightscan":
        bright_scan()
    elif sys.argv[1] == "masses":
        true_masses(sys.argv[2])
    else:
        run(*sys.argv[1:4])
