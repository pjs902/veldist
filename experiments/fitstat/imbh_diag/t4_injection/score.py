#!/usr/bin/env python3
"""D of refitted models (mode fullreal) for the observed HST stars at R < 30": extra -2 ln L against a reference model, with star noise.

Replaces real_scan.score / density_read for new results (doc 26, faults 3 to 7):
- raw proper motions (the local correction adds noise shared by neighbours; at R < 30" the raw means show no trend);
- model density smooth inside the velocity cells (spline through the cumulative histogram), kept within a factor 2 of the flat cell;
- a faster faint star is scored by dividing its velocity by its factor, so no histogram is stretched;
- each star is scored alone: D does not depend on the other models of the list.
Weights stay fixed at the refit; the refits use the corrected motions.

Usage: run_relinked.sh score LIB:ROW ... [/ LIB:ROW ...]     one group per start grid, first model = reference, same models in the same order
                                                             LIB:ROW@MODE for another refit mode than fullreal
       run_relinked.sh score check
"""
import json
import sys

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import erf

import eta_groups as E
import t4
from equip_scan import ETA_SD
from potfile import R, inside, read_pot

GRID_KEYS = ("nE", "nI2", "nI3", "random_seed")

CUTS, CENTRES, FLOOR = (18.5, 19.5), (0.0, -0.075), E.STRAY
DS = np.linspace(-0.30, 0.15, 19)
K = E.K


def smooth_rows(v, cov, f, e):
    """Density at each star per unit cell mass, as two factors per quadrature node: [(weight, bx, by)], and the same for flat cells."""
    half, u = e[-1], v / f[:, None]
    basis = CubicSpline(e, np.vstack([np.zeros(K), np.tril(np.ones((K, K)))]), bc_type="clamped").derivative()
    L = np.linalg.cholesky(cov) / f[:, None, None]
    x, w = np.polynomial.hermite_e.hermegauss(3)
    nodes = []
    for a, wa in zip(x, w / w.sum()):
        for b, wb in zip(x, w / w.sum()):
            p = u + L @ np.array([a, b])
            bx, by = (basis(np.clip(q, -half, half)) * (np.abs(q) < half)[:, None] for q in p.T)
            nodes.append((wa * wb, bx, by))
    s = np.sqrt(cov[:, [0, 1], [0, 1]]) / f[:, None]
    flat = [np.diff(0.5 * erf((e - u[:, [j]]) / (s[:, [j]] * 2**0.5)), axis=1) / (e[1] - e[0]) for j in (0, 1)]
    return nodes, flat


def log_density(v, cov, f, h, e, floor=FLOOR):
    """ln p [star, model] for the histograms h [model, K, K] (mass per cell, sum 1)."""
    nodes, flat = smooth_rows(v, cov, f, e)
    def mean(bx, by):
        return np.einsum("si,mij,sj->sm", bx, h, by, optimize=True)
    p0 = np.maximum(mean(*flat), 1e-300)
    p = np.clip(sum(w * mean(bx, by) for w, bx, by in nodes), 0.5 * p0, 2 * p0) / f[:, None] ** 2
    return np.log((1 - floor) * p + floor / (2 * e[-1]) ** 2)


def ring_stars(raw=True, r0=0.0, r1=E.R_CORE, cut=CUTS[-1], velocity=None):
    """Stars of the apertures at r0 <= R < r1 brighter than cut: velocity (x-East), covariance, aperture, magnitude, eta_0, ln mass ratio. velocity: x-East velocities of all stars instead of the observed ones."""
    import build_t3_pack as B
    from astropy.table import Table
    from veldist.calibration2d import KMS_PER_MASYR

    st, members, mag, _, eta, lnm = E.star_table()
    v, cov = np.stack([st["pm1"], st["pm2"]], 1), st["cov"].copy()
    if raw:
        t, rot, rows, pa = Table.read(B.ASTRO, memmap=True), Table.read(B.ADDBACK, memmap=True), np.flatnonzero(B.selection_mask("prod")), np.radians(B.R0.PA_KIN)
        J = np.array([[-np.sin(pa), np.cos(pa)], [-np.cos(pa), -np.sin(pa)]]) * KMS_PER_MASYR
        def get(tab, *names):
            return np.stack([np.asarray(tab[c], float)[rows] for c in names], 1)
        v = (get(t, "pmra", "pmdec") * [-1, 1] + get(rot, "d_pmx_west", "d_pmy_north")) @ J.T  # the rotation of the cluster is added as in the packs
        cov = np.einsum("ij,sj,kj->sik", J, get(t, "pmra_err", "pmdec_err") ** 2, J)
    if velocity is not None:
        v = velocity * [1, -1]
    with np.load(t4.PROD_PACK / "hst_veldist_pm_2dhist.npz") as z:
        r, half = np.hypot(z["xbin"], z["ybin"]), float(z["vxrange"])
    core = np.flatnonzero((r >= r0) & (r < r1))
    i = np.concatenate([members[a][mag[members[a]] < cut] for a in core])
    ap = np.repeat(core, [(mag[members[a]] < cut).sum() for a in core])
    return v[i] * [1, -1], cov[i] * [[1, -1], [-1, 1]], ap, mag[i], eta[i], lnm[i], np.linspace(-half, half, K + 1)


def star_lnl(stars, hs, floor=FLOOR):
    """ln p [star, model, d]."""
    v, cov, ap, _, eta, lnm, e = stars
    out = np.zeros((len(v), len(hs), len(DS)))
    for a in np.unique(ap):
        s = ap == a
        h = np.stack([np.maximum(x[a], 0).reshape(K, K) for x in hs])
        h /= h.sum((1, 2), keepdims=True)
        for k, d in enumerate(DS):
            out[s, :, k] = log_density(v[s], cov[s], E.factors(eta[s], lnm[s], d), h, e, floor)
    return out


def profile_d(ll, centre):
    """min over the eta shift of ll + prior (parabola through the three lowest points), and the shift."""
    q = ll + ((DS - centre) / ETA_SD) ** 2
    i = np.clip(q.argmin(-1), 1, len(DS) - 2)[..., None]
    a, b, c = (np.take_along_axis(q, i + s, -1)[..., 0] for s in (-1, 0, 1))
    u = np.clip((a - c) / np.maximum(2 * (a - 2 * b + c), 1e-9), -1, 1)
    return b + u * (c - a) / 2 + u**2 * (a - 2 * b + c) / 2, DS[i[..., 0]] + u * (DS[1] - DS[0])


def d_table(lnl, use, centre, n_boot=400):
    """D against model 0 [model], its bootstrap error over the stars, eta shift."""
    x = -2 * lnl[use]
    q, d = profile_d(x.sum(0), centre)
    w = np.random.default_rng(1).multinomial(len(x), np.full(len(x), 1 / len(x)), n_boot).astype(float)
    b = profile_d(np.einsum("bs,smd->bmd", w, x, optimize=True), centre)[0]
    return q - q[0], (b - b[:, :1]).std(0), d


def _start_grid(name):
    """Return (nE, nI2, nI3, random_seed) from part0/config.yaml if present, else None."""
    lib = name.partition("@")[0].split(":")[0]
    cfg = t4.HERE / lib / "part0/config.yaml"
    if not cfg.exists():
        return None
    import yaml

    oset = yaml.safe_load(cfg.read_text()).get("orblib_settings", {})
    return tuple(oset.get(k) for k in GRID_KEYS)


def _model_meta(lib, row_i):
    """Return ``(infil, rel_key, ml)`` for row ``row_i`` of ``lib``, preferring all_models.ecsv."""
    out_dir = t4.HERE / lib / "part0/NGC5139_output"
    am = out_dir / "all_models.ecsv"
    if am.exists():
        from astropy.table import Table

        tbl = Table.read(am)
        idx = int(row_i)
        if 0 <= idx < len(tbl):
            rel = str(tbl["directory"][idx]).strip().rstrip("/")
            orb_dir = rel.split("/")[0]
            infil = out_dir / "models" / orb_dir / "infil"
            ml_val = float(tbl["ml"][idx]) if "ml" in tbl.colnames else None
            if infil.exists():
                return infil, rel.replace("/", "_"), ml_val
    return next((out_dir / "models").glob(f"orblib_000_{int(row_i):03d}/infil")), None, None


def load(name):
    """HST histograms, and exact M/L, black hole, dark mass inside 20", kinematic and total misfit to all data."""
    name, _, mode = name.partition("@")
    (lib, i), mode = name.split(":"), mode or "fullreal"
    infil, rel_key, ml_val = _model_meta(lib, i)
    rdir = E.OUT / f"resolve/{mode}_{lib}"
    if rel_key is not None and (rdir / rel_key / "hst_h.npy").exists():
        f = rdir / rel_key / "hst_h.npy"
    else:
        (f,) = rdir.glob(f"orblib_000_{int(i):03d}_*/hst_h.npy")
    pot = read_pot(infil)
    b, s = pot.bh, inside(pot.remnants, pot, R)
    r = json.loads((E.OUT / f"{mode}_{lib}_{i}.json").read_text())["solved"]
    return np.load(f), (pot.ml if ml_val is None else ml_val, b, b + float(s[list(R).index(20)]), r["kinchi2"], r["chi2"])


def main():
    groups = [g.split() for g in " ".join(sys.argv[1:]).split("/")]
    assert len({len(g) for g in groups}) == 1 and len(groups[0]) > 1, __doc__
    stars, res = ring_stars(), []
    for names in groups:
        grids = [(n, g) for n in names if (g := _start_grid(n)) is not None]
        assert len({g for _, g in grids}) <= 1, f"Mixed start grids in one score group: {grids}"
        hs, info = zip(*map(load, names))
        assert len(groups) == 1 or not res or all(np.allclose(a[:2], b[:2], rtol=1e-6, atol=1e-6) for a, b in zip(info, res[0][1], strict=True)), "groups hold different models"
        res.append((names, info, star_lnl(stars, hs)))
    print("stars", [int((stars[3] < c).sum()) for c in CUTS])
    for cut in CUTS:
        for centre in CENTRES:
            all_d = []
            print(f"F814W < {cut}, prior centre {centre}: model, M/L, M_BH, dark < 20 arcsec, kinematics, total, D +- star noise, eta shift")
            for names, info, lnl in res:
                D, err, d = d_table(lnl, stars[3] < cut, centre)
                all_d.append(D)
                for n, y, a, b, c in zip(names, info, D, err, d):
                    print(f"  {n:12s} {y[0]:.2f} {y[1]:6.0f} {y[2]:7.0f} {y[3] - info[0][3]:+8.1f} {y[4] - info[0][4]:+8.1f} {a:+7.1f} +- {b:4.1f} {c:+.3f}", flush=True)
            if len(res) > 1:
                m, s = np.mean(all_d, 0), np.std(all_d, 0, ddof=1) / len(res) ** 0.5
                print("  mean over start grids: " + ", ".join(f"{n.split(':')[1]}: {a:+.1f} +- {b:.1f}" for n, a, b in zip(res[0][0], m, s)), flush=True)


def check():
    """Gaussian models: ln p must equal the exact convolution with error and speed factor, for errors far below and near a cell."""
    from scipy.special import ndtr

    e = np.linspace(-82.8, 82.8, K + 1)
    rng = np.random.default_rng(0)
    c = [np.diff(ndtr(e / s)) for s in (16.0, 19.0)]
    h = np.stack([np.outer(x, x) for x in c])
    for err in (0.2, 2.0, 5.0):
        v, f = rng.normal(0, 17, (4000, 2)), rng.uniform(1, 1.1, 4000)
        cov = np.tile(np.eye(2) * err**2, (4000, 1, 1))
        got = log_density(v, cov, f, h / h.sum((1, 2), keepdims=True), e, 0.0)
        var = np.stack([(f * s) ** 2 + err**2 for s in (16.0, 19.0)], 1)
        want = -((v**2).sum(1)[:, None]) / (2 * var) - np.log(2 * np.pi * var)
        diff = -2 * ((got - want)[:, 1] - (got - want)[:, 0]).sum()
        print(f"check error {err}: D wrong by {diff:+.2f} for 4000 stars, true D {-2 * (want[:, 1] - want[:, 0]).sum():+.1f}")
        assert abs(diff) < 1.0


if __name__ == "__main__":
    check() if sys.argv[1:] == ["check"] else main()
