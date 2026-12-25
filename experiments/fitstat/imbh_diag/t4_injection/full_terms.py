#!/usr/bin/env python3
"""Doc 25, test R2-5: full-covariance terms of the observed Gaia, MUSE and RVS stars for the refits (mode fullreal of resolve_linked.py).

Star rows and errors from the catalogues, in the order and frame (x-East) of the production pack; expansion point: the null model of Grid v3 (a fitted
model, the same for all refits). Checks: the rows are those of the pack (Gaia); the means are those of the pack histograms (MUSE, RVS); the quadratic
form gives the exact likelihood difference of two models. Writes linked_refit/full_terms_<set>.npz. Usage: run_relinked.sh fullterms
"""
import os
from pathlib import Path

import numpy as np

import t4
from veldist import fitstat as F
from veldist.veldist import precompute_design_matrix
from veldist.veldist2d import precompute_design_matrix_2d, setup_grid_2d

OUT, W = Path(os.environ.get("RL_OUT", str(t4.HERE / "linked_refit"))), t4.W


def gaia():
    import rebuild_gaia_pm_gg as G

    with np.load(t4.PROD_PACK / "gaia_veldist_pm_2dhist.npz") as z:
        pack = {k: z[k] for k in z.files}
    half, k = float(pack["vxrange"]), pack["PM_2dhist"].shape[1]
    bins = G.build_gaia_bin_data(*(W / "dr4std/inv/pm" / f for f in ("veldist_input_dr4.csv", "local_west_bins.dat", "local_west_std.npz")))[0]
    grid, sharp, rows, err = setup_grid_2d((0.0, 0.0), (2 * half, 2 * half), (k, k)), F.sharpen_matrix(k), [], []
    ap, ptr, worst = pack["PM_star_aperture"], pack["PM_star_indptr"], 0.0
    for a, b in enumerate(bins):  # x-West -> x-East: pm2 changes sign
        cov = b["cov"] * np.array([[1, -1], [-1, 1]])
        m = np.asarray(precompute_design_matrix_2d(b["pm1"], -b["pm2"], cov, grid), float)
        on = m.sum(1) >= 1e-3
        rows.append(m[on])
        err.append(np.sqrt(np.diagonal(cov, axis1=1, axis2=2))[on])
        i = np.flatnonzero(ap == a)
        assert len(i) == on.sum(), (a, len(i), on.sum())
        old = np.zeros_like(rows[-1])
        for j, s in enumerate(i):
            old[j, pack["PM_star_cell"][ptr[s]:ptr[s + 1]]] = pack["PM_star_mass"][ptr[s]:ptr[s + 1]]
        worst = max(worst, np.abs(rows[-1] @ sharp - old).max())
    print(f"gaia: largest difference of a row element from the pack {worst:.1e}", flush=True)
    assert worst < 1e-3
    return rows, err, np.linspace(-half, half, k + 1), 2


def los(name):
    from astropy.table import Table

    t = Table.read(t4.PROD_PACK / ("veldist_kinematics.ecsv" if name == "muse" else "rvs_veldist_kinematics.ecsv"))
    c, dv = np.asarray(t.meta["vcent"], float), float(t.meta["dv"])
    if name == "muse":
        bins = t4.muse_stars()[0]
    else:
        import build_rvs_los_pack as V

        cat = V.load_rvs_catalog(W / "dr4std/inv/rvs/rvs_in.csv", p_min=0.9, rmax_arcsec=2400.0)[0]
        x, y = -cat["x_west"].to_numpy(float), cat["y_north"].to_numpy(float)
        v = cat["RVel"].to_numpy(float) - V.lf.los_perspective_term(x, y)
        cat["v_final"] = v - V.lf.fit_systemic_velocity(x, y, v, cat["e_RVel"].to_numpy(float), n_rings=6).v_sys
        bins = V.assign_and_filter_bins(cat, V.read_ref_rvs_grid(t4.PROD_PACK), rmin_bin_center=360.0, rmax_pixel=2400.0)[0]
    assert len(bins) == len(t), (len(bins), len(t))
    rows, err = [], []
    for b in bins:
        m = np.asarray(precompute_design_matrix(b["vel"], b["err"], c, dv), float)
        on = m.sum(1) >= 1e-3
        rows.append(m[on])
        err.append(np.asarray(b["err"], float)[on])
    h = np.stack([np.asarray(t[f"losvd_{j}"], float) for j in range(len(c))], 1)
    mean, err_mean = h @ c / h.sum(1), np.array([np.std(b["vel"]) / np.sqrt(len(b["vel"])) for b in bins])
    pull = (np.array([np.mean(b["vel"]) for b in bins]) - mean) / err_mean
    print(f"{name}: mean velocity of the stars minus that of the pack histogram, in errors: median {np.median(pull):+.2f}, rms {pull.std():.2f}, largest {np.abs(pull).max():.2f}", flush=True)
    assert np.abs(np.median(pull)) < 0.2 and pull.std() < 0.5
    return rows, err, np.append(c - dv / 2, c[-1] + dv / 2), 1


def main():
    key = {"gaia": "h_gaia_pm", "muse": "h_veldist", "rvs": "h_rvs"}
    for name in ("muse", "rvs", "gaia"):
        rows, err, e, dim = gaia() if name == "gaia" else los(name)
        h = {}
        for t in ("null", "imbh"):
            x = np.maximum(np.load(t4.HERE / f"truth/truth_{t}.npz")[key[name]], 0).reshape(len(rows), -1)
            h[t] = 0.99 * x / x.sum(1, keepdims=True) + 0.01 / x.shape[1]
        sharp = F.sharpen_matrix(len(e) - 1, dim)
        n_cell = (len(e) - 1) ** dim
        Lt, tgt, d = np.zeros((len(rows), n_cell, n_cell)), np.zeros((len(rows), n_cell)), np.zeros((len(rows), 2))
        for a, (m, s) in enumerate(zip(rows, err, strict=True)):
            h0 = h["null"][a]
            f, g = F.expected_terms(m, h0, s, e, sharpen=sharp)
            Lt[a], tgt[a] = F.laplace_rows(f, g, h0, n_stars=len(m))
            x, r = h["imbh"][a], F.sharpened_rows(m, h0, sharp)
            d[a] = F.stat_laplace(x, Lt[a], tgt[a], h0), -2 * np.log(np.maximum(r @ x, 1e-300) / (r @ h0)).sum() + 2 * len(m) * (x - h0).sum()
        np.savez(OUT / f"full_terms_{name}.npz", Lt=Lt, target=tgt)
        print(f"R2-5 {name}: {len(rows)} apertures, {sum(map(len, rows))} stars; -2 ln L of the imbh model minus the null model: exact {d[:, 1].sum():+.1f}, quadratic {d[:, 0].sum():+.1f}, "
              f"rms difference per aperture {np.std(d[:, 0] - d[:, 1]):.2f}", flush=True)
    print("=== FULL TERMS COMPLETE ===")


if __name__ == "__main__":
    main()
