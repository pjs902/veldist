#!/usr/bin/env python3
"""Expected per-star parity (r1,r2 of R0.check_perstar_parity_and_floor) at bright18 bin sizes, from the PRODUCTION stars.
Random subsample of production stars to the bright18 per-bin N for a random subset of bins (fits are the expensive part),
then residual variance of (histogram mean - per-star-mass mean) in cell units, paired with bright18's own residual in the
same bins. r ~= 1 - var(resid)/(2 var(signal)) (checked against the full-pack r below). Usage: python parity_subsample.py VARIANT N_BINS N_JOBS"""
import json, shutil, sys
from pathlib import Path
import numpy as np
import build_t3_pack as B


def stats(z, k):
    h = np.asarray(z["PM_2dhist"], float); idx = np.arange(k, dtype=float)
    w = h / h.sum(axis=(1, 2), keepdims=True)
    hx = np.sum(w * idx[None, :, None], axis=(1, 2)); hy = np.sum(w * idx[None, None, :], axis=(1, 2))
    ptr, cell, mass, ap = z["PM_star_indptr"], z["PM_star_cell"], z["PM_star_mass"].astype(float), z["PM_star_aperture"]
    sm = np.add.reduceat(mass, ptr[:-1]); c = np.maximum(np.bincount(ap, minlength=h.shape[0]), 1)
    ax = np.bincount(ap, weights=np.add.reduceat(mass * (cell // k), ptr[:-1]) / np.maximum(sm, 1e-12), minlength=h.shape[0]) / c
    ay = np.bincount(ap, weights=np.add.reduceat(mass * (cell % k), ptr[:-1]) / np.maximum(sm, 1e-12), minlength=h.shape[0]) / c
    return hx - ax, hy - ay, ax, ay

# spawn-safe: worker processes re-import this module, so all work lives under the main guard
def main() -> None:
    R0 = B.R0
    var = sys.argv[1]  # bright18 | bright18_quality
    nb, nj = int(sys.argv[2]), int(sys.argv[3])
    base = "quality" if var.endswith("_quality") else "prod"; st = B.load_hst_stars(B.selection_mask(base)); prod, meta = B.stars_to_bins(st["x"], st["y"], st["pm1"], st["pm2"], st["cov"])
    sb = B.load_hst_stars(B.selection_mask(var)); b18, _ = B.stars_to_bins(sb["x"], sb["y"], sb["pm1"], sb["pm2"], sb["cov"])
    n18 = np.array([len(b["pm1"]) for b in b18])
    fb = {i for i in range(len(b18)) if n18[i] < R0.MIN_STARS}  # build_t3_pack gives these the full star list; excluded here
    for i in fb:
        b18[i] = prod[i]
    n18 = np.array([len(b["pm1"]) for b in b18])
    rng = np.random.default_rng(1)
    pool = [i for i in range(len(b18)) if i not in fb and 10 <= n18[i]]
    pick = sorted(rng.permutation(pool)[:nb].tolist())  # nested: a larger nb extends a smaller run
    sub = [dict(b) for b in prod]
    for i in pick:
        s = np.random.default_rng(1000 + i).choice(len(prod[i]["pm1"]), n18[i], replace=False)
        sub[i] = {k: prod[i][k][s].copy() for k in ("pm1", "pm2", "cov")}
    scr = B.HERE / f"parity_sub_{var}"; (scr / "ckpt").mkdir(parents=True, exist_ok=True)  # resumable
    B.fit_bins(sub, scr / "ckpt", pick, nj)
    import pickle
    sol = [pickle.load((scr / "ckpt" / f"bin_{i:04d}.pkl").open("rb"))["solver"] if i in pick else None for i in range(len(prod))]
    from veldist.dynamite2d import write_dynamite_kinematics_2d
    write_dynamite_kinematics_2d(solvers=sol, output_dir=scr / "xw", voronoi_bin_metadata=meta, npz_filename="p.npz",
        aperture_filename="a.dat", bins_filename="b.dat", star_data=sub, sharpen=True, multinomial_floor=True)
    zs = np.load(scr / "xw/p.npz", allow_pickle=True); k = zs["PM_2dhist"].shape[1]
    sx, sy, _, _ = stats(zs, k)
    import pickle as _p  # variant pack re-written in the same x-West frame from its own checkpoints (needs the fit stage only)
    solb = [_p.load((B.HERE / var / "ckpt" / f"bin_{i:04d}.pkl").open("rb"))["solver"] for i in range(len(prod))]
    write_dynamite_kinematics_2d(solvers=solb, output_dir=scr / "xw_var", voronoi_bin_metadata=meta, npz_filename="p.npz",
        aperture_filename="a.dat", bins_filename="b.dat", star_data=b18, sharpen=True, multinomial_floor=True)
    zb = np.load(scr / "xw_var/p.npz", allow_pickle=True)
    bx, by, bax, bay = stats(zb, k)
    out = {"n_bins": nb, "N_median": float(np.median(n18[pick])),
           "resid_var_subsampled_prod": [float(np.var(sx)), float(np.var(sy))],
           "resid_var_bright18_same_bins": [float(np.var(bx[pick])), float(np.var(by[pick]))],
           "resid_var_bright18_all": [float(np.var(bx)), float(np.var(by))],
           "var_signal_bright18": [float(np.var(bax)), float(np.var(bay))]}
    out["r_pred_subsampled_prod"] = [1 - out["resid_var_subsampled_prod"][j] / (2 * out["var_signal_bright18"][j]) for j in (0, 1)]
    out["r_pred_bright18"] = [1 - out["resid_var_bright18_all"][j] / (2 * out["var_signal_bright18"][j]) for j in (0, 1)]
    out["r_measured_bright18"] = [float(np.corrcoef(bx + bax, bax)[0, 1]), float(np.corrcoef(by + bay, bay)[0, 1])]
    (B.HERE / f"parity_subsample_{var}.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
