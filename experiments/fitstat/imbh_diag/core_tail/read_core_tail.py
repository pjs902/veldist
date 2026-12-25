#!/usr/bin/env python3
"""core_tail reader: per model kinchi2 by dataset/shell (Test-2 decomposition, which asserts it reproduces kinchi2),
plus for the central set hst_core: chi2_kin, exact per-star -2lnL per aperture, and the high-velocity tail (model
expected vs observed counts of stars with 2D speed > 50/60/70/80 km/s, Poisson -2lnL), per model and per
(point - extended) pair.

Hooks into grid_v3/audit_diag/decompose_grid_v3_chi2.py without modifying it: _load_star_meta is wrapped to add
'hst_core' (same PM-meta construction as for hst_pm), exact_star_nll_suite is wrapped to capture hst_core's model
histograms. Usage: python read_core_tail.py [--workers 4] [--tag ""]
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

HERE = Path(__file__).resolve().parent
W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
sys.path[:0] = [str(W / "dr4std/grid_v3/audit_diag")]
import decompose_grid_v3_chi2 as dec  # noqa: E402

THRESH = (50.0, 60.0, 70.0, 80.0)
_CAP: dict = {}
_orig_meta, _orig_suite = dec._load_star_meta, dec.exact_star_nll_suite


def _pm_meta(fn: Path) -> dict:
    z = np.load(fn)
    xbin, ybin = np.asarray(z["xbin"], float), np.asarray(z["ybin"], float)
    ap_id = np.asarray(z["PM_star_aperture"], np.int64)
    assert bool(np.all(ap_id[:-1] <= ap_id[1:]))
    ap_ptr = np.zeros(len(xbin) + 1, np.int64)
    np.cumsum(np.bincount(ap_id, minlength=len(xbin)), out=ap_ptr[1:])
    k = int(z["PM_2dhist"].shape[1])
    sharp = bool(z["PM_star_sharpened"])
    return {
        "xbin": xbin,
        "ybin": ybin,
        "rbin": np.hypot(xbin, ybin),
        "n_stars": np.asarray(z["nstarbin"], float),
        "vxrange": float(z["vxrange"]),
        "vyrange": float(z["vyrange"]),
        "indptr": np.asarray(z["PM_star_indptr"], np.int64),
        "cell": np.asarray(z["PM_star_cell"], np.int64),
        "mass": np.asarray(z["PM_star_mass"], np.float32),
        "ap_ptr": ap_ptr,
        "sharpened": sharp,
        "S_inv_T": np.ascontiguousarray(np.linalg.inv(dec.sharpen_matrix(k, ndim=2)).T) if sharp else None,
        "is_core": True,
        "K": k,
    }


def _meta(pack_dir, work_dir):
    m = _orig_meta(pack_dir, work_dir)
    m["hst_core"] = _pm_meta(Path(pack_dir) / "hst_core_pm_2dhist.npz")
    return m


def _suite(mm, h, ratio):
    out = _orig_suite(mm, h, ratio)
    if mm.get("is_core"):
        _CAP.update(h=h.copy(), nll_ap=out["nll_sh_ap"].copy(), ratio=np.asarray(ratio).copy())
    return out


dec._load_star_meta, dec.exact_star_nll_suite = _meta, _suite


def observed(centre="avdm10"):
    """Per core aperture: on-grid star speeds (same stars as the npz; speed is mirror-invariant)."""
    with (HERE / f"work_{centre}" / "bins.pkl").open("rb") as f:
        d = pickle.load(f)
    hw = 41 * 7.200555473046465 / 2
    sp = []
    for b in d["bins"]:
        ok = (np.abs(b["pm1"]) < hw) & (np.abs(b["pm2"]) < hw)  # shortcut: equals the fit's off-grid drop here (1 star)
        sp.append(np.hypot(b["pm1"][ok], b["pm2"][ok]))
    return sp


def one(i):
    res = dec.score_one_model((i, False))
    mm = dec._G["star_meta"]["hst_core"]
    k = mm["K"]
    e = np.linspace(-mm["vxrange"], mm["vxrange"], k + 1)
    c = 0.5 * (e[1:] + e[:-1])
    spc = np.hypot(
        c[:, None], c[None, :]
    ).ravel()  # shortcut: cell-centre speed, no partial-cell split at the threshold
    h = _CAP["h"]
    sp = observed()
    n = np.array([len(s) for s in sp], float)
    assert len(sp) == h.shape[0], (len(sp), h.shape)
    tail = {}
    for t in THRESH:
        f_mod = h[:, spc > t].sum(1)
        obs = np.array([(s > t).sum() for s in sp], float)
        mu = np.maximum(n * f_mod, 1e-12)
        tail[f"v>{t:g}"] = {
            "obs": obs.tolist(),
            "mu": mu.tolist(),
            "obs_tot": float(obs.sum()),
            "mu_tot": float(mu.sum()),
            "m2lnL_pois": float(2 * np.sum(mu - obs * np.log(mu))),
            "obs_in0": float(obs[0]),
            "mu_in0": float(mu[0]),
        }
    res["core"] = {
        "R": mm["rbin"].tolist(),
        "n": n.tolist(),
        "nll_ap": _CAP["nll_ap"].tolist(),
        "tail": tail,
        "mass_ratio": _CAP["ratio"].tolist(),
    }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    out = {}
    for prof in ("cmc", "cored"):
        cpath = HERE / f"config_{prof}{a.tag}.yaml"
        dec._init_worker(str(cpath), str(W / "dr4std/grid_v3/audit_diag/libaudit_contract.so"), 2)
        t = dec._G["cfg"].all_models.table
        rows = [i for i in range(len(t)) if bool(t["all_done"][i])]
        print(f"{prof}: {len(rows)}/{len(t)} models done", flush=True)
        if not rows:
            continue
        with mp.get_context("fork").Pool(min(a.workers, len(rows))) as pool:
            for i, res in zip(rows, pool.map(one, rows), strict=True):
                out[f"{prof}_mbh{int(round(float(t['m-bh'][i])))}"] = res
    (HERE / f"results{a.tag}.json").write_text(json.dumps(out, indent=1))
    ref = out.get("cmc_mbh100", {})
    r_kin = ref.get("recon_kinchi2", np.nan)
    r_core = ref.get("datasets", {}).get("hst_core", {})
    print(
        "key              kinchi2  d_ref | core chi2  d   | core nll   d   | hst1399  gaia  muse | "
        "v>60 obs/mu  v>70 obs/mu | pois60 pois70 | inner bin v>60 obs/mu"
    )
    for key, v in sorted(out.items()):
        ds = v["datasets"]
        co = ds["hst_core"]
        t6, t7 = v["core"]["tail"]["v>60"], v["core"]["tail"]["v>70"]
        print(
            f"{key:15s} {v['recon_kinchi2']:9.1f} {v['recon_kinchi2'] - r_kin:+7.1f} | "
            f"{co['chi2_kin']:7.1f} {co['chi2_kin'] - r_core.get('chi2_kin', np.nan):+6.1f} | "
            f"{co['nll_shape']:8.1f} {co['nll_shape'] - r_core.get('nll_shape', np.nan):+6.1f} | "
            f"{ds['hst_pm']['chi2_kin']:7.1f} {ds['gaia_pm']['chi2_kin']:6.1f} {ds['veldist']['chi2_kin']:5.1f} | "
            f"{t6['obs_tot']:3.0f}/{t6['mu_tot']:5.1f}  {t7['obs_tot']:3.0f}/{t7['mu_tot']:5.1f} | "
            f"{t6['m2lnL_pois']:6.1f} {t7['m2lnL_pois']:6.1f} | {t6['obs_in0']:2.0f}/{t6['mu_in0']:4.1f}"
        )
    pairs = [(f"cored_mbh{m}", f"cmc_mbh{e}") for m, e in ((15000, 100), (30000, 15000), (45000, 30000))]
    print("\npoint-vs-extended pairs (cored + M_BH vs CMC with less point mass; Delta = first - second):")
    for p, x in pairs:
        if p in out and x in out:
            a1, b1 = out[p], out[x]
            d = {
                "kinchi2": a1["recon_kinchi2"] - b1["recon_kinchi2"],
                "core_chi2": a1["datasets"]["hst_core"]["chi2_kin"] - b1["datasets"]["hst_core"]["chi2_kin"],
                "core_nll": a1["datasets"]["hst_core"]["nll_shape"] - b1["datasets"]["hst_core"]["nll_shape"],
                "pois60": a1["core"]["tail"]["v>60"]["m2lnL_pois"] - b1["core"]["tail"]["v>60"]["m2lnL_pois"],
                "pois70": a1["core"]["tail"]["v>70"]["m2lnL_pois"] - b1["core"]["tail"]["v>70"]["m2lnL_pois"],
            }
            print(f"  {p} - {x}: " + "  ".join(f"{k} {v:+.1f}" for k, v in d.items()))
    print("wrote", HERE / f"results{a.tag}.json")


if __name__ == "__main__":
    main()
