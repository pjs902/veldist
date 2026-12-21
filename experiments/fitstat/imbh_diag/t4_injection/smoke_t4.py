#!/usr/bin/env python3
"""Test 4 smoke test (foreground, < 3 min per step): one aperture end to end.

  pack    real production HST bins with ONE aperture (the innermost) replaced by imbh_s0 mock stars; that bin is
          refitted with production veldist settings, the other 1,405 checkpoints are symlinked from production
          (identical data, keys asserted by build_t3_pack.assemble); production writer + checks; pack -> smoke/pack
  decomp  original Grid v3 weights of the IMBH truth scored on smoke/pack; kinchi2 must differ from the grid value
          only through that one aperture
  muse1   refit one real MUSE bin with the production MUSE settings and compare with the production pack row
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import t4  # noqa: E402

D = t4.HERE / "smoke"


def pack():
    import build_t3_pack as B

    st = B.load_hst_stars(B.selection_mask("prod"))
    real, meta = B.stars_to_bins(st["x"], st["y"], st["pm1"], st["pm2"], st["cov"])
    mock, _ = t4.mock_hst_bins("imbh", 0)
    r = np.hypot([b["xbin"] for b in meta["bins"]], [b["ybin"] for b in meta["bins"]])
    a = int(np.argmin(r))
    bins = list(real)
    bins[a] = mock[a]
    ckpt = D / "hst_ckpt"
    ckpt.mkdir(parents=True, exist_ok=True)
    for i in range(len(bins)):
        if i != a and not (ckpt / f"bin_{i:04d}.pkl").exists():
            os.symlink(B.PROD_CKPT / f"bin_{i:04d}.pkl", ckpt / f"bin_{i:04d}.pkl")
    t0 = time.perf_counter()
    B.fit_bins(bins, ckpt, [a], 1)
    t_fit = time.perf_counter() - t0
    checks = B.assemble(bins, meta, ckpt, D)
    B.make_pack(D / "xeast", D / "pack")
    tr = np.load(t4.HERE / "truth/truth_imbh.npz")["h_hst_pm"].reshape(-1, 23, 23)
    z = np.load(D / "pack/hst_veldist_pm_2dhist.npz")
    zp = np.load(t4.PROD_PACK / "hst_veldist_pm_2dhist.npz")
    c = 0.5 * (np.linspace(-82.806, 82.806, 24)[1:] + np.linspace(-82.806, 82.806, 24)[:-1])

    def sig(h):
        h = np.maximum(h, 0) / np.maximum(h, 0).sum()
        px, py = h.sum(1), h.sum(0)
        return float(np.sqrt(0.5 * ((px * (c - px @ c) ** 2).sum() + (py * (c - py @ c) ** 2).sum())))

    out = {"aperture": a, "r_arcsec": float(r[a]), "n_stars": len(bins[a]["pm1"]), "fit_s": round(t_fit, 1),
           "sigma_truth": sig(tr[a]), "sigma_mock_veldist": sig(z["PM_2dhist"][a]),
           "sigma_real_veldist": sig(zp["PM_2dhist"][a]),
           "other_apertures_identical": bool(np.array_equal(np.delete(z["PM_2dhist"], a, 0),
                                                            np.delete(zp["PM_2dhist"], a, 0))),
           "checks": checks}
    (D / "smoke_pack.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


def decomp():
    import resolve_t3 as R3

    R3.HERE = D
    R3.PACKS = dict(R3.PACKS, prod=D / "pack")  # link_original writes its config against PACKS["prod"]
    try:
        R3.decompose(R3.link_original(t4.TRUTH["imbh"]), 0)
        print("kinchi2 unchanged (unexpected: aperture changed)")
    except AssertionError as e:  # the contractor asserts recon == grid table; here it must differ by one aperture
        print("expected mismatch:", e)


def muse1(i: int = 0):
    import numpyro

    numpyro.set_host_device_count(4)
    from astropy.table import Table
    from veldist import fit_all_bins

    bins, ref = t4.muse_stars()
    nv, dv = int(ref["nvbins"]), float(ref["dv"])
    sub = [{"vel": np.zeros(0), "err": np.zeros(0)}] * i + [bins[i]]  # bin i keeps seed 5567 + i
    t0 = time.perf_counter()
    s = fit_all_bins(sub, grid_kwargs={"center": 0.0, "width": nv * dv, "n_bins": nv},
                     run_kwargs={"num_warmup": 500, "num_samples": 3000, "gpu": False, "seed": 5567, "prior": "gg_core",
                                 "target_accept_prob": 0.95, "dense_mass": True, "num_chains": 4},
                     min_stars=10, multinomial_floor=True)[i]
    dt = time.perf_counter() - t0
    med = np.median(np.asarray(s.samples["intrinsic_pdf"]), axis=0)
    t = Table.read(t4.PROD_PACK / "veldist_kinematics.ecsv")
    prod = np.array([t[f"losvd_{j}"][i] for j in range(nv)])
    print(json.dumps({"bin": i, "n": len(bins[i]["vel"]), "fit_s": round(dt, 1),
                      "max_abs_diff_vs_prod_row": float(np.max(np.abs(med / med.sum() - prod))),
                      "prod_row_max": float(prod.max())}, indent=1))


if __name__ == "__main__":
    {"pack": pack, "decomp": decomp, "muse1": muse1}[sys.argv[1]]()
