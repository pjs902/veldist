#!/usr/bin/env python3
"""Is kinchi2 biased against an IMBH? Noise-free re-solves of the fixed Test 4 pair (orblib_025_011, 3.86e4 Msun, and
orblib_026_006, 165 Msun).

Packs (built here from truth/truth_<t>.npz, the solved model's own histograms h; errors always from the source pack):
  A_<t>_<p>   all four datasets = h of truth t, errors of pack p (prod = all magnitudes, cut18.5). The true model must
              reach chi2 ~ 0; the other model's chi2 is the noise-free signal.
  G_<t>_s<k>  the noisy Test 4 mock (HST + MUSE through veldist), but Gaia and RVS = h of truth t instead of the real data.
              Tests whether the Test 4 result (true IMBH model loses) came from mixing mock HST/MUSE with real Gaia/RVS.
  C_<t>_<p>_s<k>  HST = multinomial star counts drawn from h of truth t (no velocity errors, no veldist), with the pack's own
              error formula sqrt(max(n/N, 1/N)/N); other datasets noise-free. Compare HST with A (noise) and G (veldist).
  P_<t>_<p>_s<k>  as C, but errors from the true h instead of the observed counts (tests the data-based-error bias).
Usage: asimov.py build | run PART NPARTS | buildc | runc PART NPARTS | read
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from astropy.table import Table

HERE = Path(__file__).resolve().parent
T3 = HERE.parent / "t3_pack_nomember"
OUT = HERE / "asimov"
PAIR = {"imbh": "orblib_025_011_ml02.52", "null": "orblib_026_006_ml02.45"}
SRC = {"prod": HERE.parents[1] / "pack_v2_gg_floor", "cut18.5": T3 / "cut18.5/pack"}
VARIANTS = [f"A_{t}_{p}" for p in SRC for t in PAIR] + [f"G_{t}_s{k}" for t in PAIR for k in (0, 1)]
COUNTS = [f"C_{t}_{p}_s{k}" for k in (0, 1) for p in SRC for t in PAIR] + [f"P_{t}_prod_s0" for t in PAIR]


def set_pm(path, h):
    z = dict(np.load(path))
    s = z["PM_2dhist"].sum(axis=(1, 2), keepdims=True)  # DYNAMITE divides hist and sigma by this sum: keep it, so errors stay as in the pack
    z["PM_2dhist"] = h.reshape(z["PM_2dhist"].shape) * s
    np.savez(path, **z)


def set_los(path, h):
    t = Table.read(path)
    for j in range(h.shape[1]):
        t[f"losvd_{j}"] = h[:, j]
    t.write(path, format="ascii.ecsv", overwrite=True)


def build():
    for v in VARIANTS:
        kind, t, p = v.split("_", 2)
        src = SRC[p] if kind == "A" else HERE / "mocks" / f"{t}_{p}" / "pack"
        dst = OUT / "packs" / v
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(src, dst)
        h = np.load(HERE / "truth" / f"truth_{t}.npz")
        set_pm(dst / "gaia_veldist_pm_2dhist.npz", h["h_gaia_pm"])
        set_los(dst / "rvs_veldist_kinematics.ecsv", h["h_rvs"])
        if kind == "A":
            set_pm(dst / "hst_veldist_pm_2dhist.npz", h["h_hst_pm"])
            set_los(dst / "veldist_kinematics.ecsv", h["h_veldist"])
        print("built", v, flush=True)


def build_counts():
    for v in COUNTS:
        kind, t, p, s = v.split("_")
        dst = OUT / "packs" / v
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(OUT / "packs" / f"A_{t}_{p}", dst)
        f = dst / "hst_veldist_pm_2dhist.npz"
        z = dict(np.load(f))
        h = np.maximum(np.load(HERE / "truth" / f"truth_{t}.npz")["h_hst_pm"], 0.0)
        h /= h.sum(axis=1, keepdims=True)
        n = z["nstarbin"].astype(int)
        rng = np.random.default_rng([int(s[1:]), list(PAIR).index(t), list(SRC).index(p)])  # C and P share the draw
        obs = np.stack([rng.multinomial(k, q) / k for k, q in zip(n, h, strict=True)])
        m = n[:, None].astype(float)
        sig = np.sqrt(np.maximum(obs if kind == "C" else h, 1 / m) / m)
        z["PM_2dhist"], z["PM_2dhist_sigma"] = obs.reshape(z["PM_2dhist"].shape), sig.reshape(z["PM_2dhist"].shape)
        assert np.allclose(z["PM_2dhist"].sum(axis=(1, 2)), 1) and n.min() > 0
        np.savez(f, **z)
        print("built", v, "chi2 at truth", round(float((((obs - h) / sig) ** 2).sum()), 1), "of", obs.size, flush=True)


def run(part, nparts, variants=VARIANTS):
    sys.path.insert(0, str(T3))
    import resolve_t3 as R

    R.HERE = OUT
    R.PACKS = {**R.PACKS, **{v: OUT / "packs" / v for v in variants}}
    dirs = [str(d).strip().rstrip("/").replace("/", "_") for d in R.load_table()["directory"]]
    rows = ",".join(str(dirs.index(d)) for d in PAIR.values())
    for v in variants[part::nparts]:
        sys.argv = ["resolve_t3.py", "--variant", v, "--rows", rows]
        R.main()


def read():
    print(f"{'pack':16s} {'true model':>11s} {'other':>8s} {'IMBH-null':>10s}   by dataset (hst, gaia, muse, rvs); HST shells")
    for v in VARIANTS + COUNTS:
        r = {t: OUT / "results" / v / f"{d}.json" for t, d in PAIR.items()}
        if not all(f.exists() for f in r.values()):
            continue
        d = {t: json.loads(f.read_text())["decomp"] for t, f in r.items()}
        t = v.split("_")[1]
        k = {a: d[a]["recon_kinchi2"] for a in d}
        ds = [d["imbh"]["datasets"][s]["chi2_kin"] - d["null"]["datasets"][s]["chi2_kin"] for s in ("hst_pm", "gaia_pm", "veldist", "rvs")]
        si, sn = (d[a]["datasets"]["hst_pm"]["shells"] for a in ("imbh", "null"))
        print(f"{v:16s} {k[t]:11.1f} {k['null' if t == 'imbh' else 'imbh']:8.1f} {k['imbh'] - k['null']:+10.1f}  ", np.round(ds, 1),
              {s: round(si[s]["chi2_kin"] - sn[s]["chi2_kin"], 1) for s in si})


if __name__ == "__main__":
    {"build": build, "read": read, "run": lambda: run(int(sys.argv[2]), int(sys.argv[3])),
     "buildc": build_counts, "runc": lambda: run(int(sys.argv[2]), int(sys.argv[3]), COUNTS)}[sys.argv[1]]()
