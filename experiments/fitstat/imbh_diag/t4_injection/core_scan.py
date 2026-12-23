#!/usr/bin/env python3
"""Doc 24, test B6: what do exact star positions and the fast tail add to the IMBH - null signal in the centre?

Expected exact likelihood, noise-free, weights fixed: truth = the Grid v3 weights of each model, fits = the asiownB weights (independent
libraries). The same orbits are read on the fine central set of doc 11 (23 bins of 0.5" pixels inside ~16", +-148 km/s) and on the 7
production apertures they replace (5" pixels, +-83 km/s). Same stars in both. Field stars and bad measurements (rates of
contamination_scan.py) are in data and model. No extra speed of faint stars.
  prod7   production apertures     fine-in  fine bins, stars slower than +-83 km/s per component only     fine  fine bins, all speeds
  rest    production apertures at R < 30" outside the core
Usage: run_relinked.sh core     needs a5_library.py A5B=5 and 6
"""
import json
import pickle
import shutil

import numpy as np

import asimov
import t4
from linked_bins import blur

OUT = t4.HERE / "linked_refit"
CORE = t4.W / "dr4std/imbh_diag/core_tail"
TREES = {"fit": "a5_lib6", "truth": "a5_lib7"}


def histograms(kind, model, weights, tag):
    """Model histograms (aperture sums include the mass ratio) of hst_core and hst_pm for given orbit weights, from the fine-set library."""
    import sys

    f = OUT / "core" / tag / "h.npz"
    if f.exists():
        return dict(np.load(f))
    sys.path[:0] = [str(t4.W / "dynamite_analysis-prod"), str(t4.W / "dynamite-prod")]
    import decomp_test1 as D
    import resolve_t3 as R

    root = t4.HERE / TREES[kind] / "part0"
    R.G3_CFG, R.G3_OUT = root / "config.yaml", root / "NGC5139_output"
    t = R.Table.read(R.G3_OUT / "all_models.ecsv")
    i = list(asimov.PAIR).index(model)
    shutil.rmtree(f.parent, ignore_errors=True)  # a tree of links left by an interrupted run
    f.parent.mkdir(parents=True)
    out = R.link_library(t[i], f.parent)
    shutil.copy2(weights, out / "models" / str(t["directory"][i]).strip().rstrip("/") / "orbit_weights.ecsv")
    t[[i]].write(out / "all_models.ecsv", format="ascii.ecsv", overwrite=True)
    cfg = R.write_config(out, f.parent, CORE / "work_avdm10/pack")
    got, suite, meta = {}, D.exact_star_nll_suite, D._load_star_meta

    class Done(Exception):
        pass

    def spy(mm, h_norm, m_ratio):
        name = next(k for k, v in D._G["star_meta"].items() if v is mm)
        got[name] = np.array(h_norm, float) * np.array(m_ratio, float)[:, None]
        if name == "hst_core":  # the last set: everything needed is read
            raise Done
        return suite(mm, h_norm, m_ratio)

    D.exact_star_nll_suite = spy
    D._load_star_meta = lambda *a: {**meta(*a), "hst_core": {"rbin": np.zeros(23)}}  # unknown to the audit code
    try:
        R.decompose(cfg, 0)
    except Done:
        pass
    finally:
        D.exact_star_nll_suite, D._load_star_meta = suite, meta
    np.savez(f, **{k: got[k] for k in ("hst_core", "hst_pm")})
    return dict(np.load(f))


def weights_of(kind, truth, model):
    if kind == "truth":
        d = asimov.PAIR[model].rsplit("_ml", 1)
        return t4.W / f"dr4std/grid_v3/NGC5139_output/models/{d[0]}/ml{d[1]}/orbit_weights.ecsv"
    (w,) = (OUT / f"resolve/asiownB_A_{truth}_prod").glob(f"orblib_000_00{list(asimov.PAIR).index(model)}*/NGC5139_output/models/*/*/orbit_weights.ecsv")
    return w


def gauss_grid(e, mu, cov):
    """Mass per cell of a wide Gaussian (cell centres)."""
    import build_core_tail as CT

    c = (e[1:] + e[:-1]) / 2
    return CT.gauss2(np.stack(np.meshgrid(c, c, indexing="ij"), -1), mu, cov) * (e[1] - e[0]) ** 2


def expected(h, e, sg, eps, field, keep):
    """2 N KL(truth | fit) for the fits in h = [truth, imbh, null]; keep: cells used (the rest is dropped and renormalised)."""
    import contamination_scan as C

    q = np.zeros(2)
    for i in np.array_split(np.argsort(sg.sum(1)), min(5, len(sg))):
        s = sg[i].mean(0)
        b = [blur(e, x) for x in s]
        bg = eps * gauss_grid(e, field[0], field[1] + np.diag(s**2)) + C.F_BAD * gauss_grid(e, np.zeros(2), np.diag(C.S_BAD**2 + s**2))
        p = [((1 - eps - C.F_BAD) * b[0] @ np.maximum(x, 0).reshape(len(e) - 1, -1) @ b[1].T + bg)[keep] for x in h]
        p = [x / x.sum() for x in p]
        q += [2 * len(i) * (p[0] * np.log(p[0] / x)).sum() for x in p[1:]]
    return q


def main():
    import build_core_tail as CT
    import build_t3_pack as B

    st, members = t4.hst_stars()
    mag = np.load(B.PHOT_NPZ)["mag814"][np.flatnonzero(B.selection_mask("prod"))]
    sg = np.sqrt(np.diagonal(st["cov"], axis1=1, axis2=2))
    g = CT.core_geometry()
    with (CT.HERE / "work_avdm10/bins.pkl").open("rb") as f:
        pix = pickle.load(f)["pix_bin"]
    jx, jy = np.floor((st["x"] - g["fx0"]) / g["fps"]).astype(int), np.floor((st["y"] - g["fy0"]) / g["fps"]).astype(int)
    ok = (jx >= 0) & (jx < g["fnx"]) & (jy >= 0) & (jy < g["fny"])
    fine = np.full(len(jx), -1)
    fine[ok] = pix[jy[ok], jx[ok]] - 1
    core = list(CT.CORE_APS)
    assert set(np.flatnonzero(fine >= 0)) == set(np.concatenate([members[a] for a in core])), "fine bins and production apertures hold different stars"
    mu, cov, sig = CT.field_model()
    field = (mu * [1, -1], cov * np.array([[1, -1], [-1, 1]]))
    area = {"prod": 25.0, "fine": g["fps"] ** 2}
    with np.load(asimov.OUT / "packs/A_imbh_prod/hst_veldist_pm_2dhist.npz") as z:
        rad, v23 = np.hypot(z["xbin"], z["ybin"]), float(z["vxrange"])
    e23, e41 = np.linspace(-v23, v23, 24), (np.arange(CT.K + 1) - CT.K / 2) * CT.H
    pb = np.array((asimov.OUT / "packs/A_imbh_prod/hst_veldist_bins.dat").read_text().split("\n", 2)[2].split(), int)
    npix = np.bincount(pb, minlength=len(rad) + 1)[1:]
    inside = np.abs((e41[1:] + e41[:-1]) / 2) < v23
    all23, all41, in41 = np.ones((23, 23), bool), np.ones((41, 41), bool), np.outer(inside, inside)
    out = {}
    for t in asimov.PAIR:
        src = [("truth", t), ("fit", "imbh"), ("fit", "null")]
        H = [histograms(k, m, weights_of(k, t, m), f"{k}_{t}_{m}") for k, m in src]
        prod = [np.load(t4.HERE / f"truth/truth_{t}.npz")["h_hst_pm"]]
        for m in asimov.PAIR:
            (f,) = (OUT / f"resolve/asiownB_A_{t}_prod").glob(f"orblib_000_00{list(asimov.PAIR).index(m)}*/hst_h.npy")
            prod.append(np.load(f))
        kept = np.setdiff1d(np.arange(len(rad)), core)  # the same orbits on the same apertures must give the same histograms
        for k, (a, b) in enumerate(zip(H, prod, strict=True)):
            x, y = (v / v.sum(1, keepdims=True) for v in (a["hst_pm"], b[kept]))
            print(f"check {t} {src[k]}: largest cell difference on the {len(kept)} shared apertures {np.abs(x - y).max():.4f}", flush=True)
            assert np.abs(x - y).max() < 0.03
        for cut in (18.5, 19.5, np.inf):
            r = {k: np.zeros(2) for k in ("prod7", "fine-in", "fine", "rest")}
            near = np.zeros(2)
            for a in np.flatnonzero(rad < 30):
                i = members[a][mag[members[a]] < cut] if np.isfinite(cut) else members[a]
                q = expected([h[a] for h in prod], e23, sg[i], sig * area["prod"] * npix[a] / len(members[a]), field, all23)
                r["prod7" if a in core else "rest"] += q
            for b in range(int(pix.max())):
                j = np.flatnonzero(fine == b)
                i = j[mag[j] < cut] if np.isfinite(cut) else j
                args = ([h["hst_core"][b] for h in H], e41, sg[i], sig * area["fine"] * (pix == b + 1).sum() / len(j), field)
                r["fine-in"] += expected(*args, in41)
                q = expected(*args, all41)
                r["fine"] += q
                near += q if b == 0 else 0
            d = {k: float((v[0] - v[1]) * (1 if t == "null" else -1)) for k, v in r.items()}
            right = {k: round(float(v[list(asimov.PAIR).index(t)]), 1) for k, v in r.items()}
            out[f"{t} {cut}"] = d
            print(f"B6 truth {t} F814W < {cut}: right model better by  prod7 {d['prod7']:.1f}  fine-in {d['fine-in']:.1f}  fine {d['fine']:.1f} (R < 2.4 arcsec {abs(near[0] - near[1]):.1f})  "
                  f"rest {d['rest']:.1f};  R<30 now {d['prod7'] + d['rest']:.1f}, with the fine core {d['fine'] + d['rest']:.1f};  misfit of the right model {right}", flush=True)
    (OUT / "core/b6.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
