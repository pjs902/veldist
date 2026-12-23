#!/usr/bin/env python3
"""Doc 24, test B3: do the hotter faint stars (sigma ~ m^-eta) fake or hide a black hole at R < 30"?

The noise-free truth histograms are widened star by star, v -> v (m/m_ref)^-eta(R), for the stars of each magnitude cut; the models are
the solved asiownB fits (weights fixed). Printed: change of HST Delta(IMBH - null) at R < 30" against the unwidened data.
scale "raw": as is; "ml": divided by the mean factor of the sample at R < 300", which a free M/L would absorb.
Usage: run_relinked.sh equip

Test B4 (run_relinked.sh equip eta): eta is part of the model instead. Stars are split into magnitude groups, each compared with the model
histogram widened by its own factors, and the shift of eta at R < 30" is fitted together with the model (Gaussian prior ETA_SD).
"""
import sys

import numpy as np
import measure_equipartition as ME
from astropy.table import Table

import asimov
import t4
from resolve_linked import K, OUT, asimov_terms

ETAS = {"linear fit (0.091, -0.059)": (0.091, -0.059), "flat 0.035 (measured inside 20 arcsec)": (0.035, 0.0)}
CUTS = (18.5, 19.5, 20.0, np.inf)
ETA_SD = 0.05  # error of eta measured at R < 20" (doc 20)


def stretch(e, f):
    """S[j, i]: share of cell i that lands in cell j when velocities are multiplied by f (flat inside cells)."""
    lo, hi = np.maximum(e[:-1, None], f * e[None, :-1]), np.minimum(e[1:, None], f * e[None, 1:])
    return np.maximum(hi - lo, 0) / (f * (e[1] - e[0]))


def widen(h, e, f):
    """Mean over stars (factors f, grouped) of the histogram h stretched by f."""
    x = h.reshape(K, K)
    out = np.zeros((K, K))
    for g in np.array_split(np.sort(f), min(8, len(f))):
        s = stretch(e, g.mean())
        out += len(g) * s @ x @ s.T
    return (out / out.sum()).ravel()


def fit_eta(resid, slope, sd):
    """min over s of |resid + s slope|^2 + (s / sd)^2: (minimum, s)."""
    a, b = slope @ slope + 1 / sd**2, resid @ slope
    return resid @ resid - b * b / a, -b / a


def eta_model(t, z, st, members, mag, r, lnm, h, truth, core, e):
    """B4: HST Delta at R < 30" with eta fitted, adding one magnitude group after the other."""
    edges = (-np.inf, *CUTS)
    for name, (e0, e1) in ETAS.items():
        parts = {m: ([], []) for m in h}
        for lo, hi in zip(edges[:-1], edges[1:], strict=True):
            # NaN magnitudes enter with the last group; apertures outside the core only need any star
            sel = [i[(mag[i] >= lo) & (mag[i] < hi) | (np.isnan(mag[i]) & (hi == np.inf))] for i in members]
            kept = [s if len(s) else i[:1] for s, i in zip(sel, members, strict=True)]
            Lt, _, x = asimov_terms(z, st, kept, truth)
            eta = ME.eta_of_r(r, e0, e1)
            for a in core:
                if not len(sel[a]):
                    continue
                f = [np.exp(-(eta[kept[a]] + d) * lnm[kept[a]]) for d in (0.0, -0.02, 0.02)]
                data = widen(np.maximum(x[a], 0), e, f[0])
                for m, (res, slope) in parts.items():
                    y = np.maximum(h[m][a], 0)
                    w = [y.sum() * widen(y, e, g) for g in f]
                    res.append(Lt[a] @ (w[0] - data))
                    slope.append(Lt[a] @ (w[2] - w[1]) / 0.04)
            for label, sd in (("eta fixed", 1e-6), ("prior 0.05", ETA_SD), ("eta free", 1e3)):
                q = {m: fit_eta(np.concatenate(v[0]), np.concatenate(v[1]), sd) for m, v in parts.items()}
                gap = (q["imbh"][0] - q["null"][0]) * (1 if t == "null" else -1)
                wrong = "imbh" if t == "null" else "null"
                print(f"B4 truth {t} F814W < {hi} {name} {label}: right model better by {gap:.1f}, eta shift of the wrong model {q[wrong][1]:+.3f}", flush=True)


def main():
    import build_t3_pack as B

    st, members = t4.hst_stars()
    ph = np.load(B.PHOT_NPZ)
    rows = np.flatnonzero(B.selection_mask("prod"))
    mag, r = ph["mag814"][rows], np.hypot(st["x"], st["y"])
    mass = ME.mass_model(ph["mag606"][rows], mag, r)[0]
    m_ref = float(mass(ME.REF_MAG))
    lnm = np.nan_to_num(np.log(np.minimum(mass(mag), m_ref) / m_ref))  # no magnitude or mass: taken as reference (doc 20)
    for t in asimov.PAIR:
        h = {}
        for d in (OUT / f"resolve/asiownB_A_{t}_prod").iterdir():
            if (d / "hst_h.npy").exists():
                h["imbh" if float(Table.read(d / "NGC5139_output/all_models.ecsv")["m-bh"][0]) > 1e4 else "null"] = np.load(d / "hst_h.npy")
        with np.load(asimov.OUT / f"packs/A_{t}_prod/hst_veldist_pm_2dhist.npz") as z:
            z = {k: z[k] for k in ("xbin", "ybin", "vxrange")}
        e = np.linspace(-float(z["vxrange"]), float(z["vxrange"]), K + 1)
        core = np.flatnonzero(np.hypot(z["xbin"], z["ybin"]) < 30)
        truth = np.load(t4.HERE / f"truth/truth_{t}.npz")["h_hst_pm"]
        if "eta" in sys.argv[1:]:
            eta_model(t, z, st, members, mag, r, lnm, h, truth, core, e)
            continue
        for cut in CUTS:
            kept = [i[mag[i] < cut] if np.isfinite(cut) else i for i in members]
            Lt, _, x = asimov_terms(z, st, kept, truth)

            def delta(data):
                return sum(((Lt[a] @ (h["imbh"][a] - data[a])) ** 2).sum() - ((Lt[a] @ (h["null"][a] - data[a])) ** 2).sum() for a in core)

            ref = delta(x)
            for name, (e0, e1) in ETAS.items():
                lnf = -ME.eta_of_r(r, e0, e1) * lnm
                every = np.concatenate(kept)
                mean = lnf[every[r[every] < 300]].mean()
                for scale, off in (("raw", 0.0), ("ml", mean)):
                    data = {a: widen(np.maximum(x[a], 0), e, np.exp(lnf[kept[a]] - off)) for a in core}
                    same = {a: widen(np.maximum(x[a], 0), e, np.ones(len(kept[a]))) for a in core}
                    print(f"truth {t} F814W < {cut} eta {name} {scale}: mean factor R<30 {np.exp(lnf[np.concatenate([kept[a] for a in core])] - off).mean():.4f}  "
                          f"Delta {ref:+.1f}, shift {delta(data) - delta(same):+.1f}", flush=True)


if __name__ == "__main__":
    e = np.linspace(-1, 1, K + 1)
    assert np.allclose(stretch(e, 1.0), np.eye(K)) and np.allclose(stretch(e, 0.9).sum(0), 1)
    assert np.isclose(fit_eta(np.array([1.0, 2.0]), np.array([0.0, 1.0]), 1e6)[0], 1)
    main()
