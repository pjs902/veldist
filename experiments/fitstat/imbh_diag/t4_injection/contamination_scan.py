#!/usr/bin/env python3
"""Doc 24, test A9: does the central signal survive stray stars? No new solves: the noise-free fits with independent libraries (asiownB)
give the model histograms m; the data are the truth t plus field stars and bad measurements.

data  d = (1 - e - f) B t + e F + f G   (B: error blur, F: field PM Gaussian of doc 11, G: N(0, 45 km/s) + errors, doc 17)
model   = the same with assumed rates (e', f') = factor x the true ones, m instead of t
e = Sigma_field x aperture area / stars, Sigma_field = 0.0070 arcsec^-2 (doc 11, the high estimate), f = 0.0020 (doc 17 mean rate).
Prints the expected Poisson Delta(IMBH - null) at R < 10", 10-30" and its star noise. All cells of one aperture share the blur of its error groups.
Usage: run_relinked.sh stray [ext | rival]   rival (test A12): the same against 2" and 4" clusters that bind the fast stars; ext (test A10): IMBH truth only, Delta = chi2(point) - chi2(same mass widened to 2" / 7.5")
"""
import sys

import asimov
import build_core_tail as CT
import numpy as np
import resolve_linked as r
import t4
from linked_bins import blur

F_BAD, S_BAD = 0.0020, 44.8
SUB = (np.arange(5) + 0.5) / 5 - 0.5


def gauss_cells(e, mu, cov):
    """Mass of a bivariate Gaussian per cell (5 x 5 points per 7.2 km/s cell; the Gaussians are > 45 km/s wide)."""
    w = e[1] - e[0]
    x = ((e[1:] + e[:-1])[:, None] / 2 + SUB * w).ravel()
    p = CT.gauss2(np.stack(np.meshgrid(x, x, indexing="ij"), -1), mu, cov) * (w / 5) ** 2
    return p.reshape(r.K, 5, r.K, 5).sum((1, 3)).ravel()


def main(what=""):
    st, members = t4.hst_stars()
    pack = asimov.OUT / "packs/A_imbh_prod"
    with np.load(pack / "hst_veldist_pm_2dhist.npz") as f:
        rad, vr = np.hypot(f["xbin"], f["ybin"]), float(f["vxrange"])
    pix = np.array((pack / "hst_veldist_bins.dat").read_text().split("\n", 2)[2].split(), int)
    area = 25.0 * np.bincount(pix, minlength=len(rad) + 1)[1:]
    mu, cov, sig = CT.field_model()
    mu, cov = mu * [1, -1], cov * np.array([[1, -1], [-1, 1]])  # x-West -> x-East
    e = np.linspace(-vr, vr, r.K + 1)
    inner = np.flatnonzero(rad < 30)
    n = np.array([len(members[a]) for a in inner])
    print("R<30: stars", n.sum(), "field stars", round(sig * area[inner].sum(), 1), "bad", round(F_BAD * n.sum(), 1), "field mean", mu.round(1), "sigma", np.sqrt(np.diag(cov)).round(1))
    alt = {"ext": ("asiownE", "2in", "7.5in"), "rival": ("asiownF", "2in rival", "4in rival")}.get(what)
    pairs = [("imbh", (("asiownB", 0), (alt[0], j)), f"point - {s}") for j, s in enumerate(alt[1:])] if alt else [(t, (("asiownB", 0), ("asiownB", 1)), "imbh - null") for t in asimov.PAIR]
    for truth, fits, label in pairs:
        p = f"A_{truth}_prod"
        with np.load(t4.HERE / "truth" / f"truth_{truth}.npz") as f:
            t = np.maximum(f["h_hst_pm"], 0)
        t = t / t.sum(1, keepdims=True)
        m = [np.load(next((r.OUT / "resolve" / f"{mode}_{p}").glob(f"orblib_000_00{j}*/hst_h.npy"))) for mode, j in fits]
        for data, rates in (("clean", [(0, 0)]), ("stray", [(0, 0), (0.5, 0.5), (1, 1), (2, 2), (0.5, 2), (2, 0.5)])):
            on = data == "stray"
            for a_f, a_b in rates:
                d, v = np.zeros(2), np.zeros(2)
                for a in inner:
                    idx, k = members[a], int(rad[a] >= 10)
                    ea = sig * area[a] / len(idx)
                    sg = np.sqrt(np.diagonal(st["cov"][idx], axis1=1, axis2=2))
                    for i in np.array_split(np.argsort(sg.sum(1)), min(5, len(idx))):
                        s = sg[i].mean(0)
                        B = np.kron(blur(e, s[0]), blur(e, s[1]))
                        F, G = gauss_cells(e, mu, cov + np.diag(s**2)), gauss_cells(e, np.zeros(2), np.diag(S_BAD**2 + s**2))
                        obs = (1 - on * (ea + F_BAD)) * (B @ t[a]) + on * (ea * F + F_BAD * G)
                        q = [np.maximum((1 - a_f * ea - a_b * F_BAD) * (B @ h[a]) + a_f * ea * F + a_b * F_BAD * G, 1e-12) for h in m]
                        lr = np.log(q[0] / q[1])
                        d[k] += 2 * len(i) * (q[0] - q[1] - obs * lr).sum()
                        v[k] += 4 * len(i) * (obs * lr**2).sum()
                print(f"{label}: truth {truth} data {data} model rates x{a_f:g} field x{a_b:g} bad: Delta <10 {d[0]:+.1f}  10-30 {d[1]:+.1f}  R<30 {d.sum():+.1f} +- {np.sqrt(v.sum()):.1f}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:2])
