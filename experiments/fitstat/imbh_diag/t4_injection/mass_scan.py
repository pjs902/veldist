#!/usr/bin/env python3
"""Doc 24, test B7: which black hole masses can the binned HST stars at R < 30" exclude?

Noise-free, exact likelihood, weights fixed at the asiownB / asiownH fits (own masses, independent libraries), eta shift fitted with its prior
as in eta_groups.exact (injected -0.05). D(M) = 2 sum_a N_a KL(truth | model M), minus the value of the model with the true mass (orbit noise).
For typical data -2 ln L rises by D(M) above its minimum, so D = 4 and 9 are the expected 2 and 3 sigma limits.
sqrt(D) is interpolated linearly in M on each side of the true mass.
Usage: run_relinked.sh massscan
"""
import json

import numpy as np

import asimov
import t4
from equip_scan import ETA_SD, stretch
from eta_groups import D_TRUE, K, OUT, R_CORE, factors, star_table
from linked_bins import blur

CUTS, FLOORS, DS = (18.5, 19.5), (1e-4, 3e-3), np.linspace(-0.15, 0.15, 7)


def models(t, modes=("asiownB", "asiownH")):
    """{M_BH: histograms} of all fits to truth t."""
    from astropy.table import Table

    h = {}
    for mode in modes:
        for f in (OUT / f"resolve/{mode}_A_{t}_prod").glob("*/hst_h.npy"):
            h[float(Table.read(f.parent / "NGC5139_output/all_models.ecsv")["m-bh"][0])] = np.maximum(np.load(f), 0)
    return dict(sorted(h.items()))


def misfit(t, h):
    """2 N KL [floor, cut, model, d], cumulative in the cuts."""
    st, members, mag, _, eta, lnm = star_table()
    with np.load(asimov.OUT / f"packs/A_{t}_prod/hst_veldist_pm_2dhist.npz") as z:
        core, half = np.flatnonzero(np.hypot(z["xbin"], z["ybin"]) < R_CORE), float(z["vxrange"])
    e = np.linspace(-half, half, K + 1)
    truth = np.maximum(np.load(t4.HERE / f"truth/truth_{t}.npz")["h_hst_pm"], 0)
    kl = np.zeros((len(FLOORS), len(CUTS), len(h), len(DS)))
    lo = (-np.inf, *CUTS[:-1])

    def mix(x, c):
        return (1 - c) * x / x.sum() + c / K**2

    for a in core:
        for g, cut in enumerate(CUTS):
            i = members[a][(mag[members[a]] >= lo[g]) & (mag[members[a]] < cut)]
            if not len(i):
                continue

            def widen(d, i=i):
                f = np.sort(factors(eta[i], lnm[i], d))
                return sum(len(p) * np.kron(*[stretch(e, p.mean())] * 2) for p in np.array_split(f, min(8, len(f)))) / len(f)

            sg = np.sqrt(np.diagonal(st["cov"][i], axis1=1, axis2=2))
            bl = [(len(q), np.kron(blur(e, sg[q, 0].mean()), blur(e, sg[q, 1].mean()))) for q in np.array_split(np.argsort(sg.sum(1)), min(5, len(i)))]
            x0, w = widen(D_TRUE) @ truth[a], [widen(d) for d in DS]
            for k, c in enumerate(FLOORS):
                p = [(n, b, b @ mix(x0, c)) for n, b in bl]
                for j, y in enumerate(h.values()):
                    for m, wd in enumerate(w):
                        x = mix(wd @ y[a], c)
                        for n, b, pp in p:
                            q = b @ x
                            kl[k, g, j, m] += 2 * n * (pp @ np.log(pp / q) - pp.sum() + q.sum())
    return np.cumsum(kl, 1)


def crossing(m, d, i0, level):
    """Masses below and above m[i0] where sqrt(d) reaches sqrt(level); nan if not reached inside the models."""
    s, out = np.sqrt(np.maximum(d, 0)) - np.sqrt(level), []
    for idx in (range(i0, 0, -1), range(i0, len(m) - 1)):
        step = -1 if idx.step < 0 else 1
        out.append(next((m[i] - s[i] * (m[i + step] - m[i]) / (s[i + step] - s[i]) for i in idx if s[i] <= 0 < s[i + step]), np.nan))
    return out


def main():
    assert np.allclose(crossing(np.array([0.0, 1, 2, 3]), np.array([4.0, 1, 0, 4]), 2, 1.44), [0.8, 2.6])
    out = {}
    for t in asimov.PAIR:
        h = models(t)
        m = np.array(list(h))
        assert len(m) == 6, m
        i0 = int(np.argmin(np.abs(m - (38649.4 if t == "imbh" else 165.0))))
        kl = misfit(t, h)
        for k, c in enumerate(FLOORS):
            for g, cut in enumerate(CUTS):
                q = (kl[k, g] + (DS / ETA_SD) ** 2).min(1)
                d = q - q[i0]
                lim = {n: crossing(m, d, i0, n**2) for n in (2, 3)}
                away = np.abs(np.arange(len(m)) - i0)
                mono = bool(all(np.all(np.diff(d[side][np.argsort(away[side])]) > 0) for side in (slice(0, i0 + 1), slice(i0, None))))
                out[f"{t} {cut} {c}"] = {"m": m.tolist(), "D": d.tolist(), "limits": lim, "monotonic": mono}
                print(f"B7 truth {t} F814W < {cut} floor {c}: D " + "  ".join(f"{x / 1e4:.2f}e4: {y:+.1f}" for x, y in zip(m, d, strict=True))
                      + f";  misfit of the true mass {q[i0]:.1f}, rises both ways {mono};  2 sigma {lim[2][0]:.3g} - {lim[2][1]:.3g}, 3 sigma {lim[3][0]:.3g} - {lim[3][1]:.3g}", flush=True)
    (OUT / "b7.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
