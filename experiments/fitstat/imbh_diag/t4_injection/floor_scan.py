#!/usr/bin/env python3
"""Doc 24, A6b floor check: HST Delta(IMBH - null) by radius of the solved asiown / asiownB fits, for several floors in h0 and for the
exact expected Poisson deviance 2 n sum(t ln(t/m) - t + m) of the error-blurred model m against the blurred truth t (no h0; eps = flat fraction
in m only as a numerical guard). Usage: run_relinked.sh floor MODE PACK
"""
import sys

import asimov
import numpy as np
import resolve_linked as r
import t4
from linked_bins import blur

SHELLS = (("<10", 0, 10), ("10-30", 10, 30), ("30-100", 30, 100), ("100-300", 100, 300), (">300", 300, 1e9))


def deviance(z, st, members, h, models, eps):
    e = np.linspace(-float(z["vxrange"]), float(z["vxrange"]), r.K + 1)
    out = np.zeros((len(models), len(h)))
    for a, idx in enumerate(members):
        sg = np.sqrt(np.diagonal(st["cov"][idx], axis1=1, axis2=2))
        for i in np.array_split(np.argsort(sg.sum(1)), min(5, len(idx))):
            B = np.kron(blur(e, sg[i, 0].mean()), blur(e, sg[i, 1].mean()))
            t = B @ h[a]
            for j, m in enumerate(models):
                mu = np.maximum(B @ ((1 - eps) * m[a] + eps / r.K**2), 1e-300)
                out[j, a] += 2 * len(i) * (np.where(t > 0, t * np.log(np.maximum(t, 1e-300) / mu), 0) - t + mu).sum()
    return out


def main(mode, pack):
    st, members = t4.hst_stars()
    with np.load(asimov.OUT / "packs" / pack / "hst_veldist_pm_2dhist.npz") as f:
        z = {k: f[k] for k in ("xbin", "ybin", "vxrange")}
    with np.load(t4.HERE / "truth" / f"truth_{pack.split('_')[1]}.npz") as f:
        h = np.maximum(f["h_hst_pm"], 0)
    h = h / h.sum(1, keepdims=True)
    models = [np.load(next((r.OUT / "resolve" / f"{mode}_{pack}").glob(p + "/hst_h.npy"))) for p in (("orblib_000_000*", "orblib_000_001*") if mode.endswith("B") else tuple(asimov.PAIR.values()))]
    rad = np.hypot(z["xbin"], z["ybin"])

    def show(tag, q):
        d = q[0] - q[1]
        print(mode, pack, tag, {k: round(float(d[(rad >= a) & (rad < b)].sum()), 1) for k, a, b in SHELLS}, "R<30", round(float(d[rad < 30].sum()), 1),
              "true model", round(float(q[0 if "imbh" in pack else 1].sum()), 1), flush=True)

    for floor in (1e-4, 1e-3, 1e-2, 1e-1):
        L = r.asimov_terms(z, st, members, h, floor)[0]
        show(f"floor {floor:g}", np.array([[((x @ d) ** 2).sum() for x, d in zip(L, m - h, strict=True)] for m in models]))
    for eps in (0, 1e-4, 1e-3):
        show(f"exact deviance eps {eps:g}", deviance(z, st, members, h, models, eps))


if __name__ == "__main__":
    main(*sys.argv[1:3])
