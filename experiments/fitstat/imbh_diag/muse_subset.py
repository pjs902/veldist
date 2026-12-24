#!/usr/bin/env python3
"""Doc 25, test R1-7: are the MUSE stars a kinematically colder subset of the cluster stars at the same place?

HST proper-motion dispersion of the stars with a good MUSE velocity, divided by that of all HST stars with F814W < 18.5 in the same MUSE apertures.
Dispersion: pooled over apertures about each aperture's mean, measurement errors subtracted. The errors of the ratio come from resampling stars.
Edge zone: the six apertures with the largest listed radius. Usage: run_relinked.sh musesubset
"""
import numpy as np
import pandas as pd

import build_muse_los_pack as M
import build_t3_pack as B
import t4


def sigma(v, e2, a, w):
    """Pooled one-dimensional dispersion for star weights w (resampling counts)."""
    n = np.bincount(a, w)
    mean = np.stack([np.bincount(a, w * x) for x in v.T], 1) / np.maximum(n, 1)[:, None]
    keep = n[a] > 1
    d2 = ((v - mean[a]) ** 2).mean(1) * n[a] / np.maximum(n[a] - 1, 1) - e2
    return np.sqrt((w * d2)[keep].sum() / w[keep].sum())


def main():
    ref, sel = M.read_ref_pack_grid(t4.PROD_PACK), B.selection_mask("prod")
    st, ph = B.load_hst_stars(sel), np.load(B.PHOT_NPZ)
    ids, mag = ph["ID"][sel], ph["mag814"][sel]
    c = pd.read_csv(t4.MUSE_CSV, usecols=["ID", "RVel", "e_RVel", "selection_hq_los", "selection_hq_astrometry_and_membership"])
    c = c[(c.selection_hq_los == 1) & (c.selection_hq_astrometry_and_membership == 1)].dropna()
    muse = np.isin(ids, c.ID[c.ID != 999999]) & (ids != 999999)
    a = M.assign_stars_to_ref_bins(st["x"], st["y"], ref)
    ra, v = np.hypot(ref["xb_w"], ref["yb"]), np.stack([st["pm1"], st["pm2"]], 1)
    e2 = np.trace(st["cov"], axis1=1, axis2=2) / 2
    print(f"MUSE stars {len(c)}, found in the HST sample {muse.sum()}, of these F814W < 18.5: {(muse & (mag < 18.5)).sum()}")
    zones = {"120-240 arcsec": np.flatnonzero((ra >= 120) & (ra < 240)) + 1, "six edge apertures": np.argsort(ra)[-6:] + 1,
             "< 120 arcsec": np.flatnonzero(ra < 120) + 1, "240 arcsec to the edge apertures": np.setdiff1d(np.flatnonzero(ra >= 240) + 1, np.argsort(ra)[-6:] + 1)}
    rng = np.random.default_rng(25)
    for name, z in zones.items():
        i = np.flatnonzero(np.isin(a, z) & np.isfinite(v).all(1))
        out = []
        for num in (muse[i], muse[i] & (mag[i] < 18.5)):
            den, r = mag[i] < 18.5, []
            for k in range(201):
                w = np.ones(len(i)) if k == 0 else rng.multinomial(len(i), np.full(len(i), 1 / len(i))).astype(float)
                r.append((sigma(v[i], e2[i], a[i], w * num), sigma(v[i], e2[i], a[i], w * den)))
            r = np.array(r)
            q = r[:, 0] / r[:, 1]
            out.append(f"{q[0]:.3f} +- {q[1:].std():.3f} ({num.sum()} of {den.sum()} stars, {r[0, 0]:.2f} / {r[0, 1]:.2f} km/s)")
        rad = np.hypot(st["x"][i], st["y"][i])[muse[i]].mean()
        print(f"R1-7 {name}: mean radius of the MUSE stars {rad:.0f}; ratio, all MUSE stars {out[0]}; MUSE stars with F814W < 18.5 {out[1]}", flush=True)


if __name__ == "__main__":
    main()
