#!/usr/bin/env python3
"""Quick look: fast-star astrometric columns, production pixel map near the centre, star counts (core_tail design)."""

import json
import numpy as np
from astropy.io import fits

W = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"
a = fits.open(W + "/addback_ell/data/astrometry.fits", memmap=True)[1].data
print(a.columns.names)
FAST = dict(A=532867, B=475236, C=1422379, D=476492, E=509644, F=476467, G=510061)
ids = np.asarray(a["ID"])
for k, v in FAST.items():
    i = int(np.flatnonzero(ids == v)[0])
    print(
        k,
        {
            c: (float(a[c][i]) if np.issubdtype(np.asarray(a[c][i]).dtype, np.number) else str(a[c][i]))
            for c in a.columns.names
        },
    )
# distribution of key columns for comparison (R<5")
RA0, DE0 = 201.696833, -47.479569
ra, de = np.radians(np.asarray(a["RA"], float)), np.radians(np.asarray(a["DEC"], float))
r0, d0 = np.radians(RA0), np.radians(DE0)
xW = -np.cos(de) * np.sin(ra - r0) * 206264.806
yN = (np.sin(de) * np.cos(d0) - np.cos(de) * np.sin(d0) * np.cos(ra - r0)) * 206264.806
R = np.hypot(xW, yN)
hq = np.load(W + "/addback_ell/data/hst_hq_mask.npy")
q = np.load(W + "/dr4std/imbh_diag/t3_pack_nomember/masks/hst_q_mask.npy")
m = R < 5
for c in a.columns.names:
    col = np.asarray(a[c])
    if np.issubdtype(col.dtype, np.number) and c not in ("ID", "RA", "DEC"):
        qq = col[m & q]
        nq = col[m & ~q]
        print(
            f"{c:28s} q: {np.nanpercentile(qq, [1, 50, 99]).round(4).tolist()}  notq: {np.nanpercentile(nq, [1, 50, 99]).round(4).tolist() if nq.size else []}"
        )
print("R<5: N all", int(m.sum()), "q", int((m & q).sum()), "hq", int((m & hq).sum()))
# production pixel map, x-West grid as stars_to_bins
tok = open(W + "/addback_ell/ref_xwest/hst_veldist_bins.dat").read().split()
pix = np.array(tok[2:], int).reshape(117, 118)
x0, y0, ps = -290.0, -275.0, 5.0
iy, ix = np.indices(pix.shape)
cx, cy = x0 + (ix + 0.5) * ps, y0 + (iy + 0.5) * ps
rc = np.hypot(cx, cy)
near = np.unique(pix[rc < 25]) - 1
out = {}
for b in near:
    s = pix == b + 1
    # pixel corner radii
    rmin = float(np.min(np.hypot(np.clip(0, cx[s] - 2.5, cx[s] + 2.5), np.clip(0, cy[s] - 2.5, cy[s] + 2.5))))
    rmax = float(np.max(np.hypot(np.abs(cx[s]) + 2.5, np.abs(cy[s]) + 2.5)))
    ins = (np.floor((xW - x0) / ps).astype(int), np.floor((yN - y0) / ps).astype(int))
    out[int(b)] = dict(npix=int(s.sum()), rmin=round(rmin, 2), rmax=round(rmax, 2), rcen=round(float(rc[s].mean()), 2))
okx = (xW > x0) & (yN > y0) & (xW < x0 + 590) & (yN < y0 + 585)
ixs = np.floor((xW[okx] - x0) / ps).astype(int)
iys = np.floor((yN[okx] - y0) / ps).astype(int)
apid = np.full(len(xW), -1)
apid[okx] = pix[iys, ixs] - 1
for b in out:
    s = apid == b
    out[b].update(n_hq=int((s & hq).sum()), n_q=int((s & q).sum()))
print(json.dumps(dict(sorted(out.items(), key=lambda kv: kv[1]["rcen"])), indent=0))
