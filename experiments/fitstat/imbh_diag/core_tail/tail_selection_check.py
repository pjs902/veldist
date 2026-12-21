#!/usr/bin/env python3
"""Who carries the core tail: q (oMEGACat hq astrometry) vs qa-only (Haeberle+24 cuts) stars, by speed and radius."""

import json
import numpy as np
import build_core_tail as B

g = B.core_geometry()
s = B.load_core_stars(g, "union")
sp = np.hypot(s["pm1"], s["pm2"])
r = np.hypot(s["x"], s["y"])
chi = np.maximum(s["chi2x"], s["chi2y"])
out = {}
for lab, m in (("all", r < 99), ("R<3", r < 3), ("R<10", r < 10)):
    for lo, hi in ((0, 40), (40, 60), (60, 1e3), (70, 1e3)):
        k = m & (sp >= lo) & (sp < hi)
        out[f"{lab} v{lo}-{hi:g}"] = dict(
            N=int(k.sum()),
            q=int((k & s["q"]).sum()),
            qa_only=int((k & ~s["q"]).sum()),
            med_chi2_q=float(np.median(chi[k & s["q"]])) if (k & s["q"]).any() else None,
            med_chi2_qaonly=float(np.median(chi[k & ~s["q"]])) if (k & ~s["q"]).any() else None,
        )
fast = [
    (int(i), round(float(a), 2), round(float(b), 1), bool(c))
    for i, a, b, c in zip(s["ids"][sp > 60], r[sp > 60], sp[sp > 60], s["q"][sp > 60])
]
out["stars_v_gt_60 (id, R, v, q)"] = sorted(fast, key=lambda t: t[1])
off = (np.abs(s["pm1"]) > 147.6) | (np.abs(s["pm2"]) > 147.6)
out["off_grid"] = [(int(i), round(float(a), 2), round(float(b), 1)) for i, a, b in zip(s["ids"][off], r[off], sp[off])]
print(json.dumps(out, indent=1))
