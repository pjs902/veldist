"""Doc 25, test R1-10: could the fast stars at R < 3" be a chance selection of field stars and bad measurements?

Reads selection_sample.parquet (selection_vs_velocity.py). Expected number: stars passing the same cuts at 10-30", scaled by area or by the number of
all passing stars, whichever is larger; counting error of the expectation included (gamma-Poisson). Usage: python3 chance_fast.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import nbinom

V, RIN, ROUT = 62.0, 10.0, 30.0
d = pd.read_parquet(Path(__file__).parent / "selection_sample.parquet")
for name, ok in (("Haeberle cuts", d["c_Haeberle qa (all)"]), ("Haeberle cuts and F814W < 23", d["c_Haeberle qa (all)"] & (d.mag < 23)), ("our HQ cut", d["c_HQ (selection_hq_astrometry)"])):
    s = d[ok.astype(bool)]
    out = s[(s.R >= RIN) & (s.R < ROUT)]
    b = int((out.v > V).sum())
    for r in (1, 2, 3, 4, 5):
        k = s[s.R < r]
        n, f = int((k.v > V).sum()), max(r**2 / (ROUT**2 - RIN**2), len(k) / len(out))
        # Poisson(f * lam) with lam ~ Gamma(b + 1): negative binomial
        p = nbinom.sf(n - 1, b + 1, 1 / (1 + f))
        print(f"R1-10 {name}: R < {r} arcsec {n} fast of {len(k)}; at 10-30 arcsec {b} of {len(out)}; expected {f * b:.2f}, probability {p:.2g}")
s = d[d["c_Haeberle qa (all)"].astype(bool) & (d.v > V) & (d.R < 5)].sort_values("R")
print(s[["id", "R", "v", "verr", "mag"]].to_string(index=False))
assert np.isclose(nbinom.sf(0, 1, 0.5), 0.5)
