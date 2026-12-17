#!/usr/bin/env python
"""Compare test_v3_same_library cells: python compare_v3.py base_r1 v3_r1 [v3_r1_polish ...] (first = reference)."""
import json, sys
import numpy as np
H = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/tmp/dyn_v3/runs"
tags = sys.argv[1:]
R = {t: json.load(open(f"{H}/{t}/result.json")) for t in tags}
Wt = {t: np.load(f"{H}/{t}/weights.npy") for t in tags}
r0, w0 = R[tags[0]], Wt[tags[0]]
F = {t: np.load(f"{H}/{t}/fingerprint.npz") for t in tags}
def frel(t):  # max relative difference of the Gram fingerprint (q, diag P, P r) vs the reference
    return max(float(np.abs(F[t][k] - F[tags[0]][k]).max() / np.abs(F[tags[0]][k]).max()) for k in ("q", "diagP", "Pr"))
for t in tags:
    r, w = R[t], Wt[t]
    m = r["meta"]
    print(f"{t:22s} wall {r['wall_s']:7.0f}s gram {r.get('gram_s', float('nan')):6.0f}s "
          f"admm_it {m.get('admm_iterations')} polished {m.get('admm_polished', '-')} gap {m.get('admm_polish_gap', '-')} "
          f"rss {r['peak_rss_gib']:.1f}GiB  P_same {r.get('sha_P') == r0.get('sha_P')} q_same {r.get('sha_q') == r0.get('sha_q')} fp_rel {frel(t):.1e}  "
          f"max|dw| {np.abs(w - w0).max():.2e} supp {int((w > 0).sum())} symdiff {int(((w > 0) != (w0 > 0)).sum())} "
          f"dchi2 {r['new']['chi2'] - r0['new']['chi2']:+.3e} dkin {r['new']['kinchi2'] - r0['new']['kinchi2']:+.3e} "
          f"kl_pen {m.get('ridge_kl_penalty', '-')}")
