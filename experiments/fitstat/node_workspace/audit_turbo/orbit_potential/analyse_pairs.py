"""T1x analysis: pairwise per-bundle L1 and coherent-bias L1 between variants (same orbits, shift 0.0).

Decisive comparisons, per (family, shell) and in total:
  CODE    legacy  vs turbo        (the production change)
  NOISE_T turbo   vs turbo_a098   (trajectory noise of the production code: RTOL 1e-5 -> 0.98e-5)
  NOISE_L legacy  vs legacy_a098  (same for legacy)
  POT     legacy  vs h1           (potential only, legacy integrator)    and  h2 vs turbo (potential only, new integrator)
  INH     h1      vs turbo        (dither_rtol inheritance + flags, new potential)  and  legacy vs h2
Reading: CODE / NOISE ~ 1 and coherent CODE / NOISE ~ 1 -> the change is indistinguishable from chaotic
re-integration (no systematic). POT ~ CODE and INH ~ NOISE -> the difference is the legacy interpolation.
"""
import glob
import json
import re
import sys

import numpy as np

sys.path.insert(0, "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/audit_turbo/orbit_potential")
import analyse_t1 as a  # noqa: E402

D = a.D
PAIRS = {"CODE": ("legacy", "turbo"), "NOISE_T": ("turbo", "turbo_a098"), "NOISE_L": ("legacy", "legacy_a098"),
         "POT_Lint": ("legacy", "h1"), "POT_Tint": ("h2", "turbo"), "INH_Tpot": ("h1", "turbo"),
         "INH_Lpot": ("legacy", "h2")}
KEYS = ("losvd", "pm", "qgrid")


def main():
    tags = sorted(t.split("legacy_s0.0_")[1] for t in glob.glob(f"{D}/legacy_s0.0_*"))
    tot = {p: {k: [0.0, 0.0] for k in KEYS} for p in PAIRS}
    out = {}
    for tag in tags:
        fam = tag.split("_E")[0]
        n_orb = int(re.search(r"(\d+)\s+\[orbits to integrate",
                              open(f"{D}/legacy_s0.0_{tag}/infil/{fam}.in").read()).group(1))
        V = {}
        for v in ("legacy", "turbo", "turbo_a098", "legacy_a098", "h1", "h2"):
            try:
                V[v] = a.load(f"{D}/{v}_s0.0_{tag}", fam, n_orb)
            except FileNotFoundError:
                pass
        row = {}
        for p, (x, y) in PAIRS.items():
            if x not in V or y not in V:
                continue
            row[p] = {}
            for k in KEYS:
                d = V[x][k] - V[y][k]
                l1, bias = float(np.abs(d).sum(1).sum()), float(np.abs(d.sum(0)).sum())
                row[p][k] = (float(np.median(np.abs(d).sum(1))), bias)
                tot[p][k][0] += l1
                tot[p][k][1] += bias
        out[tag] = row
        print(f"{tag:14s} " + " | ".join(f"{p} " + " ".join(f"{row[p][k][0]:.2g}/{row[p][k][1]:.2g}" for k in KEYS)
                                       for p in row))
    print("TOTAL (sum per-bundle L1 / sum coherent-bias L1), keys losvd pm qgrid")
    for p in PAIRS:
        print(f"  {p:9s} " + "  ".join(f"{k} {tot[p][k][0]:.3g}/{tot[p][k][1]:.3g}" for k in KEYS))
    for k in KEYS:
        n = tot["NOISE_T"][k]
        if n[0] > 0:
            print(f"  RATIO {k}: CODE/NOISE_T per-bundle {tot['CODE'][k][0] / n[0]:.2f}, coherent {tot['CODE'][k][1] / n[1]:.2f};"
                  f" POT_Lint/CODE {tot['POT_Lint'][k][0] / max(tot['CODE'][k][0], 1e-300):.2f};"
                  f" INH_Tpot/NOISE_T {tot['INH_Tpot'][k][0] / n[0]:.2f}")
    json.dump({"per_tag": out, "total": tot}, open(f"{D}/summary_x.json", "w"), indent=1)


if __name__ == "__main__":
    main()
