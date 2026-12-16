#!/usr/bin/env python3
"""Fast 16-thread Fix-1/3b check on 007_001 (12.3k M_sun) for immediate comparison vs cf01 (100 M_sun)."""
import json, logging, os, shutil, sys, time
logging.disable(logging.WARNING)
W = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"
sys.path.insert(0, f"{W}/dynamite-turbo")
sys.path.insert(0, f"{W}/dr4std/diagnostics")

import test_v2_eim_and_weights as tv

t0 = time.perf_counter()
os.makedirs(tv.WORK, exist_ok=True)
os.makedirs(tv.STAGE, exist_ok=True)
st, dst_out, row_idx = tv._stage_any(tv.GRID_OUT, "orblib_007_001/ml02.91/", "m701_fast")
out = {"m_bh": 12287.17, "rel_dir": "orblib_007_001/ml02.91/", "regimes": {}}
try:
    # Evaluate existing baseline weights in 10s (no re-solve needed!)
    from astropy.table import Table
    import numpy as np
    w_base = np.asarray(Table.read(f"{tv.GRID_OUT}/models/orblib_007_001/ml02.91/orbit_weights.ecsv")["weights"], dtype=np.float64)
    out["regimes"]["baseline"] = tv._eval_unweighted_detailed(dst_out, row_idx, w_base)
    ev = out["regimes"]["baseline"]
    h = ev["hst_ring_chi2"]
    in100 = sum(h.get(k, 0.0) for k in ("hst_0_15", "hst_15_30", "hst_30_50", "hst_50_100"))
    out_h = h.get("hst_100_320", 0.0) + h.get("hst_320_400", 0.0)
    print(f"  [eval  baseline            ] kin={ev['kinchi2_unweighted']:9.1f} | HST(<100\")={in100:8.1f} HST(>100\")={out_h:9.1f} | Gaia={ev['per_ds_kin'].get('gaia_pm',0):8.1f} MUSE={ev['per_ds_kin'].get('veldist',0):6.1f} LVM={ev['per_ds_kin'].get('lvm',0):6.1f} RVS={ev['per_ds_kin'].get('rvs',0):6.1f} | mass1%={ev['mass_intr_1pct']:7.1f} massF={ev['mass_intr_floor1e6']:6.1f}", flush=True)

    for r_tag, rel_err, abs_floor, ds_w in [tv.REGIMES[1], tv.REGIMES[3]]:
        w = tv._solve_one(dst_out, row_idx, rel_err=rel_err, abs_floor=abs_floor, ds_weights=ds_w, tag=r_tag)
        ev = tv._eval_unweighted_detailed(dst_out, row_idx, w)
        out["regimes"][r_tag] = ev
        h = ev["hst_ring_chi2"]
        in100 = sum(h.get(k, 0.0) for k in ("hst_0_15", "hst_15_30", "hst_30_50", "hst_50_100"))
        out_h = h.get("hst_100_320", 0.0) + h.get("hst_320_400", 0.0)
        print(f"  [eval  {r_tag:20s}] kin={ev['kinchi2_unweighted']:9.1f} | HST(<100\")={in100:8.1f} HST(>100\")={out_h:9.1f} | Gaia={ev['per_ds_kin'].get('gaia_pm',0):8.1f} MUSE={ev['per_ds_kin'].get('veldist',0):6.1f} LVM={ev['per_ds_kin'].get('lvm',0):6.1f} RVS={ev['per_ds_kin'].get('rvs',0):6.1f} | mass1%={ev['mass_intr_1pct']:7.1f} massF={ev['mass_intr_floor1e6']:6.1f}", flush=True)
        with open(f"{W}/dr4std/diagnostics/v2_eim_701_fast.json", "w") as f:
            json.dump(out, f, indent=2)
finally:
    shutil.rmtree(st, ignore_errors=True)
print(f"DONE in {(time.perf_counter()-t0)/60.0:.1f} min", flush=True)
