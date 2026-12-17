#!/bin/bash
# Track-3 Pack v2 (v2_gg_floor) Assembly & Uniform Floor Verification
# Run AFTER run_hst_gg_shard0.sh, run_hst_gg_shard1.sh, and run_gaia_los_gg.sh complete.
# Writes to clean versioned $W/dr4std/pack_v2_gg_floor/ (NEVER modifies $W/dr4std/pack_v2/).
# Footprint: 1 core, peak RAM <= 2 GB, wall time ~30 s.
set -euo pipefail

W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
source "$W/env.sh"

PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python
SCRIPTS="$W/dr4std/pack_v2_scripts"
PROD="$W/dr4std/grid/input/NGC5139_dr4grid_xeast"
WORK="$W/dr4std/pack_v2_gg_work"
OUT="$W/dr4std/pack_v2_gg_floor"

export PYTHONPATH="$W/veldist/src:$W/pylib:$SCRIPTS"

echo "=== [1/3] Assembling 1,406 HST PM gg_core+floor checkpoints -> x-East ==="
nice -n 19 "$PY" -u -W ignore "$SCRIPTS/rebuild_hst_pm_gg.py" \
  --ckpt-dir "$WORK/hst_ckpt" \
  --out-dir "$WORK/hst" \
  --prior gg_core \
  --num-warmup 300 \
  --num-samples 1000 \
  --target-accept-prob 0.92 \
  --pad-bucket 256 \
  --assemble-only

echo "=== [2/3] Building & verifying $OUT via build_pack_v2.py + check_pack_v2.py ==="
nice -n 19 "$PY" -u -W ignore "$SCRIPTS/build_pack_v2.py" \
  --prod-pack "$PROD" \
  --hst-dir "$WORK/hst/xeast" \
  --gaia-dir "$WORK/gaia/xeast" \
  --muse-dir "$WORK/muse_xeast" \
  --rvs-dir "$WORK/rvs_xeast" \
  --mge-file "$SCRIPTS/mge_dr4_floor2.ecsv" \
  --out "$OUT" \
  --overwrite

echo "=== [3/3] Auditing uniform multinomial floor compliance across all 4 datasets ==="
"$PY" - <<'PY'
import numpy as np
from astropy.table import Table
from pathlib import Path

P = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/pack_v2_gg_floor")
for fn in ("hst_veldist_pm_2dhist.npz", "gaia_veldist_pm_2dhist.npz"):
    z = np.load(P / fn)
    h = np.asarray(z["PM_2dhist"], float)
    s = np.asarray(z["PM_2dhist_sigma"], float)
    n = np.asarray(z["nstarbin"], float)[:, None, None]
    sc = h.sum(axis=(1, 2), keepdims=True)
    hn, sn = h / sc, s / sc
    sfl = np.sqrt(np.maximum(hn, 1.0 / n) / n)
    ratio = sn / np.maximum(sfl, 1e-30)
    assert float(ratio.min()) >= 0.9999, f"{fn}: floor violated {ratio.min()}"
    print(f"[FLOOR OK] {fn}: n_ap={h.shape[0]}, sum(H)=[{sc.min():.4f},{sc.max():.4f}], "
          f"min(s/s_fl)={ratio.min():.6f}, frac_at_floor={(ratio < 1.0001).mean():.3f}, "
          f"med(N*s^2/h)={np.median(n * sn**2 / np.maximum(hn, 1e-30)):.4f}")

for fn in ("veldist_kinematics.ecsv", "rvs_veldist_kinematics.ecsv"):
    t = Table.read(P / fn)
    nv = int(t.meta["nvbins"])
    h = np.column_stack([np.asarray(t[f"losvd_{j}"], float) for j in range(nv)])
    s = np.column_stack([np.asarray(t[f"dlosvd_{j}"], float) for j in range(nv)])
    n = np.asarray(t["bin_flux"], float)[:, None]
    sc = h.sum(axis=1, keepdims=True)
    hn, sn = h / sc, s / sc
    sfl = np.sqrt(np.maximum(hn, 1.0 / n) / n)
    ratio = sn / np.maximum(sfl, 1e-30)
    assert float(ratio.min()) >= 0.9999, f"{fn}: floor violated {ratio.min()}"
    print(f"[FLOOR OK] {fn}: n_ap={len(t)}, prior={t.meta.get('veldist_prior')}, "
          f"row_sum=[{sc.min():.6f},{sc.max():.6f}], min(s/s_fl)={ratio.min():.6f}, "
          f"frac_at_floor={(ratio < 1.0001).mean():.3f}, "
          f"med(N*s^2/h)={np.median(n * sn**2 / np.maximum(hn, 1e-30)):.4f}")
PY

echo "=== PACK_V2_GG_FLOOR COMPLETE ==="
ls -lh "$OUT"
