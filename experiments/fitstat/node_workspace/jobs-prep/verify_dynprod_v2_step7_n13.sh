#!/usr/bin/env bash
# Step-7-only E2E production API verification of $W/dynamite-prod-v2 (feature/production @ 9da0f3d)
# on the real compressed .bz2 45,000-orbit library `orblib_012_002/ml02.91/`.
#
# Exercises the real production .bz2 + libfast_orblib.so + libmf_nnls.so (`nnls_solver: mf_wseqp`,
# `precision: mixed`, `ridge_mode: pearson_kl_mrad`, `lambda=10`, `fix1b`) pipeline end-to-end
# and asserts exact parity against the certified ADMM reference (`step0_012_plain_kl10_fix1b`):
#   - certified == True, polish_gap <= 1e-10 (expect <= 1e-16)
#   - nnz == 3251, supp_symdiff == 0, max|dw| < 1e-8, |dchi2_kin| < 1e-2 (chi2_kin = 522,887.82)
#
# Footprint: 16 cores, ~26 GiB peak RAM, ~3 min wall time on astro-node-13.
set -euo pipefail

W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
E=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl
PY="$E/bin/python"
DYN="$W/dynamite-prod-v2"

unset OMP_PROC_BIND OMP_PLACES KMP_AFFINITY || true
export GOMP_SPINCOUNT=0
export MKL_THREADING_LAYER=GNU
export MKL_ENABLE_INSTRUCTIONS=AVX512_E4
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16
export OPENBLAS_NUM_THREADS=16

hostname
git -C "$DYN" log -n 2 --oneline

PYTHONPATH="$DYN" "$PY" -u - <<'PYEOF'
from __future__ import annotations

import json
import os
import resource
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import yaml
from astropy.table import Table

import dynamite as dyn
from dynamite import _fast_orblib, _mf_nnls, _qp_gram

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
GRID = W / "dr4std/grid"
GRID_OUT = GRID / "NGC5139_output"
SRC_MOD = GRID_OUT / "models/orblib_012_002"
REF_DIR = W / "nnls_hillclimb/runs/step0_012_plain_kl10_fix1b"

assert _fast_orblib.available(), "libfast_orblib.so not loaded!"
assert _mf_nnls.available(), "libmf_nnls.so not loaded!"
assert _qp_gram.available(), "libqp_gram.so not loaded!"
print(f"Loaded dynamite from {dyn.__file__} (fast_orblib=OK, mf_nnls=OK, qp_gram=OK)", flush=True)

scratch = Path(tempfile.mkdtemp(prefix="verify_dynprod_v2_step7_", dir=str(W / "tmp")))
try:
    out_dir = scratch / "NGC5139_output"
    mod_dir = out_dir / "models/orblib_012_002"
    datfil = mod_dir / "datfil"
    (mod_dir / "ml02.91").mkdir(parents=True)
    datfil.mkdir(parents=True)

    # Symlink read-only inputs + ONLY the real production .bz2 archives and metadata into scratch datfil/
    for name in ("infil", "interpolgrid_v3", "fort.30"):
        src = SRC_MOD / name
        if src.exists():
            os.symlink(src, mod_dir / name)

    src_dat = SRC_MOD / "datfil"
    for item in src_dat.iterdir():
        n = item.name
        # Skip stale uncompressed _p*.dat temp files and .dens.npz caches so we test the real .bz2 path
        if n.endswith(".dens.npz") or ("_pm_hist_" in n and n.endswith(".dat")):
            continue
        os.symlink(item, datfil / n)

    shutil.copy2(GRID_OUT / "mass_aper.ecsv", out_dir / "mass_aper.ecsv")
    t_all = Table.read(GRID_OUT / "all_models.ecsv")
    row_i = [i for i, r in enumerate(t_all) if str(r["directory"]) == "orblib_012_002/ml02.91/"][0]
    t_all[[row_i]].write(out_dir / "all_models.ecsv", format="ascii.ecsv", overwrite=True)

    cfg = yaml.safe_load((GRID / "config_turbo_v3.yaml").read_text())
    cfg["io_settings"]["output_directory"] = str(out_dir) + "/"
    cfg["weight_solver_settings"].update(
        {
            "nnls_solver": "mf_wseqp",
            "mf_wseqp_precision": "mixed",
            "mf_wseqp_tol": 1.0e-10,
            "ridge_lambda": 0.0,
            "ridge_mode": "pearson_kl_mrad",
            "ridge_kl_lambda": 10.0,
            "ridge_kl_prior": "mass_radmass",
            "ridge_kl_prior_floor": 1.0e-5,
            "intrinsic_mass_mode": "shell_plus_outer_polar",
            "intrinsic_core_r_arcsec": 15.0,
            "intrinsic_shell_rel_err": 0.004,
            "intrinsic_polar_floor_rel": 0.02,
        }
    )
    cfg_path = scratch / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))

    c = dyn.config_reader.Configuration(
        str(cfg_path),
        reset_logging=True,
        user_logfile=str(scratch / "dynamite"),
        reset_existing_output=False,
    )
    model = c.all_models.get_model_from_row(0)
    orblib = dyn.orblib.LegacyOrbitLibrary(config=c, mod_dir=model.directory_noml, parset=model.parset)
    nnls = dyn.weight_solvers.NNLS(config=c, model=model)

    t0 = time.perf_counter()
    weights, chi2_tot, chi2_kin, _ = nnls.solve(orblib=orblib)
    wall_s = time.perf_counter() - t0
    rss_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2

    w_ref = np.load(REF_DIR / "weights.npy")
    ref_j = json.loads((REF_DIR / "result.json").read_text())
    max_dw = float(np.max(np.abs(weights - w_ref)))
    symd = int(np.sum((weights > 0.0) != (w_ref > 0.0)))
    dkin = float(chi2_kin) - float(ref_j["chi2_kin"])
    dtot = float(chi2_tot) - float(ref_j["chi2_tot"])
    nnz = int(np.count_nonzero(weights > 0.0))

    out = {
        "wall_s": round(wall_s, 3),
        "peak_rss_gib": round(rss_gib, 3),
        "chi2_tot": float(chi2_tot),
        "chi2_kin": float(chi2_kin),
        "dchi2_tot": dtot,
        "dchi2_kin": dkin,
        "max_abs_dw": max_dw,
        "supp_symdiff": symd,
        "nnz": nnz,
        "solver_info": nnls.solver_info,
    }
    print("\n=== STEP 7 PRODUCTION .BZ2 E2E VERIFICATION RESULT ===", flush=True)
    print(json.dumps(out, indent=2), flush=True)

    assert nnls.solver_info["certified"], "Solver did not certify!"
    assert nnls.solver_info["polish_gap"] <= 1e-10, f"gap={nnls.solver_info['polish_gap']}"
    assert nnz == 3251, f"Expected nnz=3251, got {nnz}"
    assert max_dw < 1e-8, f"max_dw={max_dw}"
    assert abs(dkin) < 1e-2, f"dkin={dkin}"
    assert symd == 0, f"symd={symd}"
    print("STEP 7 PRODUCTION .BZ2 45K E2E VERIFICATION PASSED!", flush=True)
finally:
    shutil.rmtree(scratch, ignore_errors=True)
PYEOF
