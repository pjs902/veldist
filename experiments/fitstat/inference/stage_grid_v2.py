#!/usr/bin/env python3
"""Stage the isolated Paper-1 omega Cen Grid v2 production directory ($W/dr4std/grid_v2/).

NEVER launches the production grid — strictly stages:
  - $W/dr4std/grid_v2/input/ (symlinks to frozen NGC5139_dr4grid_xeast + mge_seg_limepy_d017.ecsv)
  - $W/dr4std/grid_v2/config_v2.yaml (8D: m-bh, mscale-sbh, rscale-sbh>=0.85, q, p, u, ml, alpha-seg)
  - $W/dr4std/grid_v2/run_dr4grid_v2.sh (ready for $W/launch.sh after user Go approval)
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path
import yaml

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
BASE_CFG = W / "dr4std/grid/config_turbo_v3.yaml"
BASE_INPUT = W / "dr4std/grid/input/NGC5139_dr4grid_xeast"
SEG_MGE = W / "dr4std/option_b_ml/mge_seg_limepy_d017.ecsv"
GOOLD26 = W / "dr4std/inference/fast_stars_goold26.ecsv"

GRID_V2 = W / "dr4std/grid_v2"
GRID_V2_IN = GRID_V2 / "input"
GRID_V2_OUT = GRID_V2 / "NGC5139_output"

PARETO_WEIGHTS = {"veldist": 8.0, "hst_pm": 1.0, "lvm": 8.0, "gaia_pm": 4.0, "rvs": 8.0}


def main() -> None:
    GRID_V2.mkdir(parents=True, exist_ok=True)
    GRID_V2_IN.mkdir(parents=True, exist_ok=True)
    for item in BASE_INPUT.iterdir():
        dst = GRID_V2_IN / item.name
        if not dst.exists() and not dst.is_symlink():
            os.symlink(item, dst)
    shutil.copy2(SEG_MGE, GRID_V2_IN / SEG_MGE.name)

    cfg = yaml.safe_load(BASE_CFG.read_text())

    # 1. System components: honest null m-bh down to 100 Msun, physical rscale-sbh >= 0.85, Option-B seg
    cfg["system_components"]["bh"]["parameters"]["m"]["par_generator_settings"]["lo"] = 2.0
    cfg["system_components"]["bh"]["parameters"]["m"]["par_generator_settings"]["hi"] = 5.0
    cfg["system_components"]["sbh"]["parameters"]["mscale"]["par_generator_settings"]["lo"] = -0.60206
    cfg["system_components"]["sbh"]["parameters"]["mscale"]["par_generator_settings"]["hi"] = 0.30103
    cfg["system_components"]["sbh"]["parameters"]["rscale"]["par_generator_settings"]["lo"] = -0.07058
    cfg["system_components"]["sbh"]["parameters"]["rscale"]["par_generator_settings"]["hi"] = 0.30103
    cfg["system_components"]["seg"] = {
        "type": "MassSegregationMGE",
        "mge_pot": SEG_MGE.name,
        "include": True,
        "parameters": {
            "alpha": {
                "par_generator_settings": {"lo": 0.0, "hi": 2.0, "step": 0.25, "minstep": 0.05},
                "fixed": False,
                "value": 1.0,
                "logarithmic": False,
                "LaTeX": r"$\alpha_{\mathrm{seg}}$",
            }
        },
    }
    cfg["system_parameters"]["ml"]["par_generator_settings"]["lo"] = 2.1
    cfg["system_parameters"]["ml"]["par_generator_settings"]["hi"] = 3.4

    # 2. Orbit library: quad_nth=8, quad_nph=8 (6.25x lower outer 3D cell Poisson noise)
    cfg["orblib_settings"]["quad_nr"] = 40
    cfg["orblib_settings"]["quad_nth"] = 8
    cfg["orblib_settings"]["quad_nph"] = 8

    # 3. Weight solver: Fix 1A + Fix 1B + Fix 1C + Fix 3b
    ws = cfg["weight_solver_settings"]
    ws.pop("ridge_lambda", None)
    ws["ridge_mode"] = "uniform_w"
    ws["ridge_mu"] = 1.0e5
    ws["ridge_mu_cap"] = 10.0
    ws["intrinsic_mass_mode"] = "shell_plus_outer_polar"
    ws["intrinsic_core_r_arcsec"] = 15.0
    ws["intrinsic_shell_rel_err"] = 0.002
    ws["intrinsic_polar_floor_rel"] = 0.02
    ws["intrinsic_small_shell_thresh"] = 1.0e-6
    ws["intrinsic_small_shell_rel_err"] = 0.02
    ws["admm_tol"] = 1.0e-7
    ws["admm_alpha"] = 1.8
    ws["admm_rho"] = 0.3
    ws["admm_max_iters"] = 6000
    ws["dataset_weights"] = dict(PARETO_WEIGHTS)

    # 4. EscapeFeasibility: Goold+26 12-star table (NW offset) + soft tidal log P_bound at r_t=2800"
    ef_args = cfg["parameter_space_settings"]["generator_settings"]["escape_feasibility"]["args"]
    ef_args["fast_stars"] = str(GOOLD26)
    ig = cfg["parameter_space_settings"]["generator_settings"]["initial_guess"]
    ig["alpha-seg"] = 1.0
    ig["ml"] = 2.75

    # 5. Isolated I/O + dynamite-v2 legacy_fortran
    cfg["io_settings"]["input_directory"] = str(GRID_V2_IN) + "/"
    cfg["io_settings"]["output_directory"] = str(GRID_V2_OUT) + "/"
    cfg["legacy_settings"]["directory"] = str(W / "dynamite-v2/legacy_fortran")
    cfg["multiprocessing_settings"]["total_cores"] = 64
    cfg["multiprocessing_settings"]["ncpus"] = 12
    cfg["multiprocessing_settings"]["orblib_workers"] = 64
    cfg["multiprocessing_settings"]["orblib_mkl_threads"] = 16
    cfg["multiprocessing_settings"]["ncpus_weights"] = 3

    cfg_path = GRID_V2 / "config_v2.yaml"
    header = (
        "# Paper-1 omega Cen Gaia DR4 Grid v2 configuration (dynamite-v2)\n"
        "# Fixes landed: Fix 1A (uniform-in-w Vasiliev ridge), Fix 1B (exact 40-shell [0.4% err] + spherical core + outer polar floor),\n"
        "# Fix 1C (verified ADMM optimal), Fix 3b (Pareto dataset weights; kinchi2 in all_models.ecsv is weighted),\n"
        "# Option-B LIMEPY U-shaped M/L(r) (alpha-seg in [0,2.0]), physical sBH (rscale-sbh >= 0.85),\n"
        "# honest IMBH lower bound (100 Msun), Goold+26 12-star soft tidal EscapeFeasibility (r_t=2800\").\n"
    )
    cfg_path.write_text(header + yaml.safe_dump(cfg, sort_keys=False))
    print(f"Staged {cfg_path}")

    launch_sh = GRID_V2 / "run_dr4grid_v2.sh"
    launch_sh.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
W="{W}"
export PYTHONPATH="$W/dynamite-v2:$W/pocomc_pkgs:/nexus/posix0/MIA-astro-env/nneum/pesmith/dynamite_analysis:${{PYTHONPATH:-}}"
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=1
export KMP_BLOCKTIME=0
export OMP_PROC_BIND=false
unset KMP_AFFINITY OMP_WAIT_POLICY || true
# Note: under Pareto dataset_weights (veldist=8, hst_pm=1, lvm=8, gaia_pm=4, rvs=8),
# all_models.ecsv['kinchi2'] is weighted (~710k), so we use adaptive tempering
# T = max(3000, 1.5*sigma_mc_w), widened linlog basin_cut=80000, and noise floor 400.
exec /nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python -u \\
  "$W/dr4std/inference/active_gp_inference_v2.py" \\
  --config "$W/dr4std/grid_v2/config_v2.yaml" \\
  --out-dir "$W/dr4std/grid_v2/gp_inference" \\
  --gp-warp linlog \\
  --basin-cut 80000.0 \\
  --gp-noise-floor 400.0 \\
  --chi2-temp 0.0 \\
  --temp-floor 3000.0 \\
  --escape-mode prior \\
  --tidal-radius-arcsec 2800.0 \\
  --n-phase1 60 \\
  --batch-size 12 \\
  --max-models 180 \\
  --n-verify 24 \\
  --verify-mode iid \\
  --final-ntot 4096 \\
  "$@"
"""
    )
    os.chmod(launch_sh, 0o755)
    print(f"Staged {launch_sh} (NOT launched; awaiting user Go approval)")


if __name__ == "__main__":
    main()
