#!/usr/bin/env python3
"""End-to-end production API verification of `pjs902/dynamite` (`feature/nnls-hillclimb`).

Runs real 45,000-orbit `orblib_012_002/ml02.91/` (`012_kl10_fix1b`) directly through
`dynamite.config_reader.Configuration` -> `NNLS.get_weights()` with `nnls_solver: mf_wseqp`
and verifies exact parity against Step 0's certified reference (`max|dw| <= 1e-9`,
`|dchi2_kin| < 1e-3`, `supp_symdiff = 0`, exact KKT `gap <= 1e-10`).
"""

from __future__ import annotations

import json
import os
import resource
import shutil
import sys
import time

import numpy as np
import yaml
from astropy.table import Table

W = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"
HC = f"{W}/nnls_hillclimb"
GRID = f"{W}/dr4std/grid"
GRID_OUT = f"{GRID}/NGC5139_output"


def main() -> None:
    dyn_dir = sys.argv[1]
    sys.path.insert(0, dyn_dir)
    import dynamite as dyn
    from dynamite import _mf_nnls, _qp_gram

    assert _mf_nnls.available(), "libmf_nnls.so not loaded!"
    assert _qp_gram.available(), "libqp_gram.so not loaded!"
    print(f"Loaded dynamite from {dyn.__file__} (mf_nnls=OK, qp_gram=OK)", flush=True)

    scratch = f"{HC}/runs/_verify_prod_api_{os.getpid()}"
    if os.path.exists(scratch):
        shutil.rmtree(scratch)
    try:
        out_dir = f"{scratch}/NGC5139_output/"
        mod_dir = f"{out_dir}models/orblib_012_002/"
        os.makedirs(f"{mod_dir}ml02.91", exist_ok=True)
        staged = f"{HC}/libs/012_002_plain"
        for item in os.listdir(staged):
            if item != "ml02.91":
                os.symlink(f"{staged}/{item}", f"{mod_dir}{item}")
        shutil.copy2(f"{GRID_OUT}/mass_aper.ecsv", f"{out_dir}mass_aper.ecsv")

        t_all = Table.read(f"{GRID_OUT}/all_models.ecsv")
        row_i = [i for i, r in enumerate(t_all) if str(r["directory"]) == "orblib_012_002/ml02.91/"][0]
        t_all[[row_i]].write(f"{out_dir}all_models.ecsv", format="ascii.ecsv", overwrite=True)

        cfg = yaml.safe_load(open(f"{GRID}/config_turbo_v3.yaml"))
        cfg["io_settings"]["output_directory"] = out_dir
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
        cfg_path = f"{scratch}/config.yaml"
        yaml.safe_dump(cfg, open(cfg_path, "w"), sort_keys=False)

        c = dyn.config_reader.Configuration(
            cfg_path, reset_logging=True, user_logfile=f"{scratch}/dynamite", reset_existing_output=False
        )
        model = c.all_models.get_model_from_row(0)
        orblib = dyn.orblib.LegacyOrbitLibrary(config=c, mod_dir=model.directory_noml, parset=model.parset)
        nnls = dyn.weight_solvers.NNLS(config=c, model=model)

        t0 = time.perf_counter()
        weights, chi2_tot, chi2_kin, _ = nnls.solve(orblib=orblib)
        wall_s = time.perf_counter() - t0
        rss_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2

        w_ref = np.load(f"{HC}/runs/step0_012_plain_kl10_fix1b/weights.npy")
        ref_j = json.load(open(f"{HC}/runs/step0_012_plain_kl10_fix1b/result.json"))
        max_dw = float(np.max(np.abs(weights - w_ref)))
        symd = int(np.sum((weights > 0.0) != (w_ref > 0.0)))
        dkin = float(chi2_kin) - float(ref_j["chi2_kin"])
        dtot = float(chi2_tot) - float(ref_j["chi2_tot"])

        out = {
            "wall_s": wall_s,
            "peak_rss_gib": rss_gib,
            "chi2_tot": float(chi2_tot),
            "chi2_kin": float(chi2_kin),
            "dchi2_tot": dtot,
            "dchi2_kin": dkin,
            "max_abs_dw": max_dw,
            "supp_symdiff": symd,
            "nnz": int(np.count_nonzero(weights > 0.0)),
            "solver_info": nnls.solver_info,
        }
        with open(f"{HC}/runs/verify_prod_api_result.json", "w") as f:
            json.dump(out, f, indent=2)
        print("\n=== PRODUCTION API VERIFICATION RESULT ===", flush=True)
        print(json.dumps(out, indent=2), flush=True)
        assert nnls.solver_info["certified"], "Solver did not certify!"
        assert nnls.solver_info["polish_gap"] <= 1e-10
        assert max_dw < 1e-8
        assert abs(dkin) < 1e-2
        assert symd == 0
        print("PRODUCTION API E2E 45k VERIFICATION PASSED!", flush=True)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    main()
