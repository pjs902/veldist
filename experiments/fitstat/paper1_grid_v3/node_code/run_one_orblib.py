#!/usr/bin/env python3
"""Integrate a single DYNAMITE orbit library (dprkn8, qgrid_light_only=1, reuse_orblib_across_ml=false) and solve exact-LL."""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import sys
import time

os.environ["DYNAMITE_PM_FLOAT32"] = "1"
os.environ["DYNAMITE_QGRID_LIGHT_ONLY"] = "1"
os.environ["DYNAMITE_INTEGRATOR"] = "dprkn8"
os.environ["MKL_ENABLE_INSTRUCTIONS"] = "AVX512_E4"
os.environ["MKL_THREADING_LAYER"] = "GNU"
os.environ["GOMP_SPINCOUNT"] = "0"
os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
os.environ["OMP_PROC_BIND"] = "false"

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
sys.path.insert(0, str(W / "dynamite-prod"))
sys.path.insert(0, str(W / "dr4std/grid_v4_exact"))


def build_parset(cfg, spec: dict):
    parset = cfg.parspace.get_parset()
    parset["m-bh"] = float(spec["m_bh"])
    parset["mscale-sbh"] = float(spec["mscale_sbh"])
    parset["rscale-sbh"] = float(spec["rscale_sbh"])
    parset["q-stars"] = float(spec["q"])
    parset["p-stars"] = float(spec["p"])
    parset["u-stars"] = float(spec["u"])
    parset["ml"] = float(spec["ml"])
    return parset


def register_parset_in_memory(cfg, parset, mid: str):
    """Register parset in cfg.all_models.table (in memory only) so get_model_from_parset works."""
    tbl = cfg.all_models.table
    # Clear any stale rows and insert this single model cleanly
    if len(tbl) > 0:
        tbl.remove_rows(slice(0, len(tbl)))
    row = {}
    for col in tbl.colnames:
        if col in parset.colnames:
            row[col] = parset[col]
        elif col == "directory":
            row[col] = f"{mid}/ml/"
        elif col in ("orblib_done", "weights_done", "all_done"):
            row[col] = False
        elif col == "which_iter":
            row[col] = 0
        elif col in ("chi2", "kinchi2", "kinmapchi2"):
            row[col] = float("nan")
        else:
            row[col] = ""
    tbl.add_row(row)
    model = cfg.all_models.get_model_from_row(0)
    return model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--spec-json", required=True)
    ap.add_argument("--mode", choices=["integrate", "solve", "both"], default="both")
    ap.add_argument("--orblib-workers", type=int, default=28)
    ap.add_argument("--solve-threads", type=int, default=32)
    ap.add_argument("--verify-grad", action="store_true")
    ap.add_argument("--max-sqp-iter", type=int, default=150)
    ap.add_argument("--gap-tol", type=float, default=5.0e-2)
    ap.add_argument("--warm-from-exact", action="store_true", help="continue from orbit_weights_exact_ll.ecsv")
    ap.add_argument("--force-solve", action="store_true")
    args = ap.parse_args()

    logging.disable(logging.WARNING)
    import dynamite as dyn

    spec = json.loads(args.spec_json)
    mid = str(spec["id"])
    seed = int(spec.get("seed", 4242))

    cfg = dyn.config_reader.Configuration(args.config, reset_logging=False, reset_existing_output=False)
    cfg.settings.orblib_settings["random_seed"] = seed
    cfg.settings.multiprocessing_settings["orblib_workers"] = int(args.orblib_workers)
    cfg.settings.multiprocessing_settings["total_cores"] = int(args.orblib_workers)

    parset = build_parset(cfg, spec)
    out_root = Path(cfg.settings.io_settings["output_directory"]) / "models"
    mdir = out_root / mid
    mod_abs = str(mdir) + "/"
    datfil = mdir / "datfil"
    mdir.mkdir(parents=True, exist_ok=True)
    datfil.mkdir(parents=True, exist_ok=True)
    (mdir / "infil").mkdir(parents=True, exist_ok=True)
    (mdir / "ml").mkdir(parents=True, exist_ok=True)

    model = register_parset_in_memory(cfg, parset, mid)
    model.directory_noml = mod_abs
    model.directory = f"{mid}/ml/"
    stars = cfg.system.get_unique_triaxial_visible_component()

    if args.mode in ("integrate", "both"):
        bz2_files = [
            datfil / "orblib_pm_hist.dat.bz2",
            datfil / "orblibbox_pm_hist.dat.bz2",
            datfil / "orblib_losvd_hist.dat.bz2",
            datfil / "orblibbox_losvd_hist.dat.bz2",
            datfil / "orblib_qgrid.dat.bz2",
            datfil / "orblibbox_qgrid.dat.bz2",
        ]
        if all(p.is_file() and p.stat().st_size > 100 for p in bz2_files):
            print(f"[{mid}] Orbit library .bz2 already complete, checking intrinsic masses...", flush=True)
            if not (datfil / "mass_radmass.ecsv").is_file() or not (datfil / "mass_qgrid.dat").is_file():
                _ = stars.mge_lum.get_intrinsic_masses(model, parallel=False)
            (datfil / "tube_box_done").touch()
        else:
            t0 = time.perf_counter()
            print(
                f"[{mid}] Integrating dprkn8+light_qgrid (seed={seed}, M_BH={spec['m_bh']}, sM={spec['mscale_sbh']}, "
                f"sr={spec['rscale_sbh']}, ml={spec['ml']}, q={spec['q']}, p={spec['p']}, u={spec['u']})...",
                flush=True,
            )
            orblib = dyn.orblib.LegacyOrbitLibrary(config=cfg, mod_dir=mod_abs, parset=parset)
            orblib.get_orblib()
            if not (datfil / "mass_radmass.ecsv").is_file():
                _ = stars.mge_lum.get_intrinsic_masses(model, parallel=False)
            print(f"[{mid}] Integration DONE in {time.perf_counter() - t0:.1f}s", flush=True)

    if args.mode in ("solve", "both"):
        res_path = mdir / "exact_ll_result.json"
        if res_path.is_file() and not (args.verify_grad or args.force_solve):
            old = json.loads(res_path.read_text())
            # skip only a result certified under the current (dual-multiplier) gap definition
            if old.get("gap_definition") == "lagrange_dual_v3" and float(old.get("kkt_gap_m2lnL", 999.0)) <= 0.1:
                print(f"[{mid}] Already certified (gap={old['kkt_gap_m2lnL']:.2e}), skipping.", flush=True)
                return
        if not (datfil / "mass_radmass.ecsv").is_file() or not (datfil / "mass_qgrid.dat").is_file():
            _ = stars.mge_lum.get_intrinsic_masses(model, parallel=False)

        from solve_exact_ll_weights import solve_model_exact_ll

        res = solve_model_exact_ll(
            cfg,
            model,
            mdir,
            n_threads=int(args.solve_threads),
            max_sqp_iter=int(args.max_sqp_iter),
            gap_tol=float(args.gap_tol),
            warm_from_exact=bool(args.warm_from_exact),
            
        )
        res["id"] = mid
        res["spec"] = spec
        res_path.write_text(json.dumps(res, indent=2))
        print(
            f"[{mid}] SOLVED: total_m2lnL={res['total_m2lnL_ext']:.2f} "
            f"(nll_ext={res['nll_ext_total']:.2f}, chi2_mass={res['chi2_mass']:.2f}, "
            f"kl={res['kl_penalty']:.2f}, gap={res['kkt_gap_m2lnL']:.2e}, "
            f"iter={res['n_iter']}, t={res['t_total_s']:.1f}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
