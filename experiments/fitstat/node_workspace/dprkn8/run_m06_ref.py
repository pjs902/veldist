#!/usr/bin/env python3
"""Ground-truth tiebreaker for m06 (orblib_002_002): DOP853 at accuracy=1.0d-7.

Resolves whether m06's reproducible +2,700 hst_pm / +2,100 mass_chi2 offset between
DOP853@1e-5 (15,599 retries, ~0.3% secular energy drift) and DPRKN8@1e-5 (0 retries)
means DPRKN8@1e-5 matches exact 1e-7 orbits (i.e. DOP853@1e-5 is biased) or vice versa.
"""

from __future__ import annotations

import glob
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_batch2_driver as b2  # noqa: E402


def main() -> None:
    b2._strip_omp_env()
    sys.path.insert(0, str(b2.REPO))
    import dynamite as dyn

    b2.RES.mkdir(parents=True, exist_ok=True)
    src = Table.read(b2.GRID_TABLE)
    target_dir = b2.MODELS["m06"]
    idx = np.where(src["directory"] == target_dir)[0]
    assert len(idx) == 1
    grid_row = src[idx[0]]

    run_id = "m06_s4242_dop853_1e7"
    run_dir = b2.ROOT / "batch2_work" / run_id
    out_dyn = run_dir / "NGC5139_output"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)

    cfg = yaml.safe_load((b2.GRID / "config_turbo_v3.yaml").read_text())
    cfg["io_settings"]["output_directory"] = str(out_dyn) + "/"
    cfg["legacy_settings"]["directory"] = str(b2.REPO / "legacy_fortran")
    cfg["orblib_settings"]["random_seed"] = 4242
    cfg["orblib_settings"]["integrator"] = "dop853"
    cfg["orblib_settings"]["accuracy"] = "1.0d-7"
    cfg["weight_solver_settings"]["admm_polish_gap"] = 1.0e-6
    cfg["multiprocessing_settings"]["total_cores"] = 28
    cfg["multiprocessing_settings"]["orblib_workers"] = 28
    cfg["multiprocessing_settings"]["ncpus"] = 1
    cfg["multiprocessing_settings"]["ncpus_weights"] = 1
    cfg["multiprocessing_settings"]["orblib_mkl_threads"] = 16
    cfg["multiprocessing_settings"]["defer_orblib_compress"] = True
    cfg["multiprocessing_settings"]["keep_uncompressed_orblib"] = True
    cfg["multiprocessing_settings"]["qgrid_light_only"] = True

    cfg_path = run_dir / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))

    load_before = os.getloadavg()
    t0 = time.perf_counter()
    os.chdir(run_dir)
    c = dyn.config_reader.Configuration(str(cfg_path), reset_logging=True, reset_existing_output=False)
    pnames = [p.name for p in c.parspace]
    row = {p: float(grid_row[p]) for p in pnames}
    row.update({
        "which_iter": 0, "orblib_done": False, "weights_done": False, "all_done": False,
        "chi2": np.nan, "kinchi2": np.nan, "kinmapchi2": np.nan, "directory": "", "time_modified": "",
    })
    c.all_models.table.add_row(row)
    c.all_models.save()

    pmi = dyn.model_iterator.PooledModelIterator(config=c, par_generator=b2._NoOpGen(), do_dummy_run=False)
    pmi.run_iteration()
    wall_total_s = time.perf_counter() - t0
    load_after = os.getloadavg()

    pt_files = sorted(glob.glob(str(out_dyn / "pool_timings_iter*.json")))
    pool_timing = json.loads(Path(pt_files[-1]).read_text()) if pt_files else {}
    tbl = Table.read(out_dyn / "all_models.ecsv")
    c.all_models.table = tbl
    r0 = tbl[0]
    chi2_tot = float(r0["chi2"])
    chi2_kin = float(r0["kinchi2"])
    chi2_mass = chi2_tot - chi2_kin
    mod_full = out_dyn / "models" / str(r0["directory"])
    datfil = mod_full.parent / "datfil"
    log_stats = b2._parse_chunk_logs(datfil)
    w_tbl = Table.read(mod_full / "orbit_weights.ecsv")
    w_arr = np.asarray(w_tbl["weights"], dtype=np.float64)
    m_obj = c.all_models.get_model_from_row(0)
    per_ds = b2._per_dataset_chi2(c, m_obj, w_arr)
    int_w, merge_w, nnls_w, chunk_w = b2._extract_pool_times(pool_timing)

    res = {
        "run_id": run_id, "model": "m06", "seed": 4242, "integrator": "dop853", "accuracy": "1.0d-7",
        "host": os.uname().nodename, "cores": 28,
        "load_before": load_before, "load_after": load_after,
        "wall_total_s": round(wall_total_s, 2),
        "int_wall_s": round(int_w, 2) if int_w is not None else None,
        "nnls_wall_s": round(nnls_w, 2) if nnls_w is not None else None,
        "chi2_tot": chi2_tot, "chi2_kin": chi2_kin, "chi2_mass": chi2_mass,
        "per_dataset_chi2": per_ds, "per_dataset_residual": sum(per_ds.values()) - chi2_kin,
        "nnz": int(np.sum(w_arr > 0)), "neff": float(1.0 / max(np.sum(w_arr**2), 1e-30)),
        "log_stats": log_stats,
    }
    (b2.RES / "m06_ref_1e7.json").write_text(json.dumps(res, indent=2))
    print(
        f"[{run_id}] int_wall={int_w or 0:.1f}s cpu={log_stats['tot_cpu_s']:.1f}s "
        f"nfcn={log_stats['tot_nfcn']} ret={log_stats['tot_retries']} | "
        f"kinchi2={chi2_kin:.2f} mass={chi2_mass:.2f} hst_pm={per_ds['hst_pm']:.1f} "
        f"(ds_res={sum(per_ds.values()) - chi2_kin:+.2f})",
        flush=True,
    )
    shutil.rmtree(run_dir, ignore_errors=True)
    print("M06_REF_1E7_DONE", flush=True)


if __name__ == "__main__":
    main()
