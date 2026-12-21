#!/usr/bin/env python3
"""core_tail driver: integrate + solve the 4 M_BH models of ONE config (cmc or cored). Copy of
decoupled_sbh/decoupled_driver.py (Test 2): rows copy the Grid v3 base model (q, p, u, ml, a-bh, fixed params) with
mscale = rscale = 1 (the MGE file carries the dark profile) and set m-bh; one PooledModelIterator.run_iteration with a
no-op generator; resumable. Differences: output-dir guard, qgrid_light_only must be true, --check prints the
kinematic sets' histogram grids.
Usage: python ct_driver.py config_cmc.yaml [--check]
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
BASE_JSON = W / "dr4std/imbh_diag/decoupled_sbh/base_and_masses.json"
MBH = [100.0, 1.5e4, 3.0e4, 4.5e4]
BOOK = {
    "orblib_done": False,
    "weights_done": False,
    "all_done": False,
    "chi2": np.nan,
    "kinchi2": np.nan,
    "kinmapchi2": np.nan,
    "directory": "",
    "time_modified": "",
}


class _NoOpGen:
    status = {"stop": False}

    def generate(self, current_models=None):
        return


def main(cfg_path: str, check: bool) -> None:
    for k, v in {
        "OMP_PROC_BIND": "false",
        "GOMP_SPINCOUNT": "0",
        "OMP_WAIT_POLICY": "PASSIVE",
        "OMP_NUM_THREADS": "1",
    }.items():
        os.environ[k] = v
    import dynamite as dyn  # noqa: PLC0415

    os.environ["OMP_PROC_BIND"] = "false"
    config = dyn.config_reader.Configuration(
        cfg_path, reset_logging=True, user_logfile=False, reset_existing_output=False
    )
    out = Path(config.settings.io_settings["output_directory"])
    assert "/dr4std/imbh_diag/core_tail/out_" in str(out), f"refusing output dir {out}"
    assert config.settings.multiprocessing_settings["qgrid_light_only"] is True
    assert config.settings.parameter_space_settings["reuse_orblib_across_ml"] is False
    base = json.loads(BASE_JSON.read_text())["base"]
    tbl = config.all_models.table
    if check:
        stars = config.system.get_unique_triaxial_visible_component()
        for k in stars.kinematic_data:
            hw = getattr(k, "hist_width", None)
            print(
                f"  set {k.name:10s} {type(k).__name__:14s} n_ap={k.n_spatial_bins:5d} hist_width={hw} "
                f"hist_bins={getattr(k, 'hist_bins', None)}"
            )
        print("  sbh mge:", config.system.get_sbh_component().mge_pot.data[:3])
    if len(tbl) == 0:
        rows = []
        for m in MBH:
            row = {c: base[c] for c in tbl.colnames if c in base}
            row.update(BOOK, **{"m-bh": m, "mscale-sbh": 1.0, "rscale-sbh": 1.0, "which_iter": 0})
            missing = set(tbl.colnames) - set(row)
            assert not missing, f"columns not filled: {missing}"
            rows.append(row)
        if check:
            for r in rows:
                print({k: r[k] for k in ("m-bh", "mscale-sbh", "rscale-sbh", "q-stars", "p-stars", "u-stars", "ml")})
            print("CHECK OK", cfg_path, "->", out)
            return
        for r in rows:
            tbl.add_row(r)
        config.all_models.save()
    elif check:
        print("CHECK: table already has", len(tbl), "rows")
        return
    if bool(np.all(np.asarray(config.all_models.table["all_done"], bool))):
        print("all done", flush=True)
    else:
        t0 = time.perf_counter()
        dyn.model_iterator.PooledModelIterator(
            config=config, par_generator=_NoOpGen(), do_dummy_run=False
        ).run_iteration()
        print(f"{cfg_path}: batch done in {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    t = config.all_models.table
    for r in t:
        print(
            f"  mbh={r['m-bh']:8.0f} kinchi2={r['kinchi2']:10.2f} chi2={r['chi2']:10.2f} all_done={r['all_done']} "
            f"{r['directory']}"
        )
    if not bool(np.all(np.asarray(t["all_done"], bool))):
        sys.exit(2)


if __name__ == "__main__":
    main(sys.argv[1], "--check" in sys.argv[2:])
