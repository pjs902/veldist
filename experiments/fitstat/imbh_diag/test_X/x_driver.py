#!/usr/bin/env python3
"""Test X driver: integrate + solve the rows of ONE Test X config (rows.json from make_x.py).

Same mechanics as decoupled_sbh/decoupled_driver.py (rows copy the Test 2 / Grid v3 base model, mscale =
rscale = 1, one PooledModelIterator.run_iteration with a no-op generator, resumable), but M_BH list and
(p, u) come from rows.json. Usage: python x_driver.py config_finX.yaml [--check]
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEC = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/imbh_diag/decoupled_sbh")
BOOK = {"orblib_done": False, "weights_done": False, "all_done": False, "chi2": np.nan, "kinchi2": np.nan,
        "kinmapchi2": np.nan, "directory": "", "time_modified": ""}


class _NoOpGen:
    status = {"stop": False}

    def generate(self, current_models=None):
        return


def main(cfg_path: str, check: bool) -> None:
    for k, v in {"OMP_PROC_BIND": "false", "GOMP_SPINCOUNT": "0", "OMP_WAIT_POLICY": "PASSIVE", "OMP_NUM_THREADS": "1"}.items():
        os.environ[k] = v
    import dynamite as dyn  # noqa: PLC0415

    os.environ["OMP_PROC_BIND"] = "false"
    spec = next(r for r in json.loads((HERE / "rows.json").read_text())["rows"].values()
                if r["config"] == Path(cfg_path).name)
    config = dyn.config_reader.Configuration(cfg_path, reset_logging=True, user_logfile=False, reset_existing_output=False)
    out = Path(config.settings.io_settings["output_directory"])
    assert str(out).startswith(str(HERE / "out_fin")), f"refusing output dir {out}"
    assert config.settings.multiprocessing_settings["qgrid_light_only"] is False
    assert config.settings.parameter_space_settings["reuse_orblib_across_ml"] is False
    base = json.loads((DEC / "base_and_masses.json").read_text())["base"]
    tbl = config.all_models.table
    st = config.system.get_component_from_class(dyn.physical_system.TriaxialVisibleComponent)
    if len(tbl) == 0:
        rows = []
        for m in spec["m-bh"]:
            row = {c: base[c] for c in tbl.colnames if c in base}
            row.update(BOOK, **{"m-bh": m, "mscale-sbh": 1.0, "rscale-sbh": 1.0, "which_iter": 0,
                                "p-stars": spec["p-stars"], "u-stars": spec["u-stars"]})
            missing = set(tbl.colnames) - set(row)
            assert not missing, f"columns not filled: {missing}"
            assert st.validate_parset({"p": row["p-stars"], "q": row["q-stars"], "u": row["u-stars"]})
            rows.append(row)
        if check:
            for r in rows:
                print({k: r[k] for k in ("m-bh", "mscale-sbh", "rscale-sbh", "q-stars", "p-stars", "u-stars", "ml")},
                      "theta,psi,phi =", np.round(st.triax_pqu2tpp(r["p-stars"], r["q-stars"], r["u-stars"]), 4).tolist())
            o = config.settings.orblib_settings
            print("CHECK OK", cfg_path, "->", out, "| periods", o["orbital_periods"], "sampling", o["sampling"],
                  "seed", o["random_seed"], "| sbh", config.system.get_sbh_component().mge_pot.data.meta.get("comments", [""])[-1])
            return
        for r in rows:
            tbl.add_row(r)
        config.all_models.save()
    elif check:
        print("CHECK: table already has", len(tbl), "rows")
        return
    if not bool(np.all(np.asarray(config.all_models.table["all_done"], bool))):
        t0 = time.perf_counter()
        dyn.model_iterator.PooledModelIterator(config=config, par_generator=_NoOpGen(), do_dummy_run=False).run_iteration()
        print(f"{cfg_path}: batch done in {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    t = config.all_models.table
    for r in t:
        print(f"  mbh={r['m-bh']:8.0f} p={r['p-stars']:.5f} u={r['u-stars']:.5f} kinchi2={r['kinchi2']:10.2f} "
              f"all_done={r['all_done']} {r['directory']}")
    if not bool(np.all(np.asarray(t["all_done"], bool))):
        sys.exit(2)


if __name__ == "__main__":
    main(sys.argv[1], "--check" in sys.argv[2:])
