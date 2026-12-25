#!/usr/bin/env python3
"""Doc 21, test D3 driver: integrate + solve the 5 models of ONE part (d3/part<k>), as decoupled_sbh/decoupled_driver.py
(Grid v3 production stack: PooledModelIterator.run_iteration with a no-op generator). Resumable.
Usage (node, run_bright_tracer.sh d3 <k>): python d3_driver.py <k> [--check]
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from astropy.table import Table

HERE = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/imbh_diag/bright_tracer")
TREE = os.environ.get("BTR_D3", "d3")
BOOK = {"orblib_done": False, "weights_done": False, "all_done": False, "chi2": np.nan, "kinchi2": np.nan,
        "kinmapchi2": np.nan, "directory": "", "time_modified": "", "which_iter": 0}


def check_potential(out: Path, part: Path, directory: str) -> None:
    """The file the orbit integrator read must start with the refit Gaussians (I printed to 0.01, sigma to 1e-5)."""
    ref = Table.read(part / "input/mge_refit.ecsv")
    f = out / "models" / directory.strip().split("/")[0] / "infil/parameters_pot.in"
    got = np.array([ln.split()[:2] for ln in f.read_text().splitlines()[1 : len(ref) + 1]], float)
    assert np.allclose(got[:, 0], ref["I"], atol=0.006) and np.allclose(got[:, 1], ref["sigma"], atol=1e-4), f"{f}: not the refit MGE"


class _NoOpGen:
    status = {"stop": False}

    def generate(self, current_models=None):
        return


def main(k: int, check: bool) -> None:
    for key, v in {"OMP_PROC_BIND": "false", "GOMP_SPINCOUNT": "0", "OMP_WAIT_POLICY": "PASSIVE", "OMP_NUM_THREADS": "1"}.items():
        os.environ[key] = v
    import dynamite as dyn  # noqa: PLC0415

    os.environ["OMP_PROC_BIND"] = "false"
    part = HERE / TREE / f"part{k}"
    config = dyn.config_reader.Configuration(str(part / "config.yaml"), reset_logging=True, user_logfile=False,
                                             reset_existing_output=False)
    out = Path(config.settings.io_settings["output_directory"])
    assert str(out).startswith(str(HERE / TREE) + "/"), f"refusing output dir {out}"
    recs = json.loads((part / "rows.json").read_text())
    tbl = config.all_models.table
    if len(tbl) == 0:
        for r in recs:
            row = {c: r["params"][c] for c in tbl.colnames if c in r["params"]}
            row.update(BOOK)
            missing = set(tbl.colnames) - set(row)
            assert not missing, f"columns not filled: {missing}"
            if check:
                print({c: row[c] for c in ("m-bh", "mscale-sbh", "rscale-sbh", "q-stars", "p-stars", "u-stars", "ml")})
                continue
            tbl.add_row(row)
        if check:
            print("CHECK OK", out)
            return
        config.all_models.save()
    if not bool(np.all(np.asarray(config.all_models.table["all_done"], bool))):
        t0 = time.perf_counter()
        dyn.model_iterator.PooledModelIterator(config=config, par_generator=_NoOpGen(), do_dummy_run=False).run_iteration()
        print(f"part{k}: batch done in {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    t = config.all_models.table
    for r, rec in zip(t, recs):
        print(f"  {rec['grid_v3_directory']} mbh={r['m-bh']:8.0f} kinchi2={r['kinchi2']:10.2f} all_done={r['all_done']} {r['directory']}")
    if not bool(np.all(np.asarray(t["all_done"], bool))):
        sys.exit(2)
    for r in t:
        check_potential(out, part, str(r["directory"]))
    print(f"part{k}: potential files hold the refit MGE\n=== D3 PART{k} COMPLETE ===", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), "--check" in sys.argv[2:])
