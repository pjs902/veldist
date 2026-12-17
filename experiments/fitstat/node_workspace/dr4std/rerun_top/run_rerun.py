"""Re-integrate selected dr4std/grid models under dynamite-turbo with a chosen orbit random_seed.

Prepared 2026-12-16 (handover 08-grid-integrity); NOT launched. Uses dr4std/grid/config_turbo_v3.yaml
verbatim except orblib_settings.random_seed and io_settings.output_directory. One output directory per seed:
the orblib parset hash excludes the seed, so two seeds must never share an output directory.

  python run_rerun.py --seed 4243 --out-dir $W/dr4std/rerun_top/seed4243 --dirs orblib_012_002/ml02.91/ ...
  python run_rerun.py ... --dry-run    # build config + table and check parset hashes only; no integration
"""
import argparse
import hashlib
import os
import sys
import time

import numpy as np
import yaml
from astropy.table import Table

W = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"
GRID = f"{W}/dr4std/grid/"
GRID_TABLE = GRID + "NGC5139_output/all_models.ecsv"


class _NoOpGen:
    status = {"stop": False}

    def generate(self, current_models=None):
        return


def parset_hash(row, names):
    # same recipe as dynamite-turbo Orblib._orblib_parset_hash (ml and chi2_ext pars excluded)
    items = sorted((n, float(row[n])) for n in names if n not in ("ml", "a-vesc"))
    return hashlib.md5(repr(items).encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dirs", nargs="+", required=True, help="grid 'directory' values to re-run")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out_dyn = os.path.join(args.out_dir, "NGC5139_output") + "/"
    if os.path.exists(out_dyn + "all_models.ecsv") and not args.dry_run:
        sys.exit(f"refusing: {out_dyn}all_models.ecsv exists (pick a new --out-dir)")
    os.makedirs(args.out_dir, exist_ok=True)

    cfg = yaml.safe_load(open(GRID + "config_turbo_v3.yaml"))
    cfg["orblib_settings"]["random_seed"] = args.seed
    cfg["io_settings"]["output_directory"] = out_dyn
    cfg_path = os.path.join(args.out_dir, "config.yaml")
    with open(cfg_path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    src = Table.read(GRID_TABLE)
    names = [n for n in src.colnames if n not in (
        "chi2", "kinchi2", "kinmapchi2", "chi2_ext_added", "time_modified",
        "orblib_done", "weights_done", "all_done", "which_iter", "directory")]
    picked = []
    for d in args.dirs:
        m = np.where(src["directory"] == d)[0]
        if len(m) != 1:
            sys.exit(f"{d}: {len(m)} matches in {GRID_TABLE}")
        r = src[m[0]]
        ob = GRID + "NGC5139_output/models/" + d[: d[:-1].rindex("/") + 1]
        stored = open(ob + "datfil/orblib_parset.md5").read().strip()
        if parset_hash(r, names) != stored:
            sys.exit(f"{d}: parset hash mismatch vs grid orblib ({stored})")
        picked.append(r)
    print(f"seed={args.seed} out={args.out_dir} models={len(picked)} (parset hashes match grid)", flush=True)
    if args.dry_run:
        return

    import dynamite as dyn  # noqa: E402  (PYTHONPATH must point at dynamite-turbo)

    os.chdir(args.out_dir)  # dynamite*.log lands here
    c = dyn.config_reader.Configuration(cfg_path, reset_logging=True, reset_existing_output=False)
    pnames = [p.name for p in c.parspace]
    for r in picked:
        row = {p: float(r[p]) for p in pnames}
        row.update({"which_iter": 0, "orblib_done": False, "weights_done": False, "all_done": False,
                    "chi2": np.nan, "kinchi2": np.nan, "kinmapchi2": np.nan, "directory": "",
                    "time_modified": ""})
        c.all_models.table.add_row(row)
    c.all_models.save()
    t0 = time.perf_counter()
    dyn.model_iterator.PooledModelIterator(config=c, par_generator=_NoOpGen(), do_dummy_run=False).run_iteration()
    new = Table.read(out_dyn + "all_models.ecsv")
    print(f"=== DONE seed={args.seed} in {(time.perf_counter() - t0) / 60:.1f} min ===", flush=True)
    for r, n in zip(picked, new):
        print(f"{r['directory']} grid_kin={float(r['kinchi2']):.2f} seed{args.seed}_kin={float(n['kinchi2']):.2f} "
              f"d_kin={float(n['kinchi2']) - float(r['kinchi2']):+.2f} new_dir={n['directory']}", flush=True)


if __name__ == "__main__":
    main()
