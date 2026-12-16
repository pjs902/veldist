"""Real-world 12-model BayesOpt round proof for dynamite-turbo.

Runs 12 real omega Cen Gaia DR4 models from scratch (empty output directory):
  - The 8 exact Round-2 BayesOpt candidates (orblib_002_000..007 from dr4grid)
  - Plus 4 Round-1 anchor models (001_001 M_BH=71.2k, 001_008 M_BH=5.7k,
    000_004 M_BH=77.5k, 001_003 M_BH=6.4k) for direct accuracy & IMBH check.

Uses the EXACT same 64-core budget as live dr4grid_r2 on astro-node-11,
with LVM PSF = 0.0 (all 5 datasets resolved-star psf=0.0).
"""
import argparse, logging, os, shutil, time, yaml
import numpy as np
from astropy.table import Table
import dynamite as dyn


class _NoOpGen:
    def __init__(self):
        self.status = {"stop": False}

    def generate(self, current_models=None):
        return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-models", type=int, default=12)
    ap.add_argument("--cores", type=int, default=64)
    ap.add_argument("--ncpus-weights", type=int, default=4)
    ap.add_argument("--mkl-threads", type=int, default=16)
    ap.add_argument("--gram-chunk-rows", type=int, default=8192)
    ap.add_argument("--gram-syrk-dtype", default="float64")
    ap.add_argument("--admm-precision", default="float64")
    ap.add_argument("--admm-tol", type=float, default=1e-10)
    ap.add_argument("--keep-uncompressed", action="store_true")
    ap.add_argument("--qgrid-light-only", action="store_true")
    args = ap.parse_args()

    W = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"
    base_cfg_path = f"{W}/dr4std/grid/config_pooled.yaml"
    r1_table_path = f"{W}/dr4std/grid/NGC5139_output/all_models.ecsv"

    os.makedirs(args.out_dir, exist_ok=True)
    out_dyn = os.path.join(args.out_dir, "NGC5139_output")
    if os.path.exists(out_dyn):
        shutil.rmtree(out_dyn)

    cfg = yaml.safe_load(open(base_cfg_path))
    cfg["io_settings"]["input_directory"] = (
        f"{W}/dr4std/inv/turbo_round_test/input/NGC5139_dr4grid_xeast/"
    )
    cfg["io_settings"]["output_directory"] = out_dyn + "/"
    cfg["legacy_settings"]["directory"] = f"{W}/dynamite-turbo/legacy_fortran"

    mp = cfg["multiprocessing_settings"]
    mp["modeliterator"] = "PooledModelIterator"
    mp["total_cores"] = args.cores
    mp["orblib_workers"] = args.cores
    mp["ncpus"] = args.n_models
    mp["ncpus_weights"] = args.ncpus_weights
    mp["orblib_mkl_threads"] = args.mkl_threads
    mp["orblib_box_chunks"] = 16
    mp["orblib_tube_chunks"] = 12
    mp["orblib_box_chunk_weights"] = "mild_graded"
    mp["defer_orblib_compress"] = True
    mp["keep_uncompressed_orblib"] = bool(args.keep_uncompressed)
    mp["parallel_start_grid"] = True
    mp["qgrid_light_only"] = bool(args.qgrid_light_only)

    ws = cfg["weight_solver_settings"]
    ws["gram_active_cols"] = True
    ws["gram_syrk_dtype"] = args.gram_syrk_dtype
    ws["gram_chunk_rows"] = args.gram_chunk_rows
    ws["admm_precision"] = args.admm_precision
    ws["admm_tol"] = args.admm_tol

    cfg_path = os.path.join(args.out_dir, "config.yaml")
    with open(cfg_path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    r1_tbl = Table.read(r1_table_path)
    # Pick 4 R1 anchor models (001_001, 001_008, 000_004, 001_003) + 8 R2 models
    anchor_dirs = [
        "orblib_001_001/ml02.66/",
        "orblib_001_008/ml02.97/",
        "orblib_000_004/ml02.68/",
        "orblib_001_003/ml02.81/",
    ]
    selected_idx = []
    for ad in anchor_dirs:
        for i, r in enumerate(r1_tbl):
            if str(r["directory"]) == ad:
                selected_idx.append(i)
                break
    for i, r in enumerate(r1_tbl):
        if int(r["which_iter"]) == 2:
            selected_idx.append(i)
    selected_idx = selected_idx[: args.n_models]

    t_start = time.perf_counter()
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(asctime)s - %(name)s - %(message)s", datefmt="%H:%M:%S")
    c = dyn.config_reader.Configuration(cfg_path, reset_logging=False)
    param_names = [p.name for p in c.parspace]
    # Seed all selected rows cleanly into c.all_models.table
    for idx_pos, src_i in enumerate(selected_idx):
        src_row = r1_tbl[src_i]
        row_dict = {pn: float(src_row[pn]) for pn in param_names}
        row_dict["which_iter"] = 0
        row_dict["orblib_done"] = False
        row_dict["weights_done"] = False
        row_dict["all_done"] = False
        row_dict["chi2"] = np.nan
        row_dict["kinchi2"] = np.nan
        row_dict["kinmapchi2"] = np.nan
        row_dict["directory"] = ""
        row_dict["time_modified"] = ""
        c.all_models.table.add_row(row_dict)
    c.all_models.save()

    print(
        f"=== STARTING REAL {len(selected_idx)}-MODEL TURBO BAYESOPT ROUND "
        f"(cores={args.cores}, ncpus_weights={args.ncpus_weights}x{args.mkl_threads}, "
        f"syrk={args.gram_syrk_dtype}, admm={args.admm_precision}, chunk={args.gram_chunk_rows}) ===",
        flush=True,
    )
    mi = dyn.model_iterator.PooledModelIterator(config=c, par_generator=_NoOpGen(), do_dummy_run=False)
    mi.run_iteration()
    wall = time.perf_counter() - t_start

    t_out = Table.read(os.path.join(out_dyn, "all_models.ecsv"))
    print(f"\n=== TURBO ROUND COMPLETE in {wall:.1f}s ({wall/60:.2f} min) ===", flush=True)
    for k, src_i in enumerate(selected_idx):
        r_new = t_out[k]
        r_ref = r1_tbl[src_i]
        ref_kc = float(r_ref["kinchi2"]) if np.isfinite(r_ref["kinchi2"]) else float("nan")
        new_kc = float(r_new["kinchi2"])
        diff_s = f"{new_kc - ref_kc:+.2f}" if np.isfinite(ref_kc) else "n/a (R2)"
        print(
            f"  model {k:2d} (src {str(r_ref['directory']):24s}): m-bh={r_new['m-bh']:.2e} "
            f"ml={r_new['ml']:.3f} all_done={r_new['all_done']} "
            f"kinchi2={new_kc:.2f} (vs R1: {diff_s})",
            flush=True,
        )


if __name__ == "__main__":
    main()
