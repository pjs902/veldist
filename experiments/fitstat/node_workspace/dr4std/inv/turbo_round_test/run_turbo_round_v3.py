"""Clean 12-model end-to-end verification round for dynamite-turbo v3.

Runs the exact 12 production omega Cen Gaia DR4 models from scratch:
  - 4 Round-1 anchors (001_001, 001_008, 000_004, 001_003)
  - 8 Round-2 BayesOpt candidates (002_000 .. 002_007)
Uses production input directory directly (LVM PSF=[1.0]), 64 cores,
ncpus_weights=3 x 16 MKL threads, deferred .bz2 compression
(production-identical .bz2 output), exact float64 Gram/ADMM, and v3
C2 tricubic B-spline + analytic BH/DM potential.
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
    ap.add_argument("--cores", type=int, default=64)
    ap.add_argument("--ncpus-weights", type=int, default=3)
    ap.add_argument("--mkl-threads", type=int, default=16)
    args = ap.parse_args()

    W = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"
    base_cfg_path = f"{W}/dr4std/grid/config_pooled.yaml"
    ref_table_path = f"{W}/dr4std/grid/NGC5139_output/all_models.ecsv"

    os.makedirs(args.out_dir, exist_ok=True)
    out_dyn = os.path.join(args.out_dir, "NGC5139_output")
    if os.path.exists(out_dyn):
        shutil.rmtree(out_dyn)

    cfg = yaml.safe_load(open(base_cfg_path))
    cfg["io_settings"]["input_directory"] = f"{W}/dr4std/grid/input/NGC5139_dr4grid_xeast/"
    cfg["io_settings"]["output_directory"] = out_dyn + "/"
    cfg["legacy_settings"]["directory"] = f"{W}/dynamite-turbo/legacy_fortran"

    mp = cfg["multiprocessing_settings"]
    mp["modeliterator"] = "PooledModelIterator"
    mp["total_cores"] = args.cores
    mp["orblib_workers"] = args.cores
    mp["ncpus"] = 12
    mp["ncpus_weights"] = args.ncpus_weights
    mp["orblib_mkl_threads"] = args.mkl_threads
    mp["orblib_box_chunks"] = 16
    mp["orblib_tube_chunks"] = 12
    mp["orblib_box_chunk_weights"] = "mild_graded"
    mp["defer_orblib_compress"] = True
    mp["keep_uncompressed_orblib"] = False
    mp["parallel_start_grid"] = True
    mp["qgrid_light_only"] = True

    ws = cfg["weight_solver_settings"]
    ws["gram_active_cols"] = True
    ws["gram_syrk_dtype"] = "float64"
    ws["gram_chunk_rows"] = 8192
    ws["admm_precision"] = "float64"
    ws["admm_tol"] = 1e-10

    cfg_path = os.path.join(args.out_dir, "config.yaml")
    with open(cfg_path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    ref_tbl = Table.read(ref_table_path)
    anchor_dirs = [
        "orblib_001_001/ml02.66/",
        "orblib_001_008/ml02.97/",
        "orblib_000_004/ml02.68/",
        "orblib_001_003/ml02.81/",
    ]
    selected_idx = []
    for ad in anchor_dirs:
        for i, r in enumerate(ref_tbl):
            if str(r["directory"]) == ad:
                selected_idx.append(i)
                break
    for i, r in enumerate(ref_tbl):
        if int(r["which_iter"]) == 2:
            selected_idx.append(i)
    selected_idx = selected_idx[:12]

    t_start = time.perf_counter()
    logging.basicConfig(
        level=logging.INFO,
        format="[%(levelname)s] %(asctime)s - %(name)s - %(message)s",
        datefmt="%H:%M:%S",
    )
    c = dyn.config_reader.Configuration(cfg_path, reset_logging=False)
    param_names = [p.name for p in c.parspace]
    for src_i in selected_idx:
        src_row = ref_tbl[src_i]
        row_dict = {pn: float(src_row[pn]) for pn in param_names}
        row_dict.update({
            "which_iter": 0, "orblib_done": False, "weights_done": False, "all_done": False,
            "chi2": np.nan, "kinchi2": np.nan, "kinmapchi2": np.nan,
            "directory": "", "time_modified": "",
        })
        c.all_models.table.add_row(row_dict)
    c.all_models.save()

    print(
        f"=== STARTING CLEAN 12-MODEL TURBO V3 ROUND "
        f"(cores={args.cores}, ncpus_weights={args.ncpus_weights}x{args.mkl_threads}, "
        f"defer_compress=True, keep_uncompressed=False) ===",
        flush=True,
    )
    mi = dyn.model_iterator.PooledModelIterator(config=c, par_generator=_NoOpGen(), do_dummy_run=False)
    mi.run_iteration()
    wall = time.perf_counter() - t_start

    t_out = Table.read(os.path.join(out_dyn, "all_models.ecsv"))
    print(f"\n=== TURBO V3 12-MODEL ROUND COMPLETE in {wall:.1f}s ({wall/60:.2f} min = {wall/3600:.2f} h) ===", flush=True)
    for k, src_i in enumerate(selected_idx):
        r_new = t_out[k]
        r_ref = ref_tbl[src_i]
        ref_c = float(r_ref["chi2"])
        ref_k = float(r_ref["kinchi2"])
        new_c = float(r_new["chi2"])
        new_k = float(r_new["kinchi2"])
        dk = new_k - ref_k
        dc = new_c - ref_c
        dm = dc - dk
        print(
            f"  m{k:02d} ({str(r_ref[directory]):22s}): q={float(r_new[q-stars]):.3f} "
            f"M_BH={float(r_new[m-bh]):.2e} all_done={bool(r_new[all_done])} "
            f"chi2={new_c:9.1f} kin={new_k:9.1f} | vs dr4grid: d_kin={dk:+7.1f} d_mass={dm:+7.1f} d_tot={dc:+7.1f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
