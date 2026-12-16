"""Decisive 4-model validation of dynamite-turbo v3 (5c684c2):
  - m06 (orblib_002_002, q=0.238): worst v2 outlier (155 fails, +2380 kin, +3484 mass)
  - m10 (orblib_002_006, q=0.205): most flattened model (196 fails)
  - m05 (orblib_002_001, q=0.330): 2nd worst v2 outlier (+873 kin, +2091 mass)
  - m01 (orblib_001_008, q=0.302): R1 anchor (43 fails, -725 kin, -712 mass, +61% inner box)

Uses 100% identical production input_directory (LVM PSF=[1.0]), 64 cores,
4x16 concurrent exact-float64 NNLS (tol=1e-10), 16MB streaming GPFS I/O,
and C2 tricubic B-spline interpolpotent v3 + analytic BH/DM.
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
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--cores", type=int, default=64)
    ap.add_argument("--ncpus-weights", type=int, default=4)
    ap.add_argument("--mkl-threads", type=int, default=16)
    ap.add_argument("--keep-uncompressed", action="store_true")
    args = ap.parse_args()

    W = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"
    base_cfg_path = f"{W}/dr4std/grid/config_pooled.yaml"
    r1_table_path = f"{W}/dr4std/grid/NGC5139_output/all_models.ecsv"

    os.makedirs(args.out_dir, exist_ok=True)
    out_dyn = os.path.join(args.out_dir, "NGC5139_output")
    if os.path.exists(out_dyn):
        shutil.rmtree(out_dyn)

    cfg = yaml.safe_load(open(base_cfg_path))
    # 100% identical production input directory (LVM PSF=[1.0])
    cfg["io_settings"]["input_directory"] = f"{W}/dr4std/grid/input/NGC5139_dr4grid_xeast/"
    cfg["io_settings"]["output_directory"] = out_dyn + "/"
    cfg["legacy_settings"]["directory"] = f"{W}/dynamite-turbo/legacy_fortran"

    mp = cfg["multiprocessing_settings"]
    mp["modeliterator"] = "PooledModelIterator"
    mp["total_cores"] = args.cores
    mp["orblib_workers"] = args.cores
    mp["ncpus"] = len(args.dirs)
    mp["ncpus_weights"] = args.ncpus_weights
    mp["orblib_mkl_threads"] = args.mkl_threads
    mp["orblib_box_chunks"] = 16
    mp["orblib_tube_chunks"] = 12
    mp["orblib_box_chunk_weights"] = "mild_graded"
    mp["defer_orblib_compress"] = True
    mp["keep_uncompressed_orblib"] = bool(args.keep_uncompressed)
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

    r1_tbl = Table.read(r1_table_path)
    selected_idx = []
    for prefix in args.dirs:
        matches = [i for i, r in enumerate(r1_tbl) if str(r["directory"]).startswith(prefix)]
        assert len(matches) == 1, f"Expected 1 match for {prefix}, got {matches}"
        selected_idx.append(matches[0])

    t_start = time.perf_counter()
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(asctime)s - %(name)s - %(message)s", datefmt="%H:%M:%S")
    c = dyn.config_reader.Configuration(cfg_path, reset_logging=False)
    param_names = [p.name for p in c.parspace]
    for src_i in selected_idx:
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

    mi = dyn.model_iterator.PooledModelIterator(config=c, par_generator=_NoOpGen(), do_dummy_run=False)
    mi.run_iteration()
    wall = time.perf_counter() - t_start

    t_out = Table.read(os.path.join(out_dyn, "all_models.ecsv"))
    print(f"\n=== VAL4 V3 COMPLETE in {wall:.1f}s ({wall/60:.2f} min) ===", flush=True)
    for k, src_i in enumerate(selected_idx):
        r_new = t_out[k]
        r_ref = r1_tbl[src_i]
        dk = float(r_new["kinchi2"]) - float(r_ref["kinchi2"])
        dc = float(r_new["chi2"]) - float(r_ref["chi2"])
        dm = dc - dk
        print(
            f"  m{k} ({str(r_ref['directory']):24s}): all_done={r_new['all_done']} "
            f"d_kin={dk:+8.1f}  d_mass={dm:+8.1f}  d_chi2={dc:+8.1f}",
            flush=True,
        )

if __name__ == "__main__":
    main()
