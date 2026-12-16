import argparse, logging, os, shutil, time, yaml
import numpy as np
from astropy.table import Table
import dynamite as dyn

class _NoOpGen:
    def __init__(self): self.status = {"stop": False}
    def generate(self, current_models=None): return

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dir-prefix", required=True)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--perturb", type=float, default=0.0)
    ap.add_argument("--cores", type=int, default=24)
    args = ap.parse_args()

    W = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"
    cfg = yaml.safe_load(open(f"{W}/dr4std/grid/config_pooled.yaml"))
    out_dyn = os.path.join(args.out_dir, "NGC5139_output")
    if os.path.exists(out_dyn): shutil.rmtree(out_dyn)
    os.makedirs(args.out_dir, exist_ok=True)

    cfg["io_settings"]["input_directory"] = f"{W}/dr4std/grid/input/NGC5139_dr4grid_xeast/"
    cfg["io_settings"]["output_directory"] = out_dyn + "/"
    cfg["legacy_settings"]["directory"] = f"{W}/dynamite-turbo/legacy_fortran"
    cfg["orblib_settings"]["random_seed"] = args.seed

    mp = cfg["multiprocessing_settings"]
    mp["modeliterator"] = "PooledModelIterator"
    mp["total_cores"] = args.cores
    mp["orblib_workers"] = args.cores
    mp["ncpus"] = 1
    mp["ncpus_weights"] = 1
    mp["orblib_mkl_threads"] = 16
    mp["orblib_box_chunks"] = 16
    mp["orblib_tube_chunks"] = 12
    mp["orblib_box_chunk_weights"] = "mild_graded"
    mp["defer_orblib_compress"] = True
    mp["keep_uncompressed_orblib"] = True
    mp["parallel_start_grid"] = False
    mp["qgrid_light_only"] = True

    ws = cfg["weight_solver_settings"]
    ws["gram_active_cols"] = True
    ws["gram_syrk_dtype"] = "float64"
    ws["gram_chunk_rows"] = 8192
    ws["admm_precision"] = "float64"
    ws["admm_tol"] = 1e-10

    cfg_path = os.path.join(args.out_dir, "config.yaml")
    with open(cfg_path, "w") as f: yaml.safe_dump(cfg, f, sort_keys=False)

    r1_tbl = Table.read(f"{W}/dr4std/grid/NGC5139_output/all_models.ecsv")
    src_i = [i for i, r in enumerate(r1_tbl) if str(r["directory"]).startswith(args.dir_prefix)][0]
    src_row = r1_tbl[src_i]

    t0 = time.perf_counter()
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(asctime)s - %(message)s", datefmt="%H:%M:%S")
    c = dyn.config_reader.Configuration(cfg_path, reset_logging=False)
    row_dict = {p.name: float(src_row[p.name]) for p in c.parspace}
    if args.perturb != 0.0:
        row_dict["ml"] = row_dict["ml"] * (1.0 + args.perturb)
    row_dict.update({"which_iter": 0, "orblib_done": False, "weights_done": False, "all_done": False,
                     "chi2": np.nan, "kinchi2": np.nan, "kinmapchi2": np.nan, "directory": "", "time_modified": ""})
    c.all_models.table.add_row(row_dict)
    c.all_models.save()

    mi = dyn.model_iterator.PooledModelIterator(config=c, par_generator=_NoOpGen(), do_dummy_run=False)
    mi.run_iteration()
    wall = time.perf_counter() - t0
    r_new = Table.read(os.path.join(out_dyn, "all_models.ecsv"))[0]
    dk = float(r_new["kinchi2"]) - float(src_row["kinchi2"])
    dc = float(r_new["chi2"]) - float(src_row["chi2"])
    dm = dc - dk
    print(f"=== DONE ({os.path.basename(args.out_dir)}) in {wall/60:.2f} min ===", flush=True)
    print(f"  chi2={float(r_new['chi2']):.2f} kinchi2={float(r_new['kinchi2']):.2f} | vs dr4grid: d_kin={dk:+.1f} d_mass={dm:+.1f} d_chi2={dc:+.1f}", flush=True)

if __name__ == "__main__":
    main()
