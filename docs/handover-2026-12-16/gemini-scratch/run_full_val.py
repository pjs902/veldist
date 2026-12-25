#!/usr/bin/env python3
"""Full-model 30-shell + NNLS scientific validation of champion Fortran binary on astro-node-13.

Integrates & solves FULL 30-shell orbit libraries (15,000 tubes + 15,000 boxes = 810,000 orbits/model!)
for TWO Round-1 benchmark models from dr4grid:
  - orblib_001_001 (M_BH = 71,185.5 M_sun; took 30.2 h wall / ~34 CPU-h in Round 1!)
  - orblib_001_008 (M_BH =  5,701.6 M_sun; Round-1 best kinchi2 = 571,083.9)

Compares wall time, CPU-hours, chi2, kinchi2, per-dataset chi2, and orbital weight correlations
against Round-1 production models!
"""
import argparse, ctypes, os, shutil, sys, time
from pathlib import Path

sys.path.insert(0, "/nexus/posix0/MIA-astro-env/nneum/pesmith")
import grid_env  # noqa: F401,E402

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from astropy.table import Table
from scipy.stats import pearsonr, spearmanr
import yaml

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
GRID_DIR = W / "dr4std/grid"
GRID_OUT = GRID_DIR / "NGC5139_output"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fortran-dir", required=True, help="Directory containing compiled orblib_new_mirror")
    ap.add_argument("--out-dir", default=str(W / "dr4std/inv/fort_val"), help="Validation scratch dir")
    ap.add_argument("--cores", type=int, default=56)
    ap.add_argument("--interpolgrid-name", default="interpolgrid_v11")
    args = ap.parse_args()

    # Fork-safety & MKL setup matching grid_run.py
    try:
        if len(os.sched_getaffinity(0)) == 1 and (os.cpu_count() or 1) > 1:
            os.sched_setaffinity(0, set(range(os.cpu_count())))
    except (AttributeError, OSError):
        pass
    from threadpoolctl import threadpool_info
    for _i in threadpool_info():
        if _i["internal_api"] == "mkl":
            _mkl = ctypes.CDLL(_i["filepath"])
            os.register_at_fork(after_in_child=lambda: _mkl.MKL_Set_Num_Threads_Local(
                int(os.environ.get("MKL_NUM_THREADS", "16"))))

    import dynamite as dyn
    import dynamite.orblib_chunks as oc

    # Point legacy_fortran to our champion binary AND update interpolgrid filename if needed!
    fdir = Path(args.fortran_dir).resolve()
    assert (fdir / "orblib_new_mirror").is_file(), f"missing {fdir}/orblib_new_mirror"

    # Monkey-patch interpolgrid filename check if champion uses a versioned filename
    orig_ig_ready = oc.interpolgrid_ready
    ig_name = args.interpolgrid_name
    def _ig_ready_patched(model_dir):
        p = Path(model_dir) / ig_name
        if not p.is_file() or p.stat().st_size < 1024:
            return False
        import struct
        with open(p, "rb") as f:
            hdr = f.read(24)
            if len(hdr) < 24:
                return False
            r1, t1, t2, t3, t4, r1e = struct.unpack("<6i", hdr)
            if r1 != 16 or r1e != 16:
                return False
            # Header + record2 + grid(3, nrad, ntheta, nphi)
            expected_min = 24 + (4 + 4 + 6*8 + 4) + (4 + 3 * t2 * t3 * t4 * 8 + 4)
            return p.stat().st_size >= expected_min
    if ig_name != "interpolgrid":
        oc.interpolgrid_ready = _ig_ready_patched
        import dynamite.model_iterator as mi
        mi.interpolgrid_ready = _ig_ready_patched

    val_dir = Path(args.out_dir)
    if val_dir.exists():
        shutil.rmtree(val_dir)
    val_dir.mkdir(parents=True)

    # Read Round-1 reference table
    t_r1 = Table.read(GRID_OUT / "all_models.ecsv")
    ref_rows = {}
    for key in ("orblib_001_001", "orblib_001_008"):
        for r in t_r1:
            if key in str(r["directory"]):
                ref_rows[key] = r
                break
        assert key in ref_rows, f"Missing {key} in Round-1 all_models.ecsv"

    # Build clean YAML config from config_pooled.yaml pointing at val_dir & our champion binary
    cfg_data = yaml.safe_load((GRID_DIR / "config_pooled.yaml").read_text())
    cfg_data["io_settings"]["output_directory"] = str(val_dir / "NGC5139_output") + "/"
    cfg_data["io_settings"]["input_directory"] = cfg_data["io_settings"]["input_directory"]
    cfg_data["legacy_settings"]["directory"] = str(fdir)
    cfg_data["multiprocessing_settings"]["total_cores"] = args.cores
    cfg_data["multiprocessing_settings"]["orblib_workers"] = args.cores
    cfg_data["multiprocessing_settings"]["ncpus"] = 2
    cfg_data["multiprocessing_settings"]["ncpus_weights"] = 2
    cfg_data["multiprocessing_settings"]["orblib_box_chunks"] = 24
    cfg_data["multiprocessing_settings"]["orblib_tube_chunks"] = 4
    # Use SpecificModels via parameter_space_settings -> Actually easier: seed all_models.ecsv
    # with the 2 exact parameter rows and run stopping_criteria n_max_iter=0 / GridWalk?
    # Even cleaner: set parameter_space_settings generator_type to SpecificModels? Wait: check
    # DYNAMITE's parameter_space_settings! We can just populate all_models.table with the 2 rows
    # (all_done=False, orblib_done=False, weights_done=False) and set n_max_iter=1, n_max_mods=2!
    cfg_data["parameter_space_settings"]["stopping_criteria"]["n_max_mods"] = 2
    cfg_data["parameter_space_settings"]["stopping_criteria"]["n_max_iter"] = 1
    cfg_data["parameter_space_settings"]["generator_type"] = "LegacyGridSearch"

    cfg_path = val_dir / "config_val.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg_data, sort_keys=False))

    # Copy mass_aper.ecsv from GRID_OUT so MGE projected masses are identical
    out_dir = val_dir / "NGC5139_output"
    out_dir.mkdir(parents=True)
    if (GRID_OUT / "mass_aper.ecsv").exists():
        shutil.copy2(GRID_OUT / "mass_aper.ecsv", out_dir / "mass_aper.ecsv")

    print(f"=== Starting FULL 30-shell + NNLS validation with {fdir.name} ({args.cores} cores) ===", flush=True)
    t0 = time.monotonic()
    c = dyn.config_reader.Configuration(str(cfg_path), reset_logging=True, user_logfile=False, reset_existing_output=False)
    print(f"legacy_directory = {c.settings.legacy_settings['directory']}", flush=True)

    # Seed the exact 2 Round-1 models directly into c.all_models.table (empty directory -> runs cleanly!)
    for idx, key in enumerate(("orblib_001_001", "orblib_001_008")):
        r = ref_rows[key]
        row = {col: r[col] for col in c.all_models.table.colnames if col in t_r1.colnames}
        row["chi2"] = np.nan
        row["kinchi2"] = np.nan
        row["kinmapchi2"] = np.nan
        row["orblib_done"] = False
        row["weights_done"] = False
        row["all_done"] = False
        row["which_iter"] = 0
        row["directory"] = ""
        c.all_models.table.add_row(row)
    c.all_models.save()

    class _NoOpGen:
        status = {"stop": False}
        def generate(self, current_models):
            return None
    it = dyn.model_iterator.PooledModelIterator(config=c, par_generator=_NoOpGen(), do_dummy_run=False)
    it.run_iteration()
    wall_total = time.monotonic() - t0

    import re
    t_new = Table.read(out_dir / "all_models.ecsv")
    print(f"\n=== VALIDATION COMPLETE in {wall_total/60.0:.2f} minutes total wall time! ===", flush=True)
    for idx, key in enumerate(("orblib_001_001", "orblib_001_008")):
        r1 = ref_rows[key]
        r2 = t_new[idx]
        d_chi2 = float(r2["chi2"]) - float(r1["chi2"])
        d_kchi2 = float(r2["kinchi2"]) - float(r1["kinchi2"])
        # Sum exact CPU-hours from merged orblib.log & orblibbox.log
        mod_dir = out_dir / "models" / str(r2["directory"]).split("/")[0] / "datfil"
        cpu_b = cpu_t = 0.0
        for fn, is_box in (("orblib.log", False), ("orblibbox.log", True)):
            p = mod_dir / fn
            if p.exists():
                s = 0.0
                with open(p, errors="ignore") as f:
                    for line in f:
                        if "Time spent one orbit:" in line:
                            m = re.search(r"Time spent one orbit:\s+([0-9.E+-]+)", line)
                            if m:
                                s += float(m.group(1))
                if is_box: cpu_b = s / 3600.0
                else: cpu_t = s / 3600.0
        print(f"  {key} (M_BH={float(r1['m-bh']):7.1f}):")
        print(f"    CPU_h   : Boxes={cpu_b:.2f}h  Tubes={cpu_t:.2f}h  TOTAL={cpu_b+cpu_t:.2f}h")
        print(f"    chi2    : R1={float(r1['chi2']):10.2f}  NEW={float(r2['chi2']):10.2f}  diff={d_chi2:+8.2f} ({100*d_chi2/float(r1['chi2']):+.4f}%)")
        print(f"    kinchi2 : R1={float(r1['kinchi2']):10.2f}  NEW={float(r2['kinchi2']):10.2f}  diff={d_kchi2:+8.2f} ({100*d_kchi2/float(r1['kinchi2']):+.4f}%)")
        # Compare orbital weights
        w1_path = GRID_OUT / "models" / str(r1["directory"]) / "nnls_weights.ecsv"
        w2_path = out_dir / "models" / str(r2["directory"]) / "nnls_weights.ecsv"
        if w1_path.exists() and w2_path.exists():
            w1 = np.asarray(Table.read(w1_path)["weights"], dtype=float)
            w2 = np.asarray(Table.read(w2_path)["weights"], dtype=float)
            pr = pearsonr(w1, w2)[0]
            sr = spearmanr(w1, w2)[0]
            print(f"    weights : pearson r={pr:.5f}, spearman rho={sr:.5f}, n_nonzero R1={(w1>0).sum()} NEW={(w2>0).sum()}")

    delta_r1 = float(ref_rows["orblib_001_001"]["kinchi2"]) - float(ref_rows["orblib_001_008"]["kinchi2"])
    delta_new = float(t_new[0]["kinchi2"]) - float(t_new[1]["kinchi2"])
    print(f"\n  IMBH preference Delta_kinchi2 (71k - 5.7k): R1={delta_r1:+.2f}  NEW={delta_new:+.2f}  diff={delta_new-delta_r1:+.2f}")

if __name__ == "__main__":
    main()
