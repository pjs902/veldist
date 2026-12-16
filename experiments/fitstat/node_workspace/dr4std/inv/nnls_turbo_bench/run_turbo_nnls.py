import os, sys, time, json, shutil, yaml
from collections import defaultdict
import numpy as np
from astropy.table import Table

W = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"
B = f"{W}/dr4std/inv/nnls_turbo_bench"
BASE_CFG = f"{W}/dr4std/inv/nnls_bench/f64_t1e10_m16/config.yaml"
R1_TABLE = Table.read(f"{W}/dr4std/grid/NGC5139_output/all_models.ecsv")
r1_row = [r for r in R1_TABLE if "orblib_001_001" in str(r["directory"])][0]
R1_CHI2 = float(r1_row["chi2"])
R1_KINCHI2 = float(r1_row["kinchi2"])
print(f"Round-1 reference orblib_001_001: chi2={R1_CHI2:.4f}, kinchi2={R1_KINCHI2:.4f}", flush=True)

import dynamite as dyn

configs = [
    ("hyb_exact_f64_a16", dict(gram_active_cols=True, gram_syrk_dtype="float64", gram_chunk_rows=8192, admm_precision="float64", admm_alpha=1.6, admm_tol=1e-10)),
    ("hyb_f32admm_a16",   dict(gram_active_cols=True, gram_syrk_dtype="float64", gram_chunk_rows=8192, admm_precision="float32", admm_alpha=1.6, admm_tol=1e-10)),
    ("hyb_f32all_a16",    dict(gram_active_cols=True, gram_syrk_dtype="float32", gram_chunk_rows=8192, admm_precision="float32", admm_alpha=1.6, admm_tol=1e-9)),
]

for name, ws_overrides in configs:
    run_dir = f"{B}/{name}"
    if os.path.exists(run_dir):
        shutil.rmtree(run_dir)
    mod_dir = f"{run_dir}/NGC5139_output/models/orblib_001_001"
    os.makedirs(f"{mod_dir}/datfil", exist_ok=True)
    os.makedirs(f"{mod_dir}/ml02.66", exist_ok=True)
    shutil.copytree(f"{W}/dr4std/grid/NGC5139_output/models/orblib_001_001/infil", f"{mod_dir}/infil", symlinks=True)
    for fn in os.listdir(f"{B}/plain_datfil"):
        os.symlink(f"{B}/plain_datfil/{fn}", f"{mod_dir}/datfil/{fn}")
    shutil.copy(f"{W}/dr4std/inv/nnls_bench/f64_t1e10_m16/NGC5139_output/all_models.ecsv", f"{run_dir}/NGC5139_output/all_models.ecsv")
    shutil.copy(f"{W}/dr4std/inv/nnls_bench/f64_t1e10_m16/NGC5139_output/mass_aper.ecsv", f"{run_dir}/NGC5139_output/mass_aper.ecsv")

    cfg = yaml.safe_load(open(BASE_CFG))
    cfg["io_settings"]["output_directory"] = f"{run_dir}/NGC5139_output/"
    cfg["weight_solver_settings"].update(ws_overrides)
    cfg_path = f"{run_dir}/config.yaml"
    with open(cfg_path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    prof_path = f"{run_dir}/gram_profile.json"
    os.environ["DYNAMITE_GRAM_PROFILE"] = prof_path

    print(f"\n================ {name}: {ws_overrides} ================", flush=True)
    t0 = time.perf_counter()
    c = dyn.config_reader.Configuration(cfg_path, reset_logging=False)
    model = c.all_models.get_model_from_row(0)
    orblib = dyn.orblib.LegacyOrbitLibrary(config=c, mod_dir=model.directory_noml, parset=model.parset)
    t_ws0 = time.perf_counter()
    ws = model.get_weights(orblib=orblib)
    dt_ws = time.perf_counter() - t_ws0
    chi2 = float(model.chi2)
    kinchi2 = float(model.kinchi2)
    print(f"RESULT {name}: wall_ws={dt_ws:.1f}s ({dt_ws/60:.2f} min) | chi2={chi2:.4f} (diff={chi2-R1_CHI2:+.4f}) | kinchi2={kinchi2:.4f} (diff={kinchi2-R1_KINCHI2:+.4f})", flush=True)
    if os.path.isfile(prof_path):
        d = json.load(open(prof_path))
        tot = defaultdict(float); cnt = defaultdict(int)
        for p in d["phases"]:
            if "seconds" in p:
                tot[p["name"]] += p["seconds"]; cnt[p["name"]] += 1
        print("  Top profile phases:", flush=True)
        for k in sorted(tot, key=lambda x: -tot[x])[:10]:
            print(f"    {k:32s} {cnt[k]:5d}x {tot[k]:7.2f}s", flush=True)
