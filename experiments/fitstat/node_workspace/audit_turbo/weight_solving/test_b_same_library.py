#!/usr/bin/env python
"""Same-library NNLS cross-check: legacy (dynamite-6aa90a7) vs production
(dynamite-turbo e7596e8) weight solving on ONE stored orbit library.

Usage (one process per (code, library) cell; PYTHONPATH selects the code):
  python test_b_same_library.py --code turbo  --lib r1   # turbo NNLS, legacy R1 library
  python test_b_same_library.py --code legacy --lib r1   # legacy NNLS re-run (replicate baseline)
  python test_b_same_library.py --code turbo  --lib best # turbo NNLS re-run on best turbo model
  python test_b_same_library.py --code legacy --lib best # legacy NNLS on a turbo library (may fail: light qgrid)
The stored grid weights/chi2 of the library are the reference. Nothing under
dr4std/grid is written: .bz2 files are symlinked into a fresh scratch datfil/
so decompressed temporaries land under $W/audit_turbo/weight_solving/runs/.
Output: runs/<code>_<lib>/result.json (max|dw|, L1, chi2 deltas, ADMM stats).
"""
import argparse, glob, json, os, re, shutil, sys, time
import numpy as np
import yaml
from astropy.table import Table

W = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"
GRID = f"{W}/dr4std/grid"
OUT = f"{GRID}/NGC5139_output"
AUD = f"{W}/audit_turbo/weight_solving"
CODE = {"turbo": f"{W}/dynamite-turbo", "legacy": f"{W}/dynamite-6aa90a7"}
# weight_solver_settings: turbo = production config_turbo_v3; legacy = the R1 config (6aa90a7); the two blocks are identical except the 3 new turbo keys at their defaults
CFG = {"turbo": f"{GRID}/config_turbo_v3.yaml", "legacy": f"{GRID}/config_split_r1_backup.yaml"}

ap = argparse.ArgumentParser()
ap.add_argument("--code", choices=CODE, required=True)
ap.add_argument("--lib", default="r1", help="r1 = orblib_001_001 (legacy R1), best = min-kinchi2 turbo model, or a directory like orblib_012_003/ml02.95/")
args = ap.parse_args()
import dynamite as dyn
assert os.path.realpath(dyn.__file__).startswith(os.path.realpath(CODE[args.code])), (dyn.__file__, CODE[args.code])

t_all = Table.read(f"{OUT}/all_models.ecsv")
if args.lib == "r1":
    row_i = [i for i, r in enumerate(t_all) if str(r["directory"]).startswith("orblib_001_001/")][0]
elif args.lib == "best":
    turbo_rows = [i for i, r in enumerate(t_all) if r["which_iter"] >= 6 and np.isfinite(r["kinchi2"])]
    row_i = min(turbo_rows, key=lambda i: t_all["kinchi2"][i])
else:
    row_i = [i for i, r in enumerate(t_all) if str(r["directory"]) == args.lib][0]
row = t_all[row_i]
ddir = str(row["directory"])            # e.g. orblib_001_001/ml02.66/
orb_dir, ml_dir = ddir.rstrip("/").split("/")
ref_w = np.asarray(Table.read(f"{OUT}/models/{ddir}orbit_weights.ecsv")["weights"], float)
ref = {k: float(row[k]) for k in ("chi2", "kinchi2", "kinmapchi2", "chi2_ext_added") if k in row.colnames}
print(f"library {ddir} which_iter={row['which_iter']} ref {ref}", flush=True)

tag = f"{args.code}_{args.lib.replace('/', '_')}"
run = f"{AUD}/runs/{tag}"
if os.path.exists(run):
    shutil.rmtree(run)
out = f"{run}/NGC5139_output/"
mod = f"{out}models/{orb_dir}/"
os.makedirs(f"{mod}datfil"); os.makedirs(f"{mod}{ml_dir}")
src = f"{OUT}/models/{orb_dir}/"
for p in os.listdir(src):
    if p not in ("datfil", ml_dir):
        os.symlink(src + p, mod + p)
for p in os.listdir(src + "datfil"):
    if p.endswith(".npz"):  # legacy walk/density caches: let each code read the library itself
        continue
    os.symlink(src + "datfil/" + p, mod + "datfil/" + p)
shutil.copy2(f"{OUT}/mass_aper.ecsv", out + "mass_aper.ecsv")
t1 = t_all[[row_i]]
for k in ("weights_done", "all_done"):
    if k in t1.colnames:
        t1[k] = False
for k in ("chi2", "kinchi2", "kinmapchi2"):
    if k in t1.colnames:
        t1[k] = np.nan
t1.write(out + "all_models.ecsv", format="ascii.ecsv", overwrite=True)

cfg = yaml.safe_load(open(CFG[args.code]))
cfg["io_settings"]["output_directory"] = out
cfg_path = f"{run}/config.yaml"
yaml.safe_dump(cfg, open(cfg_path, "w"), sort_keys=False)
ws_set = cfg["weight_solver_settings"]
print("weight_solver_settings:", json.dumps(ws_set), flush=True)

c = dyn.config_reader.Configuration(cfg_path, reset_logging=True, user_logfile=f"{run}/dynamite", reset_existing_output=False)
model = c.all_models.get_model_from_row(0)
orblib = dyn.orblib.LegacyOrbitLibrary(config=c, mod_dir=model.directory_noml, parset=model.parset)
t0 = time.perf_counter()
model.get_weights(orblib=orblib)
dt = time.perf_counter() - t0

new_w = np.asarray(Table.read(f"{model.directory}orbit_weights.ecsv")["weights"], float)
d = new_w - ref_w
big = ref_w > 1e-6 * ref_w.max()
res = dict(
    code=args.code, code_dir=CODE[args.code], library=ddir, which_iter=int(row["which_iter"]),
    wall_s=dt, ref=ref,
    new=dict(chi2=float(model.chi2), kinchi2=float(model.kinchi2), kinmapchi2=float(getattr(model, "kinmapchi2", np.nan))),
    max_abs_dw=float(np.abs(d).max()), L1_dw=float(np.abs(d).sum()),
    max_rel_dw_on_w_gt_1em6_wmax=float((np.abs(d)[big] / ref_w[big]).max()),
    n_support_ref=int((ref_w > 0).sum()), n_support_new=int((new_w > 0).sum()),
    support_sym_diff=int(((ref_w > 0) != (new_w > 0)).sum()),
)
res["d_chi2"] = res["new"]["chi2"] - ref.get("chi2", np.nan)
res["d_kinchi2"] = res["new"]["kinchi2"] - ref.get("kinchi2", np.nan)
logtxt = "".join(open(f).read() for f in glob.glob(f"{run}/dynamite*"))
res["admm_status_lines"] = re.findall(r"ADMM QP: status=.*", logtxt)[-3:]
json.dump(res, open(f"{run}/result.json", "w"), indent=1)
print(json.dumps(res, indent=1), flush=True)
