#!/usr/bin/env python
"""Same-library before/after for feature/production-v3 (speed-ups R1/R2/R3, optional KL ridge).

One process per cell; --code-dir selects the dynamite export (PYTHONPATH is set from it here).
  python test_v3_same_library.py --code-dir $W/tmp/dyn_v3/base --tag base_r1
  python test_v3_same_library.py --code-dir $W/tmp/dyn_v3/v3   --tag v3_r1
  python test_v3_same_library.py --code-dir $W/tmp/dyn_v3/v3   --tag v3_r1_polish --set admm_polish_gap=1e-6
Library: r1 = orblib_001_001/ml02.66 (the B1 library), weight settings from config_turbo_v3.yaml,
overridden by --set k=v (YAML value) / --unset k. Nothing under dr4std/grid is written: the library
files are symlinked into runs/<tag>/. Output runs/<tag>/{result.json, weights.npy, gram_profile.json}.
result.json: wall and Gram time, SHA-256 of the normalised P and q handed to the solver (pre-ridge),
ADMM meta, peak RSS, and the comparison with the stored grid weights. Compare cells with compare_v3.py.
"""
import argparse, glob, hashlib, json, os, re, resource, shutil, sys, time
W = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"
HERE = f"{W}/tmp/dyn_v3"
GRID = f"{W}/dr4std/grid"
OUT = f"{GRID}/NGC5139_output"
ap = argparse.ArgumentParser()
ap.add_argument("--code-dir", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--lib", default="orblib_001_001/ml02.66/")
ap.add_argument("--set", action="append", default=[], help="weight_solver_settings override k=v (YAML value)")
ap.add_argument("--unset", action="append", default=[])
args = ap.parse_args()
run = f"{HERE}/runs/{args.tag}"
if os.path.exists(run):
    sys.exit(f"{run} exists: pick a new --tag")
os.makedirs(run)
os.environ["DYNAMITE_GRAM_PROFILE"] = f"{run}/gram_profile.json"
sys.path.insert(0, args.code_dir)
import numpy as np
import yaml
from astropy.table import Table
import dynamite as dyn
from dynamite import weight_solvers as ws
assert os.path.realpath(dyn.__file__).startswith(os.path.realpath(args.code_dir)), dyn.__file__
assert ws._fast_orblib.available(), "build libfast_orblib.so in the export first"

def sha(a):
    a = a if a.flags["C_CONTIGUOUS"] else a.T
    assert a.flags["C_CONTIGUOUS"], "neither C nor F contiguous"
    return hashlib.sha256(memoryview(a).cast("B")).hexdigest()

T = {}
_orig = ws.NNLS.construct_gram_and_rhs_blockwise
def _wrapped(self, orblib, *a, **k):
    t0 = time.perf_counter()
    gp = _orig(self, orblib, *a, **k)
    T["gram_s"] = time.perf_counter() - t0
    if gp.P is not None:
        t1 = time.perf_counter()
        T["sha_P"], T["sha_q"] = sha(gp.P), sha(np.ascontiguousarray(gp.q))
        r = np.random.default_rng(12345).standard_normal(gp.P.shape[0])
        np.savez(f"{run}/fingerprint.npz", q=np.asarray(gp.q), diagP=np.diag(gp.P).copy(), Pr=gp.P @ r)
        T["sha_s"] = time.perf_counter() - t1  # excluded from gram_s
    return gp
ws.NNLS.construct_gram_and_rhs_blockwise = _wrapped

t_all = Table.read(f"{OUT}/all_models.ecsv")
row_i = [i for i, r in enumerate(t_all) if str(r["directory"]) == args.lib][0]
row = t_all[row_i]
orb_dir, ml_dir = args.lib.rstrip("/").split("/")
ref_w = np.asarray(Table.read(f"{OUT}/models/{args.lib}orbit_weights.ecsv")["weights"], float)
out = f"{run}/NGC5139_output/"
mod = f"{out}models/{orb_dir}/"
os.makedirs(f"{mod}datfil"); os.makedirs(f"{mod}{ml_dir}")
src = f"{OUT}/models/{orb_dir}/"
for p in os.listdir(src):
    if p not in ("datfil", ml_dir):
        os.symlink(src + p, mod + p)
for p in os.listdir(src + "datfil"):
    if not p.endswith(".npz"):  # walk/density caches: each code reads the library itself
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
cfg = yaml.safe_load(open(f"{GRID}/config_turbo_v3.yaml"))
cfg["io_settings"]["output_directory"] = out
wss = cfg["weight_solver_settings"]
for kv in args.set:
    k, v = kv.split("=", 1)
    wss[k] = yaml.safe_load(v)
for k in args.unset:
    wss.pop(k)
cfg_path = f"{run}/config.yaml"
yaml.safe_dump(cfg, open(cfg_path, "w"), sort_keys=False)
print("weight_solver_settings:", json.dumps(wss), flush=True)
c = dyn.config_reader.Configuration(cfg_path, reset_logging=True, user_logfile=f"{run}/dynamite", reset_existing_output=False)
model = c.all_models.get_model_from_row(0)
orblib = dyn.orblib.LegacyOrbitLibrary(config=c, mod_dir=model.directory_noml, parset=model.parset)
t0 = time.perf_counter()
model.get_weights(orblib=orblib)
wall = time.perf_counter() - t0 - T.get("sha_s", 0.0)
wt = Table.read(f"{model.directory}orbit_weights.ecsv")
new_w = np.asarray(wt["weights"], float)
np.save(f"{run}/weights.npy", new_w)
d = new_w - ref_w
logtxt = "".join(open(f).read() for f in glob.glob(f"{run}/dynamite*"))
res = dict(
    tag=args.tag, code_dir=args.code_dir, library=args.lib, settings=wss, wall_s=wall, **T,
    peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2,
    meta={k: (v if isinstance(v, (int, float, str, bool)) else str(v)) for k, v in wt.meta.items()},
    new=dict(chi2=float(model.chi2), kinchi2=float(model.kinchi2)),
    ref=dict(chi2=float(row["chi2"]), kinchi2=float(row["kinchi2"])),
    vs_grid_max_abs_dw=float(np.abs(d).max()), vs_grid_support_sym_diff=int(((ref_w > 0) != (new_w > 0)).sum()),
    n_support=int((new_w > 0).sum()),
    admm_lines=re.findall(r"ADMM (?:QP: status|done).*", logtxt)[-3:],
)
json.dump(res, open(f"{run}/result.json", "w"), indent=1)
print(json.dumps(res, indent=1), flush=True)
