#!/usr/bin/env python
"""KKT optimality bound for STORED production weights (no re-solve, no p x p Gram).

For each chosen model of dr4std/grid, evaluate the gradient of the weight-solving
objective at the stored weights (production code, rhs_only=True accumulator) and
report _kkt_gap_bounds' gap_sc: an upper bound, in objective (chi2) units, on how far
the stored solution is from the exact optimum. This bounds the chi2 error caused by
any ADMM non-convergence that the production driver's logging.disable(WARNING) hid.
Logic follows Gemini's dr4std/inv/fix_interp/check_kkt.py (reviewed), with the
library read through a scratch datfil/ of symlinks (nothing in dr4std/grid is written).

Usage: PYTHONPATH=$W/dynamite-turbo python test_c_kkt.py top5 [rand3]
       PYTHONPATH=$W/dynamite-turbo python test_c_kkt.py orblib_012_003/ml02.95/ ...
Output: runs/kkt/<dir>.json and one summary line per model.
"""
import json, os, shutil, sys, time
import numpy as np
import yaml
from astropy.table import Table

W = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"
GRID = f"{W}/dr4std/grid"
OUT = f"{GRID}/NGC5139_output"
AUD = f"{W}/audit_turbo/weight_solving"
import dynamite as dyn
from dynamite.weight_solvers import _kkt_gap_bounds, NormalEquationAccumulator
assert "dynamite-turbo" in os.path.realpath(dyn.__file__), dyn.__file__

_orig_add = NormalEquationAccumulator.add
def _add_with_colsq(self, A_block, b_block, row_nnz=None):  # exact column norms in rhs_only mode
    if not hasattr(self, "_col_sq"):
        self._col_sq = np.zeros(self.n_orbs)
    self._col_sq += np.einsum("ij,ij->j", A_block, A_block)
    return _orig_add(self, A_block, b_block, row_nnz=row_nnz)
NormalEquationAccumulator.add = _add_with_colsq

t_all = Table.read(f"{OUT}/all_models.ecsv")
turbo = [i for i, r in enumerate(t_all) if r["which_iter"] >= 6 and np.isfinite(r["kinchi2"])]
sel = []
for a in sys.argv[1:]:
    if a.startswith("top"):
        sel += sorted(turbo, key=lambda i: t_all["kinchi2"][i])[: int(a[3:])]
    elif a.startswith("rand"):
        sel += list(np.random.default_rng(0).choice(turbo, int(a[4:]), replace=False))
    else:
        sel += [i for i, r in enumerate(t_all) if str(r["directory"]) == a]
sel = list(dict.fromkeys(int(i) for i in sel))
cfg0 = yaml.safe_load(open(f"{GRID}/config_turbo_v3.yaml"))
os.makedirs(f"{AUD}/runs/kkt", exist_ok=True)
for i in sel:
    row = t_all[i]
    ddir = str(row["directory"]); orb_dir, ml_dir = ddir.rstrip("/").split("/")
    run = f"{AUD}/runs/kkt/{orb_dir}_{ml_dir}"
    shutil.rmtree(run, ignore_errors=True)
    out = f"{run}/NGC5139_output/"; mod = f"{out}models/{orb_dir}/"
    os.makedirs(f"{mod}datfil"); os.makedirs(f"{mod}{ml_dir}")
    src = f"{OUT}/models/{orb_dir}/"
    for p in os.listdir(src):
        if p not in ("datfil", ml_dir):
            os.symlink(src + p, mod + p)
    for p in os.listdir(src + "datfil"):
        if not p.endswith(".npz"):
            os.symlink(src + "datfil/" + p, mod + "datfil/" + p)
    for p in os.listdir(src + ml_dir):
        shutil.copy2(src + ml_dir + "/" + p, mod + ml_dir + "/" + p)
    shutil.copy2(f"{OUT}/mass_aper.ecsv", out + "mass_aper.ecsv")
    Table(t_all[[i]]).write(out + "all_models.ecsv", format="ascii.ecsv", overwrite=True)
    cfg = dict(cfg0); cfg["io_settings"] = dict(cfg0["io_settings"], output_directory=out)
    yaml.safe_dump(cfg, open(f"{run}/config.yaml", "w"), sort_keys=False)
    t0 = time.perf_counter()
    c = dyn.config_reader.Configuration(f"{run}/config.yaml", reset_logging=False)
    m = c.all_models.get_model_from_row(0)
    orblib = m.get_orblib()
    ws = dyn.weight_solvers.NNLS(config=c, model=m)
    w = np.asarray(Table.read(f"{OUT}/models/{ddir}orbit_weights.ecsv")["weights"], float)
    ws._vp_grad_w = w
    gp = ws.construct_gram_and_rhs_blockwise(orblib, rhs_only=True, chi2_w=w)
    acc = ws._vp_acc
    dg = acc._col_sq
    col = np.sqrt(np.maximum(dg, 0.0)); col[dg <= 0] = 1.0
    shift = getattr(ws, "ridge_lambda", 0.0) * float(np.mean(dg / col ** 2))
    gap_sc, gap_lin = _kkt_gap_bounds(acc.g, w, col, shift, 1.0)
    chi2_sum = sum(float(v) for v in acc.chi2.values())
    res = dict(directory=ddir, which_iter=int(row["which_iter"]), kinchi2_table=float(row["kinchi2"]),
               chi2_table=float(row["chi2"]), chi2_sum_recomputed=chi2_sum, gap_sc=float(gap_sc),
               gap_lin=float(gap_lin), sum_w=float(w.sum()), wall_s=time.perf_counter() - t0,
               chi2_by_tag={k: float(v) for k, v in acc.chi2.items()})
    json.dump(res, open(f"{run}.json", "w"), indent=1)
    print(f"KKT {ddir} iter={res['which_iter']} kinchi2={res['kinchi2_table']:.1f} gap_sc={gap_sc:.3e} gap_lin={gap_lin:.3e} sum_w={w.sum():.12f} ({res['wall_s']:.0f}s)", flush=True)
    shutil.rmtree(run, ignore_errors=True)  # keep only the json
