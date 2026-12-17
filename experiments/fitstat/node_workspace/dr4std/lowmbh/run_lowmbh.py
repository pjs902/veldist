"""Low-M_BH extension of the dr4std grid (handover 09-posterior-scale C4; TASKS queue step 3).
Prepared 2026-12-17; NOT launched. Computes new models EXACTLY like the 132 production turbo models:
dr4std/grid/config_turbo_v3.yaml verbatim (seed 4242, LVM PSF 1.0, 16/12 chunks, qgrid_light_only, ADMM tol 1e-10)
except io_settings.output_directory, run through the same PooledModelIterator path as rerun_top/run_rerun.py
(whose seed-4242 control reproduced the grid kinchi2 553257.75 exactly).

Two batches, each its own sibling output directory (never the grid's), with a reserved which_iter so the
directory names (orblib_100_NNN, orblib_101_NNN) cannot collide with grid names (iterations 0-16) even if the
tables are ever merged into one:
  A  (which_iter 100): 1D M_BH slices, log M_BH = 3.5, 3.6, ..., 4.0 (3162-10000 Msun), all other parameters
     fixed at the best model orblib_012_002/ml02.91 (6) and at the second-ranked orblib_007_001/ml02.91 (6).
  B  (which_iter 101): 12 scrambled-Sobol points, log M_BH uniform in [3.5, 4.0], the other six parameters uniform
     (in DYNAMITE sampling space) in the box spanned by the 10 best grid models; invalid (q,p,u) points skipped.
The prior floor is log M_BH = 3.5 (3162 Msun, config lo); nothing is placed below it.

  python run_lowmbh.py --batch A --dry-run      # writes nothing under the output dir; validates every point
  python run_lowmbh.py --batch A                # integrates + solves (via run_lowmbh.sh / launch.sh only)
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import yaml
from astropy.table import Table
from scipy.stats import qmc

W = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"
GRID = f"{W}/dr4std/grid/"
GRID_TABLE = GRID + "NGC5139_output/all_models.ecsv"
HERE = f"{W}/dr4std/lowmbh"
DYN = f"{W}/dynamite-turbo"
# production code pin (grid iterations 6-16): commit + Fortran executables (md5 read 2026-12-17)
PIN_COMMIT = "e7596e8"
PIN_MD5 = {
    "legacy_fortran/orblib_new_mirror": "4bc9561858ec20f1e13cf5272d49f57d",
    "legacy_fortran/triaxmass": "67f4984d44cb64020a6a2bc93ddf3bf7",
    "legacy_fortran/triaxmassbin": "ec05c595f38504d79f292a20593bab50",
}
BATCH_ITER = {"A": 100, "B": 101}
LOGM = np.round(np.arange(3.5, 4.0001, 0.1), 2)
ANCHORS = ["orblib_012_002/ml02.91/", "orblib_007_001/ml02.91/"]
FREE = ["m-bh", "mscale-sbh", "rscale-sbh", "q-stars", "p-stars", "u-stars", "ml"]
LOGPAR = {"m-bh", "mscale-sbh", "rscale-sbh"}  # logarithmic: true in config_turbo_v3.yaml


def check_pin():
    git = ["git", "-C", DYN]
    head = subprocess.run([*git, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run([*git, "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True).stdout.strip()
    bad = [] if head.startswith(PIN_COMMIT) else [f"dynamite-turbo HEAD {head} != {PIN_COMMIT}"]
    if dirty:
        bad.append(f"dynamite-turbo has tracked changes:\n{dirty}")
    for rel, md5 in PIN_MD5.items():
        got = hashlib.md5(open(os.path.join(DYN, rel), "rb").read()).hexdigest()
        if got != md5:
            bad.append(f"{rel} md5 {got} != {md5} (exe rebuilt: not the grid's code)")
    if bad:
        sys.exit("refusing, code is not the production grid code:\n  " + "\n  ".join(bad))


def grid_row(src, d):
    m = np.where(src["directory"] == d)[0]
    if len(m) != 1:
        sys.exit(f"{d}: {len(m)} matches in {GRID_TABLE}")
    return {p: float(src[m[0]][p]) for p in src.colnames if p in FREE or p in ("a-bh", "c-dh", "f-dh", "a-vesc")}


def points_a(src):
    pts = []
    for d in ANCHORS:
        base = grid_row(src, d)
        for lm in LOGM:
            pts.append({**base, "m-bh": float(10.0**lm), "_tag": f"A:{d[:14]}:logM{lm:.1f}"})
    return pts


def points_b(src, validate, n=12):
    top = src[np.argsort(np.asarray(src["kinchi2"], float))[:10]]
    s = lambda p, v: np.log10(v) if p in LOGPAR else v  # noqa: E731  (sampling space)
    lo = np.array([3.5] + [s(p, np.min(top[p])) for p in FREE[1:]])
    hi = np.array([4.0] + [s(p, np.max(top[p])) for p in FREE[1:]])
    base = grid_row(src, ANCHORS[0])  # fixed (non-free) parameters
    u = qmc.Sobol(d=len(FREE), scramble=True, seed=0).random_base2(m=7)
    pts = []
    for x in lo + u * (hi - lo):
        row = {**base, **{p: float(10.0**v if p in LOGPAR else v) for p, v in zip(FREE, x, strict=True)}}
        if validate(row):
            pts.append({**row, "_tag": f"B:sobol{len(pts):02d}"})
        if len(pts) == n:
            return pts, lo, hi
    sys.exit(f"only {len(pts)} valid Sobol points of {len(u)}")


def make_config(out_dir):
    cfg = yaml.safe_load(open(GRID + "config_turbo_v3.yaml"))
    cfg["io_settings"]["output_directory"] = os.path.join(out_dir, "NGC5139_output") + "/"
    return cfg


def load_config(cfg, path):
    import dynamite as dyn  # noqa: PLC0415  (PYTHONPATH = dynamite-turbo)

    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return dyn, dyn.config_reader.Configuration(path, reset_logging=True, reset_existing_output=False)


def validator(c):
    stars = c.system.get_unique_triaxial_visible_component()

    def ok(row):
        q, p, u = row["q-stars"], row["p-stars"], row["u-stars"]
        if not (0.0 < q <= p <= u < 1.0):
            return False
        for n in FREE:  # inside the prior box (sampling space), else the GP would clip the point onto a bound
            pg = c.parspace.get_parameter_from_name(n).par_generator_settings
            v = np.log10(row[n]) if n in LOGPAR else row[n]
            if not pg["lo"] - 1e-9 <= v <= pg["hi"] + 1e-9:
                return False
        return bool(stars.validate_parset({"q": q, "p": p, "u": u}))

    return ok


def dry_run(args, src):
    tmp = os.path.join(HERE, f"_dryrun_{args.batch}")
    os.makedirs(tmp, exist_ok=True)
    try:
        _, c = load_config(make_config(tmp), os.path.join(tmp, "config.yaml"))
        ok = validator(c)
        pts = points_a(src) if args.batch == "A" else points_b(src, ok)[0]
        for r in pts:
            print(f"{r['_tag']:34s} " + " ".join(f"{p}={r[p]:.5g}" for p in FREE) + f" valid={ok(r)}")
        print(f"batch {args.batch}: {len(pts)} points, all valid: {all(ok(r) for r in pts)}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def run(args, src):
    check_pin()
    out = os.path.join(HERE, args.batch)
    out_dyn = os.path.join(out, "NGC5139_output") + "/"
    if os.path.exists(out_dyn + "all_models.ecsv") or os.path.isdir(out_dyn + "models"):
        sys.exit(f"refusing: {out_dyn} already has all_models.ecsv or models/ (never reuse a model directory)")
    os.makedirs(out, exist_ok=True)
    os.chdir(out)  # dynamite*.log lands here
    dyn, c = load_config(make_config(out), os.path.join(out, "config.yaml"))
    ok = validator(c)
    pts = points_a(src) if args.batch == "A" else points_b(src, ok)[0]
    if not all(ok(r) for r in pts):
        sys.exit("refusing: invalid point (run --dry-run)")
    pnames = [p.name for p in c.parspace]
    for r in pts:
        row = {p: r[p] if p in r else float(c.parspace.get_parameter_from_name(p).par_value) for p in pnames}
        row.update({"which_iter": BATCH_ITER[args.batch], "orblib_done": False, "weights_done": False,
                    "all_done": False, "chi2": np.nan, "kinchi2": np.nan, "kinmapchi2": np.nan,
                    "directory": "", "time_modified": ""})
        c.all_models.table.add_row(row)
    c.all_models.save()
    Table(rows=[[r["_tag"]] + [r[p] for p in FREE] for r in pts], names=["tag", *FREE]).write(
        os.path.join(out, "points.ecsv"), overwrite=True)

    class _NoOpGen:
        status = {"stop": False}

        def generate(self, current_models=None):
            return

    t0 = time.perf_counter()
    dyn.model_iterator.PooledModelIterator(config=c, par_generator=_NoOpGen(), do_dummy_run=False).run_iteration()
    new = Table.read(out_dyn + "all_models.ecsv")
    print(f"=== DONE batch {args.batch} in {(time.perf_counter() - t0) / 60:.1f} min ===", flush=True)
    for r, n in zip(pts, new, strict=True):
        print(f"{r['_tag']:34s} m-bh={r['m-bh']:.0f} kinchi2={float(n['kinchi2']):.2f} all_done={n['all_done']} "
              f"dir={n['directory']}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", choices=["A", "B"], required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    src = Table.read(GRID_TABLE)
    (dry_run if args.dry_run else run)(args, src)


if __name__ == "__main__":
    main()
