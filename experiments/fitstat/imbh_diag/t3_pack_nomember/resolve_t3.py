#!/usr/bin/env python3
"""IMBH diagnosis Test 3: weight-solve-only refits of the top Grid v3 models on a rebuilt HST pack.

For each selected Grid v3 model, the existing orbit library is symlinked into a fresh directory under
$W/dr4std/imbh_diag/t3_pack_nomember/resolve/<variant>/ (nothing in grid_v3 is written), the Grid v3 config
(config_draft.yaml: mf_wseqp, pearson_kl_mrad lambda 0.5, shell_plus_outer_polar) is used with only
io_settings.input_directory changed to the variant's pack, and DYNAMITE re-solves the weights. Each solve is then
decomposed per dataset and radial shell with the Grid v3 audit contractor (decomp_test1.py, frozen copy here),
which also asserts that its reconstructed kinchi2 equals the solver's to < 0.05.

Variants: quality | prod_fast | bright18 | bright18_quality (packs from build_t3_pack.py), prod (control: production pack, must reproduce the
Grid v3 table), orig (no solve: decompose the original Grid v3 weights, the baseline for comparison).
Models: top --n IMBH (m-bh >= 2e4) and top --n no-IMBH (m-bh <= 1e3) Grid v3 models by kinchi2.
Parallelism: --part k --nparts n splits the model list; each process uses MKL_NUM_THREADS (16) threads.
Usage: see run_t3.sh.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
import resource
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from astropy.table import Table

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
HERE = W / "dr4std/imbh_diag/t3_pack_nomember"
G3 = W / "dr4std/grid_v3"
G3_OUT = G3 / "NGC5139_output"
G3_CFG = G3 / "config_draft.yaml"
SO = G3 / "audit_diag/libaudit_contract.so"
PACKS = {"quality": HERE / "quality/pack", "prod_fast": HERE / "prod_fast/pack",
         "bright18": HERE / "bright18/pack", "bright18_quality": HERE / "bright18_quality/pack", "prod": W / "dr4std/pack_v2_gg_floor"}
# Grid v3 all_models.ecsv was truncated 372 -> 324 rows at 04:03 on 2026-12-21 (lost the iter-27 rows) while resolves ran,
# so rows are read from a frozen snapshot of the 20 selected models (rows saved by the "orig" variant, column
# grid_v3_row = original Grid v3 row index). shortcut: only valid for --n <= 10, rebuild via make_snapshot() otherwise.
SNAP = HERE / "grid_v3_selected_rows.ecsv"
PARAMS = ("m-bh", "mscale-sbh", "rscale-sbh", "q-stars", "p-stars", "u-stars", "ml")


def make_snapshot() -> None:
    from astropy.table import vstack
    rows = []
    for f in sorted((HERE / "results/orig").glob("*.json")):
        d = json.loads(f.read_text())
        r = Table.read(HERE / "resolve/orig" / d["directory"] / "NGC5139_output/all_models.ecsv")
        r["grid_v3_row"] = d["row"]
        rows.append(r)
    vstack(rows).write(SNAP, format="ascii.ecsv", overwrite=True)


def load_table() -> Table:
    return Table.read(SNAP)


def select_models(n: int) -> list[int]:
    assert n <= 10, "snapshot holds only the top 10 + 10"
    t = load_table()
    idx = [i for i in np.argsort(np.asarray(t["kinchi2"], float)) if bool(t["all_done"][i])]
    imbh = [int(i) for i in idx if float(t["m-bh"][i]) >= 2e4][:n]
    noimbh = [int(i) for i in idx if float(t["m-bh"][i]) <= 1e3][:n]
    return imbh + noimbh


@contextmanager
def _run_lock(run_dir: Path):
    """Exclusive lockfile preventing concurrent processes from clobbering ``run_dir``."""
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    lock = run_dir.parent / f".{run_dir.name}.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError as err:
        msg = f"Concurrent run lock exists ({lock}); refusing to clobber {run_dir}"
        raise RuntimeError(msg) from err
    try:
        os.write(fd, f"pid={os.getpid()}\n".encode())
        os.close(fd)
        yield
    finally:
        lock.unlink(missing_ok=True)


def _is_certified(meta: dict) -> bool:
    return bool(meta.get("certified", meta.get("admm_converged", True)))


def link_library(row, run_dir: Path) -> Path:
    """Fresh output tree whose model dir symlinks the Grid v3 library (datfil entries individually)."""
    rel = str(row["directory"]).strip().rstrip("/")
    orb_dir, ml_dir = rel.split("/")
    out = run_dir / "NGC5139_output"
    mod = out / "models" / orb_dir
    (mod / "datfil").mkdir(parents=True)
    (mod / ml_dir).mkdir()
    src = G3_OUT / "models" / orb_dir
    for p in os.listdir(src):
        if p not in ("datfil", ml_dir, "orblib_input.sha256"):
            os.symlink(src / p, mod / p)
    for p in os.listdir(src / "datfil"):
        if p == "orblib_input.sha256":
            continue
        os.symlink(src / "datfil" / p, mod / "datfil" / p)
    shutil.copy2(G3_OUT / "mass_aper.ecsv", out / "mass_aper.ecsv")
    return out


def write_config(out: Path, run_dir: Path, pack: Path) -> Path:
    cfg = yaml.safe_load(G3_CFG.read_text())
    cfg["io_settings"]["input_directory"] = str(pack) + "/"
    cfg["io_settings"]["output_directory"] = str(out) + "/"
    cfg["multiprocessing_settings"]["ncpus_weights"] = 1
    # Refits symlink pre-existing orbit libraries into fresh run dirs (guarded by resolve_t3's own input_hash).
    cfg.setdefault("weight_solver_settings", {})["allow_legacy_unhashed"] = True
    p = run_dir / "config.yaml"
    p.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return p


def solve(row_i: int, variant: str, dyn, *, input_hash: str | None = None) -> Path:
    """Re-solve weights of Grid v3 row row_i on the variant pack; returns the config path of the run."""
    t = load_table()
    row = t[row_i]
    run_dir = HERE / "resolve" / variant / str(row["directory"]).strip().rstrip("/").replace("/", "_")
    with _run_lock(run_dir):
        done = run_dir / "solved.json"
        if done.exists():
            done_data = json.loads(done.read_text())
            if _is_certified(done_data["meta"]):  # an unfinished fit is solved again
                if input_hash is not None and done_data.get("input_hash") != input_hash:
                    if not os.environ.get("REDO"):
                        msg = (
                            f"Input hash mismatch in {done}: stored={done_data.get('input_hash')!r} != current={input_hash!r}; "
                            "refusing to reuse stale solved weights (remove directory or set REDO=1)."
                        )
                        raise RuntimeError(msg)
                else:
                    return run_dir / "config.yaml"
        if run_dir.exists():
            if not (done.exists() or os.environ.get("REDO")):
                msg = f"{run_dir} already exists without solved.json; refusing to clobber (remove it or set REDO=1)."
                raise FileExistsError(msg)
            shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True, exist_ok=False)
        out = link_library(row, run_dir)
        t1 = t[[row_i]]
        t1.remove_column("grid_v3_row")
        t1["weights_done"] = False
        t1["all_done"] = False
        for k in ("chi2", "kinchi2", "kinmapchi2"):
            t1[k] = np.nan
        t1.write(out / "all_models.ecsv", format="ascii.ecsv", overwrite=True)
        cfg_path = write_config(out, run_dir, PACKS[variant])
        c = dyn.config_reader.Configuration(str(cfg_path), reset_logging=True, user_logfile=str(run_dir / "dynamite"),
                                            reset_existing_output=False)
        model = c.all_models.get_model_from_row(0)
        orblib = dyn.orblib.LegacyOrbitLibrary(config=c, mod_dir=model.directory_noml, parset=model.parset)
        t0 = time.perf_counter()
        model.get_weights(orblib=orblib)
        meta = Table.read(Path(model.directory) / "orbit_weights.ecsv").meta
        ok = _is_certified(meta)
        # store chi2 in the run's table so the decomposition can check its reconstruction against it
        t1["chi2"], t1["kinchi2"], t1["weights_done"], t1["all_done"] = model.chi2, model.kinchi2, ok, ok
        t1.write(out / "all_models.ecsv", format="ascii.ecsv", overwrite=True)
        solved_rec = {
            "wall_s": round(time.perf_counter() - t0, 1), "kinchi2": float(model.kinchi2), "chi2": float(model.chi2),
            "peak_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2, 2),
            "meta": {k: (v if isinstance(v, (int, float, str, bool)) else str(v)) for k, v in meta.items()},
        }
        if input_hash is not None:
            solved_rec["input_hash"] = input_hash
        done.write_text(json.dumps(solved_rec, indent=1))
        return cfg_path


def link_original(row_i: int) -> Path:
    """Symlink tree of the original Grid v3 model incl. its solved weights, so the audit reads it without
    pointing a DYNAMITE Configuration at grid_v3/NGC5139_output."""
    t = load_table()
    row = t[row_i]
    rel = str(row["directory"]).strip().rstrip("/")
    run_dir = HERE / "resolve/orig" / rel.replace("/", "_")
    with _run_lock(run_dir):
        if run_dir.exists():
            shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True, exist_ok=False)
        out = link_library(row, run_dir)
        for p in os.listdir(G3_OUT / "models" / rel):
            os.symlink(G3_OUT / "models" / rel / p, out / "models" / rel / p)
        t1 = t[[row_i]]
        t1.remove_column("grid_v3_row")
        t1.write(out / "all_models.ecsv", format="ascii.ecsv", overwrite=True)
        return write_config(out, run_dir, PACKS["prod"])


def decompose(cfg_path: Path, row_i: int) -> dict:
    """Per-dataset / per-shell kinematic chi2 of the solved weights (Grid v3 audit contractor)."""
    import decomp_test1 as D

    D._G.clear()
    D._init_worker(str(cfg_path), str(SO), 2)
    return D.score_one_model((row_i, False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", required=True, help="orig, a PACKS key, or a build_t3_pack cut<X> selection")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--rows", default=None, help="comma-separated Grid v3 rows (overrides --n selection)")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--nparts", type=int, default=1)
    a = ap.parse_args()
    if os.environ.get("DYNAMITE_PM_FLOAT32") != "1" or os.environ.get("OMP_PROC_BIND", "").lower() != "false":
        sys.exit("set DYNAMITE_PM_FLOAT32=1 and OMP_PROC_BIND=false (Grid v3 stack)")
    if a.variant != "orig" and a.variant not in PACKS:
        PACKS[a.variant] = HERE / a.variant / "pack"  # any build_t3_pack selection (cut*, faint*, nmatch*, rescale)
    if a.variant != "orig" and not (PACKS[a.variant] / "hst_veldist_pm_2dhist.npz").exists():
        sys.exit(f"pack missing: {PACKS[a.variant]} (run build_t3_pack.py first)")
    for p in (str(HERE), str(W / "dynamite_analysis-prod"), str(W / "dynamite-prod")):
        sys.path.insert(0, p)
    import dynamite as dyn

    rows = [int(r) for r in a.rows.split(",")] if a.rows else select_models(a.n)
    rows = rows[a.part :: a.nparts]
    t = load_table()
    res_dir = HERE / "results" / a.variant
    res_dir.mkdir(parents=True, exist_ok=True)
    n_uncertified = 0
    for r in rows:
        key = str(t["directory"][r]).strip().rstrip("/").replace("/", "_")
        f = res_dir / f"{key}.json"
        if f.exists():
            continue
        if a.variant == "orig":
            dec = decompose(link_original(r), 0)
            solved = {}
        else:
            cfg = solve(r, a.variant, dyn)
            solved = json.loads((cfg.parent / "solved.json").read_text())
            if not _is_certified(solved.get("meta", {})):
                n_uncertified += 1
                print(f"[{a.variant}] {key} NOT CERTIFIED ({solved.get('meta', {})}); skipping results JSON", flush=True)
                continue
            dec = decompose(cfg, 0)
        rec = {"row": int(t["grid_v3_row"][r]), "directory": key, "variant": a.variant, "params": {p: float(t[p][r]) for p in PARAMS},
               "grid_v3_kinchi2": float(t["kinchi2"][r]), "grid_v3_chi2": float(t["chi2"][r]),
               "solved": solved, "decomp": dec}
        f.write_text(json.dumps(rec, indent=1, default=float))
        print(f"[{a.variant}] {key} m_bh={rec['params']['m-bh']:.0f} kin={dec['recon_kinchi2']:.2f} "
              f"(grid_v3 {rec['grid_v3_kinchi2']:.2f}) hst={dec['datasets']['hst_pm']['chi2_kin']:.2f}", flush=True)
    if n_uncertified:
        sys.exit(f"[{a.variant}] {n_uncertified} model(s) not certified; results JSON not written")
    print(f"[{a.variant}] part {a.part}/{a.nparts} COMPLETE", flush=True)


if __name__ == "__main__":
    main()
