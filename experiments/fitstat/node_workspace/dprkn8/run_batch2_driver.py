#!/usr/bin/env python3
"""Batch 2 driver for DPRKN8 validation: full 45k-orbit production libraries (Tests 2d, 2e, 3).

Runs >= 3 seeds (4242, 4243, 4244) x {dop853, dprkn8} in ABBAAB interleaved order
on a chosen model ('012_002' or 'm06' = 'orblib_002_002') at exact production settings:
  dithering=3, sampling=50,000, orbital_periods=200, accuracy=1.0d-5, qgrid_light_only=true.
Uses 28 cores for integration (12 tube + 16 box chunks = exact 1:1 mapping) and 16 MKL
threads for NNLS (~55 GB peak RSS, 1 model at a time), with defer_orblib_compress=True and
keep_uncompressed_orblib=True so NNLS and per-dataset scoring read plain .dat via
libfast_orblib.so with zero .bz2 compress/decompress overhead.

Supports seamless resume:
  - Skips any (seed, integrator) already saved in <model_tag>_summary.json.
  - Reuses any batch2_work/<run_id> whose all_models.ecsv already has all_done=True.
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from astropy.table import Table

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
ROOT = W / "dprkn8_val"
REPO = ROOT / "dynamite-dprkn8"
RES = ROOT / "results_batch2"
GRID = W / "dr4std/grid"
GRID_TABLE = GRID / "NGC5139_output/all_models.ecsv"

MODELS = {
    "012_002": "orblib_012_002/ml02.91/",
    "m06": "orblib_002_002/ml03.04/",
}


class _NoOpGen:
    status = {"stop": False}

    def generate(self, current_models=None):
        return


def _strip_omp_env() -> None:
    """Match BAPE / rerun_top OpenMP/MKL subprocess hygiene."""
    for k in (
        "KMP_INIT_AT_FORK", "KMP_DUPLICATE_LIB_OK", "KMP_BLOCKTIME",
        "GOMP_SPINCOUNT", "KMP_AFFINITY", "OMP_PROC_BIND", "GOMP_CPU_AFFINITY",
    ):
        os.environ.pop(k, None)
    os.environ["OMP_NUM_THREADS"] = "16"
    os.environ["MKL_NUM_THREADS"] = "16"
    os.environ["OPENBLAS_NUM_THREADS"] = "16"


def _parse_chunk_logs(datfil: Path) -> dict:
    """Parse merged orblib.log / orblibbox.log (or per-chunk logs) for nfcn, steps, retries, CPU, and per-shell CPU."""
    out: dict = {
        "tube": {"nfcn": 0, "nstep": 0, "naccpt": 0, "nrejct": 0, "retries": 0, "failed": 0, "cpu_s": 0.0, "chunks": []},
        "box": {"nfcn": 0, "nstep": 0, "naccpt": 0, "nrejct": 0, "retries": 0, "failed": 0, "cpu_s": 0.0, "chunks": []},
        "per_shell_cpu": {"tube": [0.0] * 30, "box": [0.0] * 30},
        "per_shell_count": {"tube": [0] * 30, "box": [0] * 30},
    }
    stats_re = re.compile(
        r"DOP853_STATS calls nfcn nstep naccpt nrejct:\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)"
    )
    cpu_re = re.compile(r"Time spent calculating\s*:\s*([0-9.eE+-]+)\s*seconds")

    for fam, base in (("tube", "orblib"), ("box", "orblibbox")):
        merged = datfil / f"{base}.log"
        if merged.exists():
            logs = [str(merged)]
        else:
            logs = sorted(glob.glob(str(datfil / f"{base}_c*.log")))
        for lp in logs:
            txt = Path(lp).read_text(errors="replace")
            stat_matches = list(stats_re.finditer(txt))
            cpu_matches = list(cpu_re.finditer(txt))
            ret = txt.count("Increasing integrator accuracy")
            fail = txt.count("failed. Energy conserved up to")

            # Parse per-orbit timing to map to energy shell (30 shells x 500 bundles/shell)
            cur_orb = None
            orb_cpu_sum = 0.0
            for line in txt.splitlines():
                if "Starting integrating :" in line:
                    try:
                        cur_orb = int(line.split(":")[-1].strip())
                    except ValueError:
                        cur_orb = None
                elif "Time spent one orbit" in line and cur_orb is not None:
                    try:
                        dt = float(line.split(":")[-1].strip().split()[0])
                        shell = min(max((cur_orb - 1) // 500, 0), 29)
                        out["per_shell_cpu"][fam][shell] += dt
                        out["per_shell_count"][fam][shell] += 1
                        orb_cpu_sum += dt
                    except (ValueError, IndexError):
                        pass

            n_rec = max(len(stat_matches), len(cpu_matches))
            for idx in range(n_rec):
                if idx < len(stat_matches):
                    m = stat_matches[idx]
                    calls, nf, ns, na, nr = [int(m.group(i)) for i in range(1, 6)]
                else:
                    calls = nf = ns = na = nr = 0
                cs = float(cpu_matches[idx].group(1)) if idx < len(cpu_matches) else 0.0
                out[fam]["nfcn"] += nf
                out[fam]["nstep"] += ns
                out[fam]["naccpt"] += na
                out[fam]["nrejct"] += nr
                out[fam]["cpu_s"] += cs
                out[fam]["chunks"].append({
                    "log": f"{Path(lp).name}#{idx + 1}",
                    "calls": calls, "nfcn": nf, "nstep": ns,
                    "naccpt": na, "nrejct": nr, "cpu_s": cs,
                })
            if out[fam]["cpu_s"] == 0.0 and orb_cpu_sum > 0.0:
                out[fam]["cpu_s"] = orb_cpu_sum
            out[fam]["retries"] += ret
            out[fam]["failed"] += fail

    out["tot_nfcn"] = out["tube"]["nfcn"] + out["box"]["nfcn"]
    out["tot_nstep"] = out["tube"]["nstep"] + out["box"]["nstep"]
    out["tot_naccpt"] = out["tube"]["naccpt"] + out["box"]["naccpt"]
    out["tot_nrejct"] = out["tube"]["nrejct"] + out["box"]["nrejct"]
    out["tot_retries"] = out["tube"]["retries"] + out["box"]["retries"]
    out["tot_failed"] = out["tube"]["failed"] + out["box"]["failed"]
    out["tot_cpu_s"] = out["tube"]["cpu_s"] + out["box"]["cpu_s"]
    return out


def _per_dataset_chi2(cfg, model_obj, weights: np.ndarray) -> dict[str, float]:
    """Compute exact per-dataset chi2 breakdown directly on the orbit library."""
    import dynamite as dyn

    ol = model_obj.get_orblib()
    ws = dyn.weight_solvers.NNLS(config=cfg, model=model_obj)
    stars = cfg.system.get_unique_triaxial_visible_component()
    w = np.asarray(weights, dtype=np.float64)
    n_orbs = len(w)

    obs_values = [kins.get_observed_values_and_uncertainties(ws.settings) for kins in stars.kinematic_data]
    gap = int(cfg.settings.weight_solver_settings.get("gram_aperture_group", 128))
    out_ds: dict[str, float] = {}
    idx_ap_start = 0

    for si, kins in enumerate(stars.kinematic_data):
        kname = str(kins.name)
        n_ap = int(kins.n_spatial_bins)
        prj_obs = np.asarray(ws.projected_masses[idx_ap_start : idx_ap_start + n_ap], dtype=np.float64)
        idx_ap_start += n_ap
        obs_full, err_full = obs_values[si]
        is_pm2d = isinstance(kins, dyn.kinematics.ProperMotions)
        ds_chi2 = 0.0

        # si == 0 reads density so ol.n_orbs is initialized cleanly before any skip_density=True read
        if is_pm2d and n_ap > gap and si > 0:
            with getattr(ol, "hold_decompressed", contextlib.nullcontext)():
                for g0 in range(0, n_ap, gap):
                    g1 = min(g0 + gap, n_ap)
                    ol.read_vel_histograms(kin_sets=[si], skip_density=True, dtype=np.float32, ap_group=(g0, g1))
                    ghist = ol.vel_histograms[si]
                    obs_k, err_k, orb_kins = ws._prepare_kinematic_block(
                        kins, ghist, (obs_full[g0:g1], err_full[g0:g1]), prj_obs[g0:g1], ap0=g0
                    )
                    ok_flat = np.asarray(orb_kins, dtype=np.float64).reshape(n_orbs, -1)
                    mod_k = w @ ok_flat
                    res = np.zeros_like(mod_k)
                    np.divide(mod_k - obs_k, err_k, out=res, where=err_k != 0)
                    ds_chi2 += float(np.sum(res**2))
                    ol.vel_histograms[si] = None
                    del orb_kins, ok_flat, ghist
        else:
            ol.read_vel_histograms(kin_sets=[si], skip_density=(si > 0), dtype=np.float32)
            ghist = ol.vel_histograms[si]
            obs_k, err_k, orb_kins = ws._prepare_kinematic_block(
                kins, ghist, (obs_full, err_full), prj_obs, ap0=0
            )
            ok_flat = np.asarray(orb_kins, dtype=np.float64).reshape(n_orbs, -1)
            mod_k = w @ ok_flat
            res = np.zeros_like(mod_k)
            np.divide(mod_k - obs_k, err_k, out=res, where=err_k != 0)
            ds_chi2 += float(np.sum(res**2))
            ol.vel_histograms[si] = None
            del orb_kins, ok_flat, ghist

        out_ds[kname] = ds_chi2
    return out_ds


def _extract_pool_times(pool_timing: dict) -> tuple[float | None, float | None, float | None, float | None]:
    if not isinstance(pool_timing, dict) or not pool_timing.get("models"):
        return None, None, None, None
    models = pool_timing["models"]
    pm0 = models[0] if isinstance(models, list) else next(iter(models.values()))
    int_s = (
        pm0["int_end_s"] - pm0["int_start_s"]
        if "int_end_s" in pm0 and "int_start_s" in pm0
        else None
    )
    merge_s = (
        pm0["merge_end_s"] - pm0["int_end_s"]
        if "merge_end_s" in pm0 and "int_end_s" in pm0
        else None
    )
    nnls_s = (
        pm0["nnls_end_s"] - pm0["nnls_start_s"]
        if "nnls_end_s" in pm0 and "nnls_start_s" in pm0
        else None
    )
    chunk_sum_s = pm0.get("chunk_wall_sum_s")
    return int_s, merge_s, nnls_s, chunk_sum_s


def run_one(model_tag: str, grid_row, seed: int, integrator: str, cores: int) -> dict:
    sys.path.insert(0, str(REPO))
    import dynamite as dyn

    run_id = f"{model_tag}_s{seed}_{integrator}"
    run_dir = ROOT / "batch2_work" / run_id
    out_dyn = run_dir / "NGC5139_output"
    cfg_path = run_dir / "config.yaml"

    # Check if this run already completed PooledModelIterator (e.g. from prior run before scoring fix)
    reused = False
    if (out_dyn / "all_models.ecsv").exists() and cfg_path.exists():
        try:
            tbl_chk = Table.read(out_dyn / "all_models.ecsv")
            if len(tbl_chk) >= 1 and bool(tbl_chk[0]["all_done"]):
                reused = True
        except Exception:
            reused = False

    load_before = os.getloadavg()
    if reused:
        print(f"[{run_id:20s}] Reusing completed PooledModelIterator outputs from {run_dir}", flush=True)
        os.chdir(run_dir)
        c = dyn.config_reader.Configuration(str(cfg_path), reset_logging=True, reset_existing_output=False)
        pt_files = sorted(glob.glob(str(out_dyn / "pool_timings_iter*.json")))
        pool_timing = json.loads(Path(pt_files[-1]).read_text()) if pt_files else {}
        wall_total_s = float(pool_timing.get("total_wall_s", 0.0))
        load_after = os.getloadavg()
    else:
        if run_dir.exists():
            shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True)

        cfg = yaml.safe_load((GRID / "config_turbo_v3.yaml").read_text())
        cfg["io_settings"]["output_directory"] = str(out_dyn) + "/"
        cfg["legacy_settings"]["directory"] = str(REPO / "legacy_fortran")
        cfg["orblib_settings"]["random_seed"] = int(seed)
        cfg["orblib_settings"]["integrator"] = integrator
        cfg["weight_solver_settings"]["admm_polish_gap"] = 1.0e-6
        cfg["multiprocessing_settings"]["total_cores"] = cores
        cfg["multiprocessing_settings"]["orblib_workers"] = cores
        cfg["multiprocessing_settings"]["ncpus"] = 1
        cfg["multiprocessing_settings"]["ncpus_weights"] = 1
        cfg["multiprocessing_settings"]["orblib_mkl_threads"] = 16
        # Defer compression & keep uncompressed .dat so NNLS & scoring read plain .dat via libfast_orblib.so
        cfg["multiprocessing_settings"]["defer_orblib_compress"] = True
        cfg["multiprocessing_settings"]["keep_uncompressed_orblib"] = True
        cfg["multiprocessing_settings"]["qgrid_light_only"] = True

        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))

        t_total0 = time.perf_counter()
        os.chdir(run_dir)
        c = dyn.config_reader.Configuration(str(cfg_path), reset_logging=True, reset_existing_output=False)
        pnames = [p.name for p in c.parspace]
        row = {p: float(grid_row[p]) for p in pnames}
        row.update({
            "which_iter": 0, "orblib_done": False, "weights_done": False, "all_done": False,
            "chi2": np.nan, "kinchi2": np.nan, "kinmapchi2": np.nan, "directory": "", "time_modified": "",
        })
        c.all_models.table.add_row(row)
        c.all_models.save()

        pmi = dyn.model_iterator.PooledModelIterator(config=c, par_generator=_NoOpGen(), do_dummy_run=False)
        pmi.run_iteration()
        wall_total_s = time.perf_counter() - t_total0
        load_after = os.getloadavg()

        pt_files = sorted(glob.glob(str(out_dyn / "pool_timings_iter*.json")))
        pool_timing = json.loads(Path(pt_files[-1]).read_text()) if pt_files else {}

    tbl = Table.read(out_dyn / "all_models.ecsv")
    c.all_models.table = tbl
    r0 = tbl[0]
    chi2_tot = float(r0["chi2"])
    chi2_kin = float(r0["kinchi2"])
    chi2_mass = chi2_tot - chi2_kin
    mod_rel = str(r0["directory"])
    mod_full = out_dyn / "models" / mod_rel
    orblib_dir = mod_full.parent
    datfil = orblib_dir / "datfil"

    log_stats = _parse_chunk_logs(datfil)

    w_src = mod_full / "orbit_weights.ecsv"
    w_tbl = Table.read(w_src)
    w_arr = np.asarray(w_tbl["weights"], dtype=np.float64)
    w_dst_dir = RES / "weights"
    w_dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(w_src, w_dst_dir / f"{run_id}_weights.ecsv")
    nnz = int(np.sum(w_arr > 0))
    neff = float(1.0 / max(np.sum(w_arr**2), 1e-30))
    admm_meta = {
        k: str(v) for k, v in w_tbl.meta.items()
        if "admm" in k.lower() or "kkt" in k.lower() or "chi2" in k.lower()
    }

    t_ds0 = time.perf_counter()
    m_obj = c.all_models.get_model_from_row(0)
    per_ds = _per_dataset_chi2(c, m_obj, w_arr)
    ds_wall = time.perf_counter() - t_ds0
    ds_sum = sum(per_ds.values())

    int_wall_s, merge_wall_s, nnls_wall_s, chunk_wall_sum_s = _extract_pool_times(pool_timing)

    res = {
        "run_id": run_id,
        "model": model_tag,
        "seed": seed,
        "integrator": integrator,
        "reused_precompressed": reused,
        "host": os.uname().nodename,
        "cores": cores,
        "load_before": load_before,
        "load_after": load_after,
        "wall_total_s": round(wall_total_s, 2),
        "int_wall_s": round(int_wall_s, 2) if int_wall_s is not None else None,
        "merge_wall_s": round(merge_wall_s, 2) if merge_wall_s is not None else None,
        "nnls_wall_s": round(nnls_wall_s, 2) if nnls_wall_s is not None else None,
        "chunk_wall_sum_s": round(chunk_wall_sum_s, 2) if chunk_wall_sum_s is not None else None,
        "pool_timing": pool_timing,
        "chi2_tot": chi2_tot,
        "chi2_kin": chi2_kin,
        "chi2_mass": chi2_mass,
        "per_dataset_chi2": per_ds,
        "per_dataset_sum": ds_sum,
        "per_dataset_residual": ds_sum - chi2_kin,
        "score_wall_s": round(ds_wall, 2),
        "nnz": nnz,
        "neff": neff,
        "admm_meta": admm_meta,
        "log_stats": log_stats,
    }
    print(
        f"[{run_id:20s}] int_wall={int_wall_s or 0:6.1f}s nnls={nnls_wall_s or 0:6.1f}s "
        f"cpu={log_stats['tot_cpu_s']:7.1f}s (tube={log_stats['tube']['cpu_s']:6.1f}s box={log_stats['box']['cpu_s']:6.1f}s) | "
        f"nfcn={log_stats['tot_nfcn']:12d} ret={log_stats['tot_retries']:5d} fail={log_stats['tot_failed']} | "
        f"kinchi2={chi2_kin:9.2f} mass={chi2_mass:8.2f} nnz={nnz} (ds_res={ds_sum - chi2_kin:+.2f})",
        flush=True,
    )

    shutil.rmtree(run_dir, ignore_errors=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(MODELS), required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[4242, 4243, 4244])
    ap.add_argument("--cores", type=int, default=28)
    args = ap.parse_args()

    _strip_omp_env()
    RES.mkdir(parents=True, exist_ok=True)
    src = Table.read(GRID_TABLE)
    target_dir = MODELS[args.model]
    idx = np.where(src["directory"] == target_dir)[0]
    assert len(idx) == 1, f"{target_dir} not uniquely found in {GRID_TABLE}"
    grid_row = src[idx[0]]
    print(
        f"=== Batch 2 model={args.model} ({target_dir}, grid kinchi2={float(grid_row['kinchi2']):.2f}) "
        f"seeds={args.seeds} cores={args.cores} host={os.uname().nodename} load={os.getloadavg()} ===",
        flush=True,
    )

    # ABBAAB interleaved schedule to cancel shared-node load drift
    schedule = []
    for k, seed in enumerate(args.seeds):
        pair = ("dop853", "dprkn8") if k % 2 == 0 else ("dprkn8", "dop853")
        for integ in pair:
            schedule.append((seed, integ))

    out_json = RES / f"{args.model}_summary.json"
    runs = []
    if out_json.exists():
        prev = json.loads(out_json.read_text())
        runs = prev.get("runs", [])
    done_keys = {(r["seed"], r["integrator"]) for r in runs}

    for seed, integ in schedule:
        if (seed, integ) in done_keys:
            print(f"[SKIP already saved] {args.model} seed={seed} {integ}", flush=True)
            continue
        r = run_one(args.model, grid_row, seed, integ, args.cores)
        runs.append(r)
        out_json.write_text(json.dumps({
            "model": args.model,
            "grid_dir": target_dir,
            "grid_kinchi2": float(grid_row["kinchi2"]),
            "grid_chi2": float(grid_row["chi2"]),
            "runs": runs,
        }, indent=2))

    dop = [r for r in runs if r["integrator"] == "dop853"]
    rkn = [r for r in runs if r["integrator"] == "dprkn8"]
    dk_dop = np.array([r["chi2_kin"] for r in dop])
    dk_rkn = np.array([r["chi2_kin"] for r in rkn])
    mean_diff = float(np.mean(dk_rkn) - np.mean(dk_dop))
    sd_dop = float(np.std(dk_dop, ddof=1)) if len(dk_dop) > 1 else 0.0
    sd_rkn = float(np.std(dk_rkn, ddof=1)) if len(dk_rkn) > 1 else 0.0
    cpu_dop = float(np.mean([r["log_stats"]["tot_cpu_s"] for r in dop]))
    cpu_rkn = float(np.mean([r["log_stats"]["tot_cpu_s"] for r in rkn]))
    iw_dop = float(np.mean([r["int_wall_s"] for r in dop if r.get("int_wall_s")]))
    iw_rkn = float(np.mean([r["int_wall_s"] for r in rkn if r.get("int_wall_s")]))
    nf_dop = float(np.mean([r["log_stats"]["tot_nfcn"] for r in dop]))
    nf_rkn = float(np.mean([r["log_stats"]["tot_nfcn"] for r in rkn]))
    print(
        f"\n=== SUMMARY {args.model}: DOP853 kinchi2={np.mean(dk_dop):.1f}+/-{sd_dop:.1f} | "
        f"DPRKN8 kinchi2={np.mean(dk_rkn):.1f}+/-{sd_rkn:.1f} | "
        f"mean_Delta={mean_diff:+.1f} | int_wall speedup={iw_dop / max(iw_rkn, 1e-9):.2f}x | "
        f"CPU speedup={cpu_dop / max(cpu_rkn, 1e-9):.2f}x | "
        f"nfcn ratio={nf_dop / max(nf_rkn, 1e-9):.2f}x ===",
        flush=True,
    )
    print(f"BATCH2_{args.model.upper()}_DONE", flush=True)


if __name__ == "__main__":
    main()
