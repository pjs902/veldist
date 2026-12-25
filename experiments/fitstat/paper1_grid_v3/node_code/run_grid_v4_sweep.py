#!/usr/bin/env python3
"""Parallel orbit integration + direct exact-LL convex weight solver driver for Grid v4."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
PY = "/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python"
ONE = str(W / "dr4std/grid_v4_exact/run_one_orblib.py")


def _run_one(cfg_path: str, spec: dict, mode: str, orb_workers: int, solve_threads: int, verify_grad: bool) -> tuple[str, int, float]:
    t0 = time.perf_counter()
    env = os.environ.copy()
    env["PATH"] = f"/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin:{env.get('PATH', '')}"
    env["DYNAMITE_PM_FLOAT32"] = "1"
    env["DYNAMITE_QGRID_LIGHT_ONLY"] = "1"
    env["DYNAMITE_INTEGRATOR"] = "dprkn8"
    env["MKL_ENABLE_INSTRUCTIONS"] = "AVX512_E4"
    env["MKL_THREADING_LAYER"] = "GNU"
    env["GOMP_SPINCOUNT"] = "0"
    env["OMP_WAIT_POLICY"] = "PASSIVE"
    env["OMP_PROC_BIND"] = "false"
    if mode == "integrate":
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "4"
        env["OPENBLAS_NUM_THREADS"] = "1"
    else:
        env["OMP_NUM_THREADS"] = str(solve_threads)
        env["MKL_NUM_THREADS"] = str(min(16, solve_threads))
        env["OPENBLAS_NUM_THREADS"] = "1"

    cmd = [
        PY,
        "-u",
        ONE,
        "--config",
        cfg_path,
        "--spec-json",
        json.dumps(spec),
        "--mode",
        mode,
        "--orblib-workers",
        str(orb_workers),
        "--solve-threads",
        str(solve_threads),
    ]
    if verify_grad:
        cmd.append("--verify-grad")
    proc = subprocess.run(cmd, env=env)
    return str(spec["id"]), int(proc.returncode), time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--spec-file", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--int-workers", type=int, default=5)
    ap.add_argument("--orblib-workers", type=int, default=28)
    ap.add_argument("--solve-workers", type=int, default=3)
    ap.add_argument("--solve-threads", type=int, default=32)
    ap.add_argument("--verify-grad-first", action="store_true")
    args = ap.parse_args()

    specs: list[dict] = json.loads(Path(args.spec_file).read_text())
    t_all = time.perf_counter()
    print(f"=== GRID V4 SWEEP: {len(specs)} models (config={Path(args.config).name}) ===", flush=True)

    # Phase 1: Parallel orbit integration (saturates int_workers * orblib_workers <= 140 cores)
    print(f"\n--- PHASE 1: Orbit integration ({args.int_workers} concurrent x {args.orblib_workers} workers) ---", flush=True)
    with ThreadPoolExecutor(max_workers=args.int_workers) as ex:
        futs = [
            ex.submit(_run_one, args.config, sp, "integrate", args.orblib_workers, args.solve_threads, False)
            for sp in specs
        ]
        for f in as_completed(futs):
            mid, rc, dt = f.result()
            if rc != 0:
                raise RuntimeError(f"Integration FAILED for {mid} (rc={rc}, dt={dt:.1f}s)")

    # Phase 2: Parallel exact-LL convex weight solves
    print(f"\n--- PHASE 2: Direct exact-LL convex solve ({args.solve_workers} concurrent x {args.solve_threads} threads) ---", flush=True)
    if args.verify_grad_first and specs:
        mid, rc, dt = _run_one(args.config, specs[0], "solve", args.orblib_workers, args.solve_threads, True)
        if rc != 0:
            raise RuntimeError(f"Grad-verified solve FAILED for {mid} (rc={rc})")
        rem_specs = specs[1:]
    else:
        rem_specs = specs

    with ThreadPoolExecutor(max_workers=args.solve_workers) as ex:
        futs = [
            ex.submit(_run_one, args.config, sp, "solve", args.orblib_workers, args.solve_threads, False)
            for sp in rem_specs
        ]
        for f in as_completed(futs):
            mid, rc, dt = f.result()
            if rc != 0:
                raise RuntimeError(f"Exact-LL solve FAILED for {mid} (rc={rc}, dt={dt:.1f}s)")

    # Phase 3: Aggregate results
    import yaml
    cfg_raw = yaml.safe_load(Path(args.config).read_text())
    out_root = Path(cfg_raw["io_settings"]["output_directory"]) / "models"
    results = []
    for sp in specs:
        p = out_root / str(sp["id"]) / "exact_ll_result.json"
        results.append(json.loads(p.read_text()))

    best_tot = min(r["total_m2lnL_ext"] for r in results)
    Path(args.out_json).write_text(json.dumps({"config": args.config, "models": results}, indent=2))

    print(f"\n=== SWEEP COMPLETE ({len(results)} models, {time.perf_counter() - t_all:.1f}s) ===", flush=True)
    print(
        f"{'ID':20s} {'M_BH':>6s} {'sM':>5s} {'sr':>5s} {'ml':>5s} {'q':>5s} {'p':>6s} | "
        f"{'dTot':>7s} {'dNLL':>7s} {'c2M':>6s} {'KL':>5s} {'gap':>8s} {'clip0':>5s}"
    )
    for r in sorted(results, key=lambda x: x["total_m2lnL_ext"]):
        sp = r["spec"]
        c0 = sum(r["datasets"][d]["n_clip_eps0"] for d in r["datasets"])
        print(
            f"{r['id']:20s} {sp['m_bh']:6.0f} {sp['mscale_sbh']:5.2f} {sp['rscale_sbh']:5.2f} "
            f"{sp['ml']:5.3f} {sp['q']:5.3f} {sp['p']:6.4f} | "
            f"{r['total_m2lnL_ext'] - best_tot:+7.2f} {r['nll_ext_total'] - min(x['nll_ext_total'] for x in results):+7.2f} "
            f"{r['chi2_mass']:6.1f} {r['kl_penalty']:5.1f} {r['kkt_gap_m2lnL']:8.2e} {c0:5d}"
        )


if __name__ == "__main__":
    main()
