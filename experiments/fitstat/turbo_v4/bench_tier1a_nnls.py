#!/usr/bin/env python3
"""Tier 1A NNLS Prototype Benchmark on real run12_v3_clean m00 (45,000 orbits).

Tests two zero-physics-change, bit-exact float64 optimizations isolated from
live dynamite-turbo:
  A. Baseline v3 (reproducing live PooledModelIterator where env.sh sets
     OMP_NUM_THREADS=1 before _fast_orblib.so loads -> libgomp stays at 1 thread
     while MKL runs on 16 threads).
  B. Fix 1: Call libgomp.omp_set_num_threads(16) after fork so all OpenMP C
     kernels (scatter_add_upper, sparse_ata_upper, gather, count_row_nnz) use
     all 16 threads instead of 1.
  C. Fix 1 + Fix 2: Remove the `A_g.shape[0] >= 512` cliff on `sp_thresh`
     (which bypassed the sparse Gustavson kernel on all 40 400-row intrinsic
     mass shells) and benchmark optimal sp_thresh on real DR4 m00.
"""
from __future__ import annotations

import ctypes
import json
import os
import sys
import time
import numpy as np

W = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"
sys.path.insert(0, f"{W}/dynamite-turbo")


def _set_mkl_threads(n: int) -> None:
    os.environ["MKL_NUM_THREADS"] = str(n)
    os.environ["OMP_NUM_THREADS"] = str(n)
    try:
        import threadpoolctl
        threadpoolctl.threadpool_limits(limits=n, user_api="blas")
    except Exception:
        pass
    try:
        mkl = ctypes.CDLL("libmkl_rt.so")
        mkl.MKL_Set_Num_Threads(ctypes.c_int(n))
    except Exception:
        pass


def _set_gomp_threads(n: int) -> int:
    gomp = ctypes.CDLL("libgomp.so.1")
    gomp.omp_set_num_threads(ctypes.c_int(n))
    return int(gomp.omp_get_max_threads())


def run_one(cfg_path: str, label: str, gomp_threads: int, patch_sp_thresh: int | None, out_dir: str):
    import dynamite as dyn
    from dynamite import weight_solvers as ws_mod
    from dynamite import _fast_orblib

    _set_mkl_threads(16)
    actual_gomp = _set_gomp_threads(gomp_threads)

    # Optionally monkey-patch NormalEquationAccumulator.add sp_thresh logic (pure prototype, untouched repo)
    orig_add = ws_mod.NormalEquationAccumulator.add
    if patch_sp_thresh is not None:
        from scipy.linalg.blas import dsyrk, ssyrk

        def patched_add(self, A_block, b_block, row_nnz=None):
            A_block = np.asarray(A_block, dtype=self.dtype)
            b_block = np.asarray(b_block, dtype=np.float64)
            rows = None
            if self.drop_zero_rows:
                keep = A_block.any(axis=1)
                if not keep.all():
                    rows = np.flatnonzero(keep)
            n_used = A_block.shape[0] if rows is None else rows.size
            self.rows_used += n_used
            prof = self.profiler
            if not self.rhs_only and n_used:
                A_g = ws_mod._select_rows_cols(A_block, rows, self.cols)
                with ws_mod._maybe_phase(prof, f"{self.tag}dsyrk"):
                    n_g = self.G.shape[0]
                    rnnz = row_nnz if (row_nnz is not None and rows is None and self.cols is None) else _fast_orblib.count_row_nnz(A_g)
                    sp_thresh = int(patch_sp_thresh)
                    sp_rows = np.flatnonzero((rnnz > 0) & (rnnz <= sp_thresh)) if sp_thresh > 0 else np.empty(0, dtype=np.intp)
                    dn_rows = np.flatnonzero(rnnz > sp_thresh)
                    c_fast = A_g.flags["C_CONTIGUOUS"]
                    if sp_rows.size > 0:
                        if c_fast:
                            _fast_orblib.sparse_ata_upper_rows_f64(A_g, sp_rows, self.G)
                        else:
                            _fast_orblib.sparse_ata_upper_f64(A_g[sp_rows, :], self.G)
                    if dn_rows.size > 0:
                        if c_fast:
                            nz_c = _fast_orblib.active_cols_rows_f64(A_g, dn_rows)
                            if nz_c.size > 0 and nz_c.size < int(0.60 * n_g):
                                A_sub = _fast_orblib.gather_rows_cols_c_to_c(A_g, dn_rows, nz_c, dtype=np.float64)
                                G_sub = self._get_g_sub(nz_c.size, np.float64)
                                dsyrk(1.0, A_sub.T, beta=0.0, c=G_sub, trans=0, lower=0, overwrite_c=1)
                                _fast_orblib.scatter_add_upper(self.G, G_sub, nz_c)
                                del A_sub
                            elif nz_c.size > 0:
                                if dn_rows.size == A_g.shape[0]:
                                    self.G = dsyrk(1.0, A_g.T, beta=1.0, c=self.G, trans=0, lower=0, overwrite_c=1)
                                else:
                                    A_dn_c = _fast_orblib.gather_rows_c_f64(A_g, dn_rows)
                                    self.G = dsyrk(1.0, A_dn_c.T, beta=1.0, c=self.G, trans=0, lower=0, overwrite_c=1)
                                    del A_dn_c
                        else:
                            A_dn = A_g[dn_rows, :]
                            nz_c = np.flatnonzero(A_dn.any(axis=0))
                            if nz_c.size > 0:
                                self.G = dsyrk(1.0, A_dn.T, beta=1.0, c=self.G, trans=0, lower=0, overwrite_c=1)
            with ws_mod._maybe_phase(prof, f"{self.tag}cross_matvec"):
                self.v += A_block.T @ b_block
                self.b_sq_sum += float(np.dot(b_block, b_block))
                self.b_max = max(self.b_max, float(np.abs(b_block).max(initial=0.0)))

        ws_mod.NormalEquationAccumulator.add = patched_add

    prof_path = os.path.join(out_dir, f"prof_{label}.json")
    os.environ["DYNAMITE_GRAM_PROFILE"] = prof_path
    try:
        c = dyn.config_reader.Configuration(cfg_path, reset_logging=False, reset_existing_output=False)
        m = c.all_models.get_model_from_row(0)
        ol = m.get_orblib()
        ws = m.get_weight_solver()

        t0 = time.perf_counter()
        gp = ws.construct_gram_and_rhs_blockwise(ol)
        t_gram = time.perf_counter() - t0

        t1 = time.perf_counter()
        weights, chi2_tot, chi2_kin, chi2_kinmap = ws.solve(ol)
        t_solve_tot = time.perf_counter() - t1
    finally:
        ws_mod.NormalEquationAccumulator.add = orig_add
        os.environ.pop("DYNAMITE_GRAM_PROFILE", None)

    # Summarize phase timings
    with open(prof_path) as f:
        pd = json.load(f)
    from collections import defaultdict
    by_phase = defaultdict(float)
    for ph in pd["phases"]:
        if "seconds" in ph:
            by_phase[ph["name"]] += ph["seconds"]

    res = {
        "label": label,
        "gomp_threads": actual_gomp,
        "patch_sp_thresh": patch_sp_thresh,
        "gram_s": float(t_gram),
        "solve_full_s": float(t_solve_tot),
        "chi2_tot": float(chi2_tot),
        "chi2_kin": float(chi2_kin),
        "set1_dsyrk_s": float(by_phase["set1/dsyrk"]),
        "intrinsic_dsyrk_s": float(by_phase["intrinsic/dsyrk"]),
        "set0_dsyrk_s": float(by_phase["set0/dsyrk"]),
        "finalize_s": float(by_phase["finalize"]),
        "peak_rss_gib": float(pd["peak_rss_gib"]),
    }
    print(
        f"[{label:22s}] gomp={actual_gomp:2d} | Gram={t_gram:6.2f}s "
        f"(set1={res['set1_dsyrk_s']:5.1f}s, int={res['intrinsic_dsyrk_s']:5.1f}s, fin={res['finalize_s']:4.1f}s) | "
        f"chi2={chi2_tot:.3f} kinchi2={chi2_kin:.3f} | RSS={res['peak_rss_gib']:.1f}G",
        flush=True,
    )
    return res


def main():
    out_dir = f"{W}/turbo-v4-proto/m00_bench"
    # Build config pointing output_directory to our uncompressed isolated m00_bench
    src_cfg = f"{W}/dr4std/inv/turbo_round_test/run12_v3_clean/config.yaml"
    if not os.path.exists(src_cfg):
        import glob
        src_cfg = sorted(glob.glob(f"{W}/dr4std/inv/turbo_round_test/run12_v3_clean/*.yaml"))[0]
    cfg_txt = open(src_cfg).read()
    import re
    cfg_txt = re.sub(
        r"output_directory:.*",
        f"output_directory: {out_dir}/NGC5139_output/",
        cfg_txt,
    )
    bench_cfg = f"{out_dir}/config_bench.yaml"
    with open(bench_cfg, "w") as f:
        f.write(cfg_txt)

    # Note: we time Gram ONLY (skipping double-solve inside solve() by calling solve directly or timing gram+admm once)
    # Actually let's run solve() directly once per config with DYNAMITE_GRAM_PROFILE so Gram + ADMM are both timed cleanly!
    import dynamite as dyn
    from dynamite import weight_solvers as ws_mod
    from dynamite import _fast_orblib

    results = []
    for label, gt, sp in [
        ("t1a_gomp16_sp4000",  16, 4000),
        ("t1a_gomp16_sp6500",  16, 6500),
    ]:
        _set_mkl_threads(16)
        actual_gomp = _set_gomp_threads(gt)
        orig_add = ws_mod.NormalEquationAccumulator.add
        if sp is not None:
            from scipy.linalg.blas import dsyrk
            def patched_add(self, A_block, b_block, row_nnz=None, _sp=sp):
                A_block = np.asarray(A_block, dtype=self.dtype)
                b_block = np.asarray(b_block, dtype=np.float64)
                rows = None
                if self.drop_zero_rows:
                    keep = A_block.any(axis=1)
                    if not keep.all():
                        rows = np.flatnonzero(keep)
                n_used = A_block.shape[0] if rows is None else rows.size
                self.rows_used += n_used
                prof = self.profiler
                if not self.rhs_only and n_used:
                    A_g = ws_mod._select_rows_cols(A_block, rows, self.cols)
                    with ws_mod._maybe_phase(prof, f"{self.tag}dsyrk"):
                        n_g = self.G.shape[0]
                        if not A_g.flags["C_CONTIGUOUS"]:
                            A_g = np.ascontiguousarray(A_g)
                        rnnz = row_nnz if (row_nnz is not None and rows is None and self.cols is None) else _fast_orblib.count_row_nnz(A_g)
                        if rnnz is None:
                            rnnz = np.count_nonzero(A_g, axis=1)
                        sp_rows = np.flatnonzero((rnnz > 0) & (rnnz <= _sp)) if _sp > 0 else np.empty(0, dtype=np.intp)
                        dn_rows = np.flatnonzero(rnnz > _sp)
                        c_fast = A_g.flags["C_CONTIGUOUS"]
                        if sp_rows.size > 0:
                            if c_fast:
                                _fast_orblib.sparse_ata_upper_rows_f64(A_g, sp_rows, self.G)
                            else:
                                _fast_orblib.sparse_ata_upper_f64(A_g[sp_rows, :], self.G)
                        if dn_rows.size > 0:
                            if c_fast:
                                nz_c = _fast_orblib.active_cols_rows_f64(A_g, dn_rows)
                                if nz_c.size > 0 and nz_c.size < int(0.60 * n_g):
                                    A_sub = _fast_orblib.gather_rows_cols_c_to_c(A_g, dn_rows, nz_c, dtype=np.float64)
                                    G_sub = self._get_g_sub(nz_c.size, np.float64)
                                    dsyrk(1.0, A_sub.T, beta=0.0, c=G_sub, trans=0, lower=0, overwrite_c=1)
                                    _fast_orblib.scatter_add_upper(self.G, G_sub, nz_c)
                                    del A_sub
                                elif nz_c.size > 0:
                                    if dn_rows.size == A_g.shape[0]:
                                        self.G = dsyrk(1.0, A_g.T, beta=1.0, c=self.G, trans=0, lower=0, overwrite_c=1)
                                    else:
                                        A_dn_c = _fast_orblib.gather_rows_c_f64(A_g, dn_rows)
                                        self.G = dsyrk(1.0, A_dn_c.T, beta=1.0, c=self.G, trans=0, lower=0, overwrite_c=1)
                                        del A_dn_c
                            else:
                                A_dn = A_g[dn_rows, :]
                                self.G = dsyrk(1.0, A_dn.T, beta=1.0, c=self.G, trans=0, lower=0, overwrite_c=1)
                with ws_mod._maybe_phase(prof, f"{self.tag}cross_matvec"):
                    self.v += A_block.T @ b_block
                    self.b_sq_sum += float(np.dot(b_block, b_block))
                    self.b_max = max(self.b_max, float(np.abs(b_block).max(initial=0.0)))
            ws_mod.NormalEquationAccumulator.add = patched_add

        prof_path = os.path.join(out_dir, f"prof_{label}.json")
        os.environ["DYNAMITE_GRAM_PROFILE"] = prof_path
        try:
            c = dyn.config_reader.Configuration(bench_cfg, reset_logging=False, reset_existing_output=False)
            m = c.all_models.get_model_from_row(0)
            # Clear cached weight files so each benchmark run actually executes Gram + ADMM
            ml_dir = os.path.join(c.settings.io_settings["output_directory"], "models", m.directory)
            if os.path.isdir(ml_dir):
                for fn in os.listdir(ml_dir):
                    if fn.endswith((".ecsv", ".yaml", ".npz", ".pkl", ".dat")):
                        os.remove(os.path.join(ml_dir, fn))
            ol = dyn.orblib.LegacyOrbitLibrary(config=c, mod_dir=m.directory_noml, parset=m.parset)
            ws = dyn.weight_solvers.NNLS(config=c, model=m)
            t0 = time.perf_counter()
            weights, chi2_tot, chi2_kin, chi2_kinmap = ws.solve(ol)
            t_tot = time.perf_counter() - t0
        finally:
            ws_mod.NormalEquationAccumulator.add = orig_add
            os.environ.pop("DYNAMITE_GRAM_PROFILE", None)

        with open(prof_path) as f:
            pd = json.load(f)
        from collections import defaultdict
        by_phase = defaultdict(float)
        for ph in pd["phases"]:
            if "seconds" in ph:
                by_phase[ph["name"]] += ph["seconds"]
        gram_s = float(pd["total_seconds"])
        admm_s = t_tot - gram_s
        r = {
            "label": label, "gomp": actual_gomp, "sp": sp,
            "total_s": t_tot, "gram_s": gram_s, "admm_s": admm_s,
            "set1_dsyrk_s": by_phase["set1/dsyrk"],
            "int_dsyrk_s": by_phase["intrinsic/dsyrk"],
            "set0_dsyrk_s": by_phase["set0/dsyrk"],
            "finalize_s": by_phase["finalize"],
            "chi2_tot": float(chi2_tot), "chi2_kin": float(chi2_kin),
            "rss_gib": float(pd["peak_rss_gib"]),
        }
        results.append(r)
        d_tot = r["chi2_tot"] - results[0]["chi2_tot"]
        d_kin = r["chi2_kin"] - results[0]["chi2_kin"]
        sp_g = results[0]["gram_s"] / r["gram_s"]
        sp_t = results[0]["total_s"] / r["total_s"]
        print(
            f"[{label:20s}] total={t_tot:6.1f}s ({sp_t:.2f}x) | Gram={gram_s:6.1f}s ({sp_g:.2f}x: "
            f"set1={r['set1_dsyrk_s']:5.1f}s, int={r['int_dsyrk_s']:5.1f}s, fin={r['finalize_s']:4.1f}s) | "
            f"ADMM={admm_s:5.1f}s | d_chi2={d_tot:+.6f} d_kin={d_kin:+.6f}",
            flush=True,
        )

    with open(os.path.join(out_dir, "tier1a_results.json"), "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
