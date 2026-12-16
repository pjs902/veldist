#!/usr/bin/env python3
"""Microbenchmark of Tier 1A Zero-Copy Strided ProperMotions Pack vs current NumPy moveaxis+reshape copy.

Reproduces the exact hst_pm (set1) aperture-group shape:
  y_raw: (n_orbs=45000, n_v=484, n_ap=128) float32 C-contiguous (~11.1 GiB).
Current weight_solvers.py:
  1. orb_kins = np.moveaxis(y_raw.reshape(45000, 22, 22, 128), -1, 1)  # view
  2. src = orb_kins.reshape(45000, -1)                                  # SILENT 11.1 GiB single-threaded copy!
  3. pack_kin_block_and_nnz_f32(src, r0, m, econ, kin_block)            # 16-thread C pack
Prototype zero-copy C/OpenMP kernel:
  Directly reads y_raw(n_orbs, n_v, n_ap) for rows r in [r0, r0+m) where
  ap = r // n_v, v = r % n_v -> ZERO 11.1 GiB copy, -11.1 GiB peak RSS, bit-exact!
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import time
import numpy as np

C_SRC = r"""
#include <stddef.h>
#include <stdint.h>
#include <omp.h>

void pack_strided_pm_f32(
    const float * __restrict__ y_raw,
    int64_t n_orbs,
    int64_t n_v,
    int64_t n_ap,
    int64_t r0,
    int64_t m,
    const double * __restrict__ inv_econ,
    double * __restrict__ out,
    int64_t * __restrict__ rnnz
) {
    const int64_t stride_orb = n_v * n_ap;
    #pragma omp parallel for schedule(static)
    for (int64_t ri = 0; ri < m; ++ri) {
        const int64_t r = r0 + ri;
        const int64_t ap = r / n_v;
        const int64_t v  = r - ap * n_v;
        const int64_t off = v * n_ap + ap;
        const double inv_e = inv_econ[ri];
        double * __restrict__ dst = out + ri * n_orbs;
        int64_t nnz = 0;
        for (int64_t o = 0; o < n_orbs; ++o) {
            const float val = y_raw[o * stride_orb + off];
            const double d = (double)val * inv_e;
            dst[o] = d;
            if (d != 0.0) ++nnz;
        }
        rnnz[ri] = nnz;
    }
}

/* Even more cache-friendly: tile over orbits (B_o = 64) so each cache line of y_raw[o, v, ap..ap+15]
   serves up to 16 apertures? Wait: rows r in [r0, r0+m) cover ap0..ap1 for ALL v in [0, n_v).
   When m = 2048 (~4 apertures x 484 v-bins), inner loop over (v, ap) is stride-1 across ap!
   Let's benchmark tiled-by-orbit version too! */
void pack_strided_pm_tiled_f32(
    const float * __restrict__ y_raw,
    int64_t n_orbs,
    int64_t n_v,
    int64_t n_ap,
    int64_t r0,
    int64_t m,
    const double * __restrict__ inv_econ,
    double * __restrict__ out,
    int64_t * __restrict__ rnnz
) {
    const int64_t stride_orb = n_v * n_ap;
    const int64_t OB = 512;
    #pragma omp parallel for schedule(static)
    for (int64_t ri = 0; ri < m; ++ri) rnnz[ri] = 0;

    /* Parallelize over orbit blocks: each thread reads a contiguous y_raw[o, v, ap] slice! */
    #pragma omp parallel
    {
        int64_t *local_nnz = (int64_t *)__builtin_alloca((size_t)m * sizeof(int64_t));
        for (int64_t ri = 0; ri < m; ++ri) local_nnz[ri] = 0;

        #pragma omp for schedule(static)
        for (int64_t o0 = 0; o0 < n_orbs; o0 += OB) {
            int64_t o1 = o0 + OB;
            if (o1 > n_orbs) o1 = n_orbs;
            for (int64_t o = o0; o < o1; ++o) {
                const float * __restrict__ y_o = y_raw + o * stride_orb;
                for (int64_t ri = 0; ri < m; ++ri) {
                    const int64_t r = r0 + ri;
                    const int64_t ap = r / n_v;
                    const int64_t v  = r - ap * n_v;
                    const double d = (double)y_o[v * n_ap + ap] * inv_econ[ri];
                    out[ri * n_orbs + o] = d;
                    if (d != 0.0) local_nnz[ri]++;
                }
            }
        }
        #pragma omp critical
        {
            for (int64_t ri = 0; ri < m; ++ri) rnnz[ri] += local_nnz[ri];
        }
    }
}
"""


def main():
    proto = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/turbo-v4-proto"
    c_path = f"{proto}/pack_strided_proto.c"
    so_path = f"{proto}/pack_strided_proto.so"
    with open(c_path, "w") as f:
        f.write(C_SRC)
    subprocess.run(
        ["gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", c_path, "-o", so_path],
        check=True,
    )
    lib = ctypes.CDLL(so_path)
    ctypes.CDLL("libgomp.so.1").omp_set_num_threads(ctypes.c_int(16))

    # Exact hst_pm aperture group: 45,000 orbits x 484 vel bins x 128 apertures (~10.4 GiB float32)
    # Use 1/4 orbit count (11,250) or full 45,000? Let's use 22,500 (5.2 GiB, exact half of real group!) so it runs in ~15s and scales 2x cleanly!
    n_orbs, n_vx, n_vy, n_ap = 22500, 22, 22, 128
    n_v = n_vx * n_vy
    n_rows = n_ap * n_v
    print(f"Allocating y_raw ({n_orbs}, {n_vx}, {n_vy}, {n_ap}) = {n_orbs*n_v*n_ap*4/1e9:.2f} GB float32...", flush=True)
    rng = np.random.default_rng(7)
    y_raw = (rng.random((n_orbs, n_vx, n_vy, n_ap), dtype=np.float32) * (rng.random((n_orbs, n_vx, n_vy, n_ap), dtype=np.float32) < 0.08)).astype(np.float32)
    econ = np.full(n_rows, 0.25, dtype=np.float64)
    inv_econ = 1.0 / econ
    step = 2048
    out_ref = np.empty((step, n_orbs), dtype=np.float64)
    out_zc = np.empty((step, n_orbs), dtype=np.float64)
    rnnz = np.empty(step, dtype=np.int64)

    # 1. Current DYNAMITE v3 path: moveaxis + silent reshape copy + pack
    t0 = time.perf_counter()
    orb_kins = np.moveaxis(y_raw, -1, 1)
    src = orb_kins.reshape(n_orbs, -1)  # THE SILENT 11 GiB COPY!
    t_copy = time.perf_counter() - t0
    t1 = time.perf_counter()
    # Pack all chunks from contiguous src
    import sys
    sys.path.insert(0, "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-turbo")
    from dynamite import _fast_orblib
    ref_chk = None
    for r0 in range(0, n_rows, step):
        m = min(step, n_rows - r0)
        buf = out_ref[:m]
        rn_ref = _fast_orblib.pack_kin_block_and_nnz_f32(src, r0, m, econ[r0:r0+m], buf)
        if r0 == 0:
            ref_chk = buf.copy()
            rn_chk = rn_ref.copy()
    t_pack_v3 = time.perf_counter() - t1
    del src, orb_kins

    # 2. Zero-copy strided C kernel (row-parallel)
    t2 = time.perf_counter()
    for r0 in range(0, n_rows, step):
        m = min(step, n_rows - r0)
        lib.pack_strided_pm_f32(
            y_raw.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_int64(n_orbs), ctypes.c_int64(n_v), ctypes.c_int64(n_ap),
            ctypes.c_int64(r0), ctypes.c_int64(m),
            inv_econ[r0:r0+m].ctypes.data_as(ctypes.c_void_p),
            out_zc[:m].ctypes.data_as(ctypes.c_void_p),
            rnnz[:m].ctypes.data_as(ctypes.c_void_p),
        )
        if r0 == 0:
            max_err1 = float(np.max(np.abs(out_zc[:m] - ref_chk)))
            nnz_ok1 = bool(np.array_equal(rnnz[:m], rn_chk))
    t_zc1 = time.perf_counter() - t2

    # 3. Zero-copy strided C kernel (orbit-tiled)
    t3 = time.perf_counter()
    for r0 in range(0, n_rows, step):
        m = min(step, n_rows - r0)
        lib.pack_strided_pm_tiled_f32(
            y_raw.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_int64(n_orbs), ctypes.c_int64(n_v), ctypes.c_int64(n_ap),
            ctypes.c_int64(r0), ctypes.c_int64(m),
            inv_econ[r0:r0+m].ctypes.data_as(ctypes.c_void_p),
            out_zc[:m].ctypes.data_as(ctypes.c_void_p),
            rnnz[:m].ctypes.data_as(ctypes.c_void_p),
        )
        if r0 == 0:
            max_err2 = float(np.max(np.abs(out_zc[:m] - ref_chk)))
            nnz_ok2 = bool(np.array_equal(rnnz[:m], rn_chk))
    t_zc2 = time.perf_counter() - t3

    tot_v3 = t_copy + t_pack_v3
    # Scale to full 11 groups of 45,000 orbits (factor 2 * 11 = 22)
    print(f"\n=== SINGLE HALF-GROUP (5.6 GB) -> SCALED TO FULL HST_PM (11 groups x 45k orbs) ===", flush=True)
    print(f"1. Current v3 (copy + pack) : copy={t_copy:6.2f}s + pack={t_pack_v3:5.2f}s = {tot_v3:6.2f}s  (~{tot_v3*22:5.1f}s full model)", flush=True)
    print(f"2. Zero-copy row-parallel   : {t_zc1:6.2f}s ({tot_v3/t_zc1:5.2f}x)  (~{t_zc1*22:5.1f}s full model) | max_err={max_err1:.1e} nnz_ok={nnz_ok1}", flush=True)
    print(f"3. Zero-copy orbit-tiled    : {t_zc2:6.2f}s ({tot_v3/t_zc2:5.2f}x)  (~{t_zc2*22:5.1f}s full model) | max_err={max_err2:.1e} nnz_ok={nnz_ok2}", flush=True)


if __name__ == "__main__":
    main()
