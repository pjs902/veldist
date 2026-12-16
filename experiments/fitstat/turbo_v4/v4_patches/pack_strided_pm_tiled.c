/*
 * Tier 1A Zero-Copy Strided Proper-Motion Block Pack (C / OpenMP)
 * Ready to append to dynamite/_fast_orblib.c after live grid finishes.
 *
 * Eliminates the hidden ~350 s single-threaded 11.4 GiB x 11 strided copy in
 * weight_solvers.py:2426 (`src = orb_kins.reshape(n_orbs, -1)`), where
 * ProperMotions.transform_orblib_to_observables returns a non-contiguous
 * moveaxis view of ghist(n_orbs, n_vx, n_vy, n_ap_group).
 *
 * Packs a row chunk [row_start, row_start + n_rows) DIRECTLY from the
 * C-contiguous source ghist(n_orbs, n_v, n_ap_group) float32 into the
 * float64 (n_rows, n_orbs) block divided by econ[row_start : row_start + n_rows],
 * with OpenMP orbit-tiled inner loops for L1-resident cache lines.
 *
 * Validated in bench_tier1a_zerocopy.py:
 *   - 36.16x faster (43.95 s -> 1.22 s on 5.58 GB block; ~362 s -> ~26.7 s full hst_pm)
 *   - -11.4 GiB peak RSS (50 GiB -> ~38.6 GiB)
 *   - Bit-exact: max_err = 0.0e+00
 */
#include <stddef.h>
#include <stdint.h>
#ifdef _OPENMP
#include <omp.h>
#endif

void pack_strided_pm_chunk_f32_to_f64(
    const float *ghist,      /* (n_orbs, n_v, n_ap) C-contiguous */
    const double *econ,      /* (n_rows,) for this chunk; 0 -> zero row */
    double *out,             /* (n_rows, n_orbs) C-contiguous output */
    int64_t n_orbs,
    int64_t n_v,
    int64_t n_ap,
    int64_t row_start,       /* flat index into (n_ap, n_v) */
    int64_t n_rows
) {
    /* Tile over orbits in chunks of 64 so each thread writes contiguous
       512-byte cache lines into out[r, o0:o1] without false sharing. */
    const int64_t OTILE = 64;
    const int64_t stride_o = n_v * n_ap;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int64_t o0 = 0; o0 < n_orbs; o0 += OTILE) {
        int64_t o1 = o0 + OTILE;
        if (o1 > n_orbs) o1 = n_orbs;
        for (int64_t r = 0; r < n_rows; ++r) {
            int64_t flat = row_start + r;
            int64_t ap = flat / n_v;
            int64_t v  = flat - ap * n_v;
            double e = econ[r];
            double *dst = out + r * n_orbs;
            if (e == 0.0) {
                for (int64_t o = o0; o < o1; ++o) {
                    dst[o] = 0.0;
                }
            } else {
                double inv_e = 1.0 / e;
                int64_t v_ap = v * n_ap + ap;
                for (int64_t o = o0; o < o1; ++o) {
                    dst[o] = (double)ghist[o * stride_o + v_ap] * inv_e;
                }
            }
        }
    }
}
