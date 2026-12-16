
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
