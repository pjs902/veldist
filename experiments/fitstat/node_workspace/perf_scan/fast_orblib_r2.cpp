// Round 2 Hill-Climb Engine:
//   - AoSoA Layout D (ix-inner [cx,cy,cz,0], 32 AVX-512 512-bit FMAs, dual accumulators)
//   - Layout D_pf (Layout D + software prefetch of next lane's 4 radial slices)
//   - Layout D_r (ir-inner [cx,cy,cz,0], 32 AVX-512 512-bit FMAs + prefetch)
//   - Vectorized 8-sample AVX-512 Horner dense-output emitter
//   - 3 Full 8-Lane AVX-512 SIMT Integrators (zero accuracy loss, work-precision shootout):
//       * DPRKN6  (5 new evals/step, FSAL, built-in FREE O(h^6) dense output)
//       * DPRKN8  (8 new evals/step, FSAL, FREE76 & Dense76)
//       * DPRKN12 (17 evals/step, 12(10)17M, quintic C^2 Hermite dense output)
//   - Compiles cleanly under both g++ 11.5 (-march=x86-64-v4) and Intel icpx (-march=znver4).

#include <immintrin.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <vector>

#include "rkn_tableaus_gen.hpp"

namespace {

constexpr int NR = 320, NT = 56, NP = 32;
constexpr int NR2 = NR + 2, NT2 = NT + 2, NP2 = NP + 2;

using TpAccelFn = void (*)(const double*, const double*, const double*,
                           double*, double*, double*);

struct PotentialDataR2 {
    // Layout 0 (C): ix-inner component-grouped (Round 1A winner: 82 ns)
    std::vector<double> c_C;
    // Layout 1/2 (D / D_pf): ix-inner AoSoA [cx, cy, cz, 0] (32-byte aligned per node!)
    //   c_D[(((ir * NT2) + ie) * NP2 + ix) * 4 + comp]
    std::vector<double> c_D;
    // Layout 3 (D_r): ir-inner AoSoA [cx, cy, cz, 0]
    //   c_Dr[(((ix * NT2) + ie) * NR2 + ir) * 4 + comp]
    std::vector<double> c_Dr;

    double inv_lnrstep = 0.0, lnrminp = 0.0;
    double inv_etastep = 0.0, inv_xistep = 0.0;
    double rmin2 = 0.0, rmax2 = 0.0, rc3 = 0.0;
    double core_ax = 0.0, core_ay = 0.0, core_az = 0.0;
    int use_harmonic_core = 0;
    double gm_bh = 0.0, soft2 = 0.0;
    int dm_type = 0;
    double nfw_pref = 0.0, inv_rc = 0.0;
    TpAccelFn tp_accel_cb = nullptr;
};

static PotentialDataR2 g_pot;

// Native AVX-512F < 1 ULP double-precision log & exp
static inline __m512d v_log_pd(__m512d x) noexcept {
    __m512d k = _mm512_getexp_pd(x);
    __m512d m = _mm512_getmant_pd(x, _MM_MANT_NORM_1_2, _MM_MANT_SIGN_zero);
    const __m512d sqrt2 = _mm512_set1_pd(1.41421356237309504880);
    const __m512d half  = _mm512_set1_pd(0.5);
    const __m512d one   = _mm512_set1_pd(1.0);
    __mmask8 gt = _mm512_cmp_pd_mask(m, sqrt2, _CMP_GT_OQ);
    m = _mm512_mask_mul_pd(m, gt, m, half);
    k = _mm512_mask_add_pd(k, gt, k, one);

    __m512d f = _mm512_div_pd(_mm512_sub_pd(m, one), _mm512_add_pd(m, one));
    __m512d s = _mm512_mul_pd(f, f);

    __m512d p = _mm512_set1_pd(1.0 / 19.0);
    p = _mm512_fmadd_pd(s, p, _mm512_set1_pd(1.0 / 17.0));
    p = _mm512_fmadd_pd(s, p, _mm512_set1_pd(1.0 / 15.0));
    p = _mm512_fmadd_pd(s, p, _mm512_set1_pd(1.0 / 13.0));
    p = _mm512_fmadd_pd(s, p, _mm512_set1_pd(1.0 / 11.0));
    p = _mm512_fmadd_pd(s, p, _mm512_set1_pd(1.0 / 9.0));
    p = _mm512_fmadd_pd(s, p, _mm512_set1_pd(1.0 / 7.0));
    p = _mm512_fmadd_pd(s, p, _mm512_set1_pd(1.0 / 5.0));
    p = _mm512_fmadd_pd(s, p, _mm512_set1_pd(1.0 / 3.0));

    __m512d f2 = _mm512_add_pd(f, f);
    __m512d log_m = _mm512_fmadd_pd(_mm512_mul_pd(f2, s), p, f2);
    const __m512d ln2_hi = _mm512_set1_pd(0.69314718055994528623);
    const __m512d ln2_lo = _mm512_set1_pd(2.3190468138462995584e-17);
    return _mm512_fmadd_pd(k, ln2_hi, _mm512_fmadd_pd(k, ln2_lo, log_m));
}

static inline __m512d v_exp_pd(__m512d x) noexcept {
    x = _mm512_max_pd(_mm512_set1_pd(-700.0), _mm512_min_pd(_mm512_set1_pd(700.0), x));
    const __m512d inv_ln2 = _mm512_set1_pd(1.44269504088896340736);
    const __m512d ln2_hi  = _mm512_set1_pd(0.69314718055994528623);
    const __m512d ln2_lo  = _mm512_set1_pd(2.3190468138462995584e-17);
    __m512d k = _mm512_roundscale_pd(_mm512_mul_pd(x, inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512d r = _mm512_fnmadd_pd(k, ln2_hi, x);
    r = _mm512_fnmadd_pd(k, ln2_lo, r);
    __m512d p = _mm512_set1_pd(1.0 / 6227020800.0);
    p = _mm512_fmadd_pd(r, p, _mm512_set1_pd(1.0 / 479001600.0));
    p = _mm512_fmadd_pd(r, p, _mm512_set1_pd(1.0 / 39916800.0));
    p = _mm512_fmadd_pd(r, p, _mm512_set1_pd(1.0 / 3628800.0));
    p = _mm512_fmadd_pd(r, p, _mm512_set1_pd(1.0 / 362880.0));
    p = _mm512_fmadd_pd(r, p, _mm512_set1_pd(1.0 / 40320.0));
    p = _mm512_fmadd_pd(r, p, _mm512_set1_pd(1.0 / 5040.0));
    p = _mm512_fmadd_pd(r, p, _mm512_set1_pd(1.0 / 720.0));
    p = _mm512_fmadd_pd(r, p, _mm512_set1_pd(1.0 / 120.0));
    p = _mm512_fmadd_pd(r, p, _mm512_set1_pd(1.0 / 24.0));
    p = _mm512_fmadd_pd(r, p, _mm512_set1_pd(1.0 / 6.0));
    p = _mm512_fmadd_pd(r, p, _mm512_set1_pd(0.5));
    p = _mm512_fmadd_pd(r, p, _mm512_set1_pd(1.0));
    p = _mm512_fmadd_pd(r, p, _mm512_set1_pd(1.0));
    return _mm512_scalef_pd(p, k);
}

static inline double scalar_fast_log(double x) noexcept {
    __m128d vx = _mm_set_sd(x);
    double md = _mm_cvtsd_f64(_mm_getmant_sd(vx, vx, _MM_MANT_NORM_1_2, _MM_MANT_SIGN_zero));
    double kd = _mm_cvtsd_f64(_mm_getexp_sd(vx, vx));
    if (md > 1.41421356237309504880) { md *= 0.5; kd += 1.0; }
    double f = (md - 1.0) / (md + 1.0);
    double s = f * f;
    double p = 1.0 / 19.0;
    p = std::fma(s, p, 1.0 / 17.0);
    p = std::fma(s, p, 1.0 / 15.0);
    p = std::fma(s, p, 1.0 / 13.0);
    p = std::fma(s, p, 1.0 / 11.0);
    p = std::fma(s, p, 1.0 / 9.0);
    p = std::fma(s, p, 1.0 / 7.0);
    p = std::fma(s, p, 1.0 / 5.0);
    p = std::fma(s, p, 1.0 / 3.0);
    double log_m = std::fma(2.0 * f * s, p, 2.0 * f);
    return std::fma(kd, 0.69314718055994528623, std::fma(kd, 2.3190468138462995584e-17, log_m));
}

static inline double hsum256(__m256d v) noexcept {
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d s  = _mm_add_pd(lo, hi);
    return _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)));
}

// ============================================================================
// Tricubic B-Spline Contractions: Layout C vs AoSoA Layout D / D_pf / D_r
// ============================================================================
static inline void contract_C(int ir, int ie, int ix,
                              const double wr[4], const double we[4], const double wx[4],
                              double& sx, double& sy, double& sz) noexcept {
    const double* __restrict__ c = g_pot.c_C.data();
    __m256d accx = _mm256_setzero_pd(), accy = _mm256_setzero_pd(), accz = _mm256_setzero_pd();
    const int base_ix = ix - 1;
    for (int kr = 0; kr < 4; ++kr) {
        const double wrk = wr[kr];
        const int off_r = (ir - 1 + kr) * NT2;
        for (int je = 0; je < 4; ++je) {
            const __m256d w = _mm256_set1_pd(wrk * we[je]);
            const double* p = c + (off_r + (ie - 1 + je)) * (3 * NP2) + base_ix;
            accx = _mm256_fmadd_pd(w, _mm256_loadu_pd(p), accx);
            accy = _mm256_fmadd_pd(w, _mm256_loadu_pd(p + NP2), accy);
            accz = _mm256_fmadd_pd(w, _mm256_loadu_pd(p + 2 * NP2), accz);
        }
    }
    const __m256d wxv = _mm256_loadu_pd(wx);
    sx = hsum256(_mm256_mul_pd(wxv, accx));
    sy = hsum256(_mm256_mul_pd(wxv, accy));
    sz = hsum256(_mm256_mul_pd(wxv, accz));
}

// AoSoA Layout D: 32 AVX-512 512-bit FMAs with DUAL accumulators (halves FMA latency chain!)
// Zero horizontal reductions across components (cx, cy, cz)!
static inline void contract_D(int ir, int ie, int ix,
                              const double wr[4], const double we[4], const double wx[4],
                              double& sx, double& sy, double& sz) noexcept {
    const double* __restrict__ c = g_pot.c_D.data();
    __m512d a01_0 = _mm512_setzero_pd(), a01_1 = _mm512_setzero_pd();
    __m512d a23_0 = _mm512_setzero_pd(), a23_1 = _mm512_setzero_pd();
    constexpr int ROW = NP2 * 4;
    constexpr int SLICE = NT2 * ROW;
    const double* p_base = c + ((ir - 1) * NT2 + (ie - 1)) * ROW + (ix - 1) * 4;
    const double we0 = we[0], we1 = we[1], we2 = we[2], we3 = we[3];

    for (int kr = 0; kr < 4; ++kr) {
        const double wrk = wr[kr];
        const double* p = p_base + kr * SLICE;
        const __m512d w0 = _mm512_set1_pd(wrk * we0);
        const __m512d w1 = _mm512_set1_pd(wrk * we1);
        const __m512d w2 = _mm512_set1_pd(wrk * we2);
        const __m512d w3 = _mm512_set1_pd(wrk * we3);

        a01_0 = _mm512_fmadd_pd(w0, _mm512_loadu_pd(p),             a01_0);
        a23_0 = _mm512_fmadd_pd(w0, _mm512_loadu_pd(p + 8),         a23_0);
        a01_1 = _mm512_fmadd_pd(w1, _mm512_loadu_pd(p + ROW),       a01_1);
        a23_1 = _mm512_fmadd_pd(w1, _mm512_loadu_pd(p + ROW + 8),   a23_1);
        a01_0 = _mm512_fmadd_pd(w2, _mm512_loadu_pd(p + 2*ROW),     a01_0);
        a23_0 = _mm512_fmadd_pd(w2, _mm512_loadu_pd(p + 2*ROW + 8), a23_0);
        a01_1 = _mm512_fmadd_pd(w3, _mm512_loadu_pd(p + 3*ROW),     a01_1);
        a23_1 = _mm512_fmadd_pd(w3, _mm512_loadu_pd(p + 3*ROW + 8), a23_1);
    }

    const __m512d acc01 = _mm512_add_pd(a01_0, a01_1);
    const __m512d acc23 = _mm512_add_pd(a23_0, a23_1);
    const __m512d wx01 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_set1_pd(wx[0])), _mm256_set1_pd(wx[1]), 1);
    const __m512d wx23 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_set1_pd(wx[2])), _mm256_set1_pd(wx[3]), 1);
    const __m512d comb = _mm512_fmadd_pd(acc23, wx23, _mm512_mul_pd(acc01, wx01));
    const __m256d sum4 = _mm256_add_pd(_mm512_castpd512_pd256(comb), _mm512_extractf64x4_pd(comb, 1));
    alignas(32) double out[4];
    _mm256_store_pd(out, sum4);
    sx = out[0]; sy = out[1]; sz = out[2];
}

// AoSoA Layout D_r: ir-inner [cx, cy, cz, 0], 32 AVX-512 FMAs + dual accumulators
static inline void contract_Dr(int ir, int ie, int ix,
                               const double wr[4], const double we[4], const double wx[4],
                               double& sx, double& sy, double& sz) noexcept {
    const double* __restrict__ c = g_pot.c_Dr.data();
    __m512d a01_0 = _mm512_setzero_pd(), a01_1 = _mm512_setzero_pd();
    __m512d a23_0 = _mm512_setzero_pd(), a23_1 = _mm512_setzero_pd();
    constexpr int ROW = NR2 * 4;
    constexpr int SLICE = NT2 * ROW;
    const double* p_base = c + ((ix - 1) * NT2 + (ie - 1)) * ROW + (ir - 1) * 4;
    const double we0 = we[0], we1 = we[1], we2 = we[2], we3 = we[3];

    for (int kx = 0; kx < 4; ++kx) {
        const double wxk = wx[kx];
        const double* p = p_base + kx * SLICE;
        const __m512d w0 = _mm512_set1_pd(wxk * we0);
        const __m512d w1 = _mm512_set1_pd(wxk * we1);
        const __m512d w2 = _mm512_set1_pd(wxk * we2);
        const __m512d w3 = _mm512_set1_pd(wxk * we3);

        a01_0 = _mm512_fmadd_pd(w0, _mm512_loadu_pd(p),             a01_0);
        a23_0 = _mm512_fmadd_pd(w0, _mm512_loadu_pd(p + 8),         a23_0);
        a01_1 = _mm512_fmadd_pd(w1, _mm512_loadu_pd(p + ROW),       a01_1);
        a23_1 = _mm512_fmadd_pd(w1, _mm512_loadu_pd(p + ROW + 8),   a23_1);
        a01_0 = _mm512_fmadd_pd(w2, _mm512_loadu_pd(p + 2*ROW),     a01_0);
        a23_0 = _mm512_fmadd_pd(w2, _mm512_loadu_pd(p + 2*ROW + 8), a23_0);
        a01_1 = _mm512_fmadd_pd(w3, _mm512_loadu_pd(p + 3*ROW),     a01_1);
        a23_1 = _mm512_fmadd_pd(w3, _mm512_loadu_pd(p + 3*ROW + 8), a23_1);
    }

    const __m512d acc01 = _mm512_add_pd(a01_0, a01_1);
    const __m512d acc23 = _mm512_add_pd(a23_0, a23_1);
    const __m512d wr01 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_set1_pd(wr[0])), _mm256_set1_pd(wr[1]), 1);
    const __m512d wr23 = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_set1_pd(wr[2])), _mm256_set1_pd(wr[3]), 1);
    const __m512d comb = _mm512_fmadd_pd(acc23, wr23, _mm512_mul_pd(acc01, wr01));
    const __m256d sum4 = _mm256_add_pd(_mm512_castpd512_pd256(comb), _mm512_extractf64x4_pd(comb, 1));
    alignas(32) double out[4];
    _mm256_store_pd(out, sum4);
    sx = out[0]; sy = out[1]; sz = out[2];
}

static inline void prefetch_D(int ir, int ie, int ix) noexcept {
    constexpr int ROW = NP2 * 4;
    constexpr int SLICE = NT2 * ROW;
    const char* p = reinterpret_cast<const char*>(g_pot.c_D.data() + ((ir - 1) * NT2 + (ie - 1)) * ROW + (ix - 1) * 4);
    for (int kr = 0; kr < 4; ++kr) {
        const char* s = p + kr * SLICE * sizeof(double);
        _mm_prefetch(s, _MM_HINT_T0);
        _mm_prefetch(s + 64, _MM_HINT_T0);
        _mm_prefetch(s + 2 * ROW * sizeof(double), _MM_HINT_T0);
        _mm_prefetch(s + 2 * ROW * sizeof(double) + 64, _MM_HINT_T0);
    }
}

static inline void prefetch_Dr(int ir, int ie, int ix) noexcept {
    constexpr int ROW = NR2 * 4;
    constexpr int SLICE = NT2 * ROW;
    const char* p = reinterpret_cast<const char*>(g_pot.c_Dr.data() + ((ix - 1) * NT2 + (ie - 1)) * ROW + (ir - 1) * 4);
    for (int kx = 0; kx < 4; ++kx) {
        const char* s = p + kx * SLICE * sizeof(double);
        _mm_prefetch(s, _MM_HINT_T0);
        _mm_prefetch(s + 64, _MM_HINT_T0);
        _mm_prefetch(s + 2 * ROW * sizeof(double), _MM_HINT_T0);
        _mm_prefetch(s + 2 * ROW * sizeof(double) + 64, _MM_HINT_T0);
    }
}

template <int Layout>
static inline void ip_accel_scalar(double x, double y, double z,
                                   double& vx, double& vy, double& vz) noexcept {
    const double r2 = x * x + y * y + z * z;
    if (__builtin_expect(r2 > g_pot.rmin2 && r2 < g_pot.rmax2, 1)) {
        const double ax = std::abs(x), ay = std::abs(y), az = std::abs(z);
        const double rho = std::sqrt(x * x + y * y);
        const double rval = std::sqrt(r2);
        const double eta = az / (az + rho);
        const double xi = (ax + ay > 0.0) ? (ay / (ax + ay)) : 0.0;
        const double u_r = (0.5 * scalar_fast_log(r2) - g_pot.lnrminp) * g_pot.inv_lnrstep;
        const double u_e = eta * g_pot.inv_etastep;
        const double u_x = xi * g_pot.inv_xistep;
        int ir = std::clamp(static_cast<int>(u_r) + 1, 1, NR - 1);
        int ie = std::clamp(static_cast<int>(u_e) + 1, 1, NT - 1);
        int ix = std::clamp(static_cast<int>(u_x) + 1, 1, NP - 1);
        const double rf = u_r - (ir - 1), omr = 1.0 - rf;
        const double ef = u_e - (ie - 1), ome = 1.0 - ef;
        const double xf = u_x - (ix - 1), omx = 1.0 - xf;
        constexpr double inv6 = 1.0 / 6.0;
        alignas(32) double wr[4] = {(omr*omr*omr)*inv6, ((3*rf-6)*rf*rf+4)*inv6, (((-3*rf+3)*rf+3)*rf+1)*inv6, (rf*rf*rf)*inv6};
        alignas(32) double we[4] = {(ome*ome*ome)*inv6, ((3*ef-6)*ef*ef+4)*inv6, (((-3*ef+3)*ef+3)*ef+1)*inv6, (ef*ef*ef)*inv6};
        alignas(32) double wx[4] = {(omx*omx*omx)*inv6, ((3*xf-6)*xf*xf+4)*inv6, (((-3*xf+3)*xf+3)*xf+1)*inv6, (xf*xf*xf)*inv6};
        double sx, sy, sz;
        if constexpr (Layout == 0) contract_C(ir, ie, ix, wr, we, wx, sx, sy, sz);
        else if constexpr (Layout == 3) contract_Dr(ir, ie, ix, wr, we, wx, sx, sy, sz);
        else contract_D(ir, ie, ix, wr, we, wx, sx, sy, sz);
        const double inv_sc = -1.0 / (g_pot.rc3 + r2 * rval);
        vx = x * sx * inv_sc; vy = y * sy * inv_sc; vz = z * sz * inv_sc;
    } else if (r2 <= g_pot.rmin2 && g_pot.use_harmonic_core) {
        vx = -g_pot.core_ax * x; vy = -g_pot.core_ay * y; vz = -g_pot.core_az * z;
    } else {
        g_pot.tp_accel_cb(&x, &y, &z, &vx, &vy, &vz);
    }
    if (g_pot.gm_bh > 0.0) {
        const double d = r2 + g_pot.soft2;
        const double t = -g_pot.gm_bh / (d * std::sqrt(d));
        vx += x * t; vy += y * t; vz += z * t;
    }
}

template <int Layout>
static inline void ip_accel_vec8(__m512d x, __m512d y, __m512d z,
                                 __m512d& vx, __m512d& vy, __m512d& vz) noexcept {
    const __m512d rho2 = _mm512_fmadd_pd(x, x, _mm512_mul_pd(y, y));
    const __m512d r2   = _mm512_fmadd_pd(z, z, rho2);
    const __m512d rmin2_v = _mm512_set1_pd(g_pot.rmin2);
    const __m512d rmax2_v = _mm512_set1_pd(g_pot.rmax2);
    const __mmask8 in_grid = _mm512_cmp_pd_mask(r2, rmin2_v, _CMP_GT_OQ)
                           & _mm512_cmp_pd_mask(r2, rmax2_v, _CMP_LT_OQ);

    const __m512d safe_r2 = _mm512_mask_mov_pd(rmin2_v, in_grid, r2);
    const __m512d ax = _mm512_abs_pd(x), ay = _mm512_abs_pd(y), az = _mm512_abs_pd(z);
    const __m512d rho = _mm512_sqrt_pd(rho2), rval = _mm512_sqrt_pd(safe_r2);

    const __m512d zero = _mm512_setzero_pd(), one = _mm512_set1_pd(1.0);
    const __m512d eta  = _mm512_div_pd(az, _mm512_add_pd(az, rho));
    const __m512d axay = _mm512_add_pd(ax, ay);
    const __m512d xi   = _mm512_mask_div_pd(zero, _mm512_cmp_pd_mask(axay, zero, _CMP_GT_OQ), ay, axay);

    const __m512d lnr = _mm512_mul_pd(_mm512_set1_pd(0.5), v_log_pd(safe_r2));
    const __m512d u_r = _mm512_mul_pd(_mm512_sub_pd(lnr, _mm512_set1_pd(g_pot.lnrminp)), _mm512_set1_pd(g_pot.inv_lnrstep));
    const __m512d u_e = _mm512_mul_pd(eta, _mm512_set1_pd(g_pot.inv_etastep));
    const __m512d u_x = _mm512_mul_pd(xi,  _mm512_set1_pd(g_pot.inv_xistep));

    const __m512d u_r_fl = _mm512_min_pd(_mm512_max_pd(_mm512_roundscale_pd(u_r, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC), zero), _mm512_set1_pd(NR - 2));
    const __m512d u_e_fl = _mm512_min_pd(_mm512_max_pd(_mm512_roundscale_pd(u_e, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC), zero), _mm512_set1_pd(NT - 2));
    const __m512d u_x_fl = _mm512_min_pd(_mm512_max_pd(_mm512_roundscale_pd(u_x, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC), zero), _mm512_set1_pd(NP - 2));

    const __m512d rf = _mm512_sub_pd(u_r, u_r_fl), omr = _mm512_sub_pd(one, rf);
    const __m512d ef = _mm512_sub_pd(u_e, u_e_fl), ome = _mm512_sub_pd(one, ef);
    const __m512d xf = _mm512_sub_pd(u_x, u_x_fl), omx = _mm512_sub_pd(one, xf);

    const __m512d inv6 = _mm512_set1_pd(1.0 / 6.0);
    const __m512d c3 = _mm512_set1_pd(3.0), cm3 = _mm512_set1_pd(-3.0), c4 = _mm512_set1_pd(4.0), cm6 = _mm512_set1_pd(-6.0);
    auto bw = [&](__m512d t, __m512d omt, __m512d& w0, __m512d& w1, __m512d& w2, __m512d& w3) {
        __m512d t2 = _mm512_mul_pd(t, t);
        w0 = _mm512_mul_pd(_mm512_mul_pd(_mm512_mul_pd(omt, omt), omt), inv6);
        w1 = _mm512_mul_pd(_mm512_fmadd_pd(_mm512_fmadd_pd(c3, t, cm6), t2, c4), inv6);
        w2 = _mm512_mul_pd(_mm512_fmadd_pd(_mm512_fmadd_pd(_mm512_fmadd_pd(cm3, t, c3), t, c3), t, one), inv6);
        w3 = _mm512_mul_pd(_mm512_mul_pd(t2, t), inv6);
    };
    __m512d wr0, wr1, wr2, wr3, we0, we1, we2, we3, wx0, wx1, wx2, wx3;
    bw(rf, omr, wr0, wr1, wr2, wr3);
    bw(ef, ome, we0, we1, we2, we3);
    bw(xf, omx, wx0, wx1, wx2, wx3);

    alignas(64) int32_t ir_a[8], ie_a[8], ix_a[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(ir_a), _mm256_add_epi32(_mm512_cvttpd_epi32(u_r_fl), _mm256_set1_epi32(1)));
    _mm256_store_si256(reinterpret_cast<__m256i*>(ie_a), _mm256_add_epi32(_mm512_cvttpd_epi32(u_e_fl), _mm256_set1_epi32(1)));
    _mm256_store_si256(reinterpret_cast<__m256i*>(ix_a), _mm256_add_epi32(_mm512_cvttpd_epi32(u_x_fl), _mm256_set1_epi32(1)));

    alignas(64) double wr_a[4][8], we_a[4][8], wx_a[4][8];
    _mm512_store_pd(wr_a[0], wr0); _mm512_store_pd(wr_a[1], wr1); _mm512_store_pd(wr_a[2], wr2); _mm512_store_pd(wr_a[3], wr3);
    _mm512_store_pd(we_a[0], we0); _mm512_store_pd(we_a[1], we1); _mm512_store_pd(we_a[2], we2); _mm512_store_pd(we_a[3], we3);
    _mm512_store_pd(wx_a[0], wx0); _mm512_store_pd(wx_a[1], wx1); _mm512_store_pd(wx_a[2], wx2); _mm512_store_pd(wx_a[3], wx3);

    if constexpr (Layout == 2) {
        if (in_grid & 1) prefetch_D(ir_a[0], ie_a[0], ix_a[0]);
    } else if constexpr (Layout == 3) {
        if (in_grid & 1) prefetch_Dr(ir_a[0], ie_a[0], ix_a[0]);
    }

    alignas(64) double sx_a[8], sy_a[8], sz_a[8];
    for (int m = 0; m < 8; ++m) {
        if constexpr (Layout == 2) {
            if (m + 1 < 8 && ((in_grid >> (m + 1)) & 1)) prefetch_D(ir_a[m + 1], ie_a[m + 1], ix_a[m + 1]);
        } else if constexpr (Layout == 3) {
            if (m + 1 < 8 && ((in_grid >> (m + 1)) & 1)) prefetch_Dr(ir_a[m + 1], ie_a[m + 1], ix_a[m + 1]);
        }
        if ((in_grid >> m) & 1) {
            alignas(32) double wrm[4] = {wr_a[0][m], wr_a[1][m], wr_a[2][m], wr_a[3][m]};
            alignas(32) double wem[4] = {we_a[0][m], we_a[1][m], we_a[2][m], we_a[3][m]};
            alignas(32) double wxm[4] = {wx_a[0][m], wx_a[1][m], wx_a[2][m], wx_a[3][m]};
            if constexpr (Layout == 0) contract_C(ir_a[m], ie_a[m], ix_a[m], wrm, wem, wxm, sx_a[m], sy_a[m], sz_a[m]);
            else if constexpr (Layout == 3) contract_Dr(ir_a[m], ie_a[m], ix_a[m], wrm, wem, wxm, sx_a[m], sy_a[m], sz_a[m]);
            else contract_D(ir_a[m], ie_a[m], ix_a[m], wrm, wem, wxm, sx_a[m], sy_a[m], sz_a[m]);
        } else {
            sx_a[m] = sy_a[m] = sz_a[m] = 0.0;
        }
    }

    const __m512d inv_sc = _mm512_div_pd(_mm512_set1_pd(-1.0), _mm512_fmadd_pd(safe_r2, rval, _mm512_set1_pd(g_pot.rc3)));
    vx = _mm512_mul_pd(_mm512_mul_pd(x, _mm512_load_pd(sx_a)), inv_sc);
    vy = _mm512_mul_pd(_mm512_mul_pd(y, _mm512_load_pd(sy_a)), inv_sc);
    vz = _mm512_mul_pd(_mm512_mul_pd(z, _mm512_load_pd(sz_a)), inv_sc);

    if (__builtin_expect(in_grid != 0xFF, 0)) {
        alignas(64) double xa[8], ya[8], za[8], vxa[8], vya[8], vza[8], r2a[8];
        _mm512_store_pd(xa, x); _mm512_store_pd(ya, y); _mm512_store_pd(za, z);
        _mm512_store_pd(vxa, vx); _mm512_store_pd(vya, vy); _mm512_store_pd(vza, vz);
        _mm512_store_pd(r2a, r2);
        for (int m = 0; m < 8; ++m) {
            if (!((in_grid >> m) & 1)) {
                if (r2a[m] <= g_pot.rmin2 && g_pot.use_harmonic_core) {
                    vxa[m] = -g_pot.core_ax * xa[m]; vya[m] = -g_pot.core_ay * ya[m]; vza[m] = -g_pot.core_az * za[m];
                } else {
                    g_pot.tp_accel_cb(&xa[m], &ya[m], &za[m], &vxa[m], &vya[m], &vza[m]);
                }
            }
        }
        vx = _mm512_load_pd(vxa); vy = _mm512_load_pd(vya); vz = _mm512_load_pd(vza);
    }

    if (g_pot.gm_bh > 0.0) {
        const __m512d d = _mm512_add_pd(r2, _mm512_set1_pd(g_pot.soft2));
        const __m512d t = _mm512_div_pd(_mm512_set1_pd(-g_pot.gm_bh), _mm512_mul_pd(d, _mm512_sqrt_pd(d)));
        vx = _mm512_fmadd_pd(x, t, vx); vy = _mm512_fmadd_pd(y, t, vy); vz = _mm512_fmadd_pd(z, t, vz);
    }
}

// ============================================================================
// Vectorized 8-sample AVX-512 Horner Dense Evaluators
// ============================================================================
static inline void eval_horner_deg8(
    double x, double xph, double inv_h, double step_out, int n_pts,
    double& xout, int& cnt,
    const double cq[9][3], const double cv[8][3],
    double* px, double* py, double* pz, double* vx, double* vy, double* vz) noexcept
{
    // Compute how many samples fit in [xout, xph]
    int n_rem = n_pts - cnt;
    int n_emit = static_cast<int>(std::floor((xph - xout) / step_out)) + 1;
    if (n_emit > n_rem) n_emit = n_rem;
    while (n_emit > 0 && xout + (n_emit - 1) * step_out > xph) n_emit--;
    while (n_emit < n_rem && xout + n_emit * step_out <= xph) n_emit++;

    const __m512d ramp = _mm512_setr_pd(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0);
    const __m512d v_step = _mm512_set1_pd(step_out);
    const __m512d v_x    = _mm512_set1_pd(x);
    const __m512d v_invh = _mm512_set1_pd(inv_h);

    int k = 0;
    for (; k + 8 <= n_emit; k += 8) {
        __m512d xo = _mm512_fmadd_pd(ramp, v_step, _mm512_set1_pd(xout));
        __m512d tau = _mm512_mul_pd(_mm512_sub_pd(xo, v_x), v_invh);
        for (int d = 0; d < 3; ++d) {
            __m512d pq = _mm512_set1_pd(cq[8][d]);
            for (int p = 7; p >= 0; --p) pq = _mm512_fmadd_pd(tau, pq, _mm512_set1_pd(cq[p][d]));
            __m512d pv = _mm512_set1_pd(cv[7][d]);
            for (int p = 6; p >= 0; --p) pv = _mm512_fmadd_pd(tau, pv, _mm512_set1_pd(cv[p][d]));
            double* dp = (d == 0) ? px : ((d == 1) ? py : pz);
            double* dv = (d == 0) ? vx : ((d == 1) ? vy : vz);
            _mm512_storeu_pd(dp + cnt, pq);
            _mm512_storeu_pd(dv + cnt, pv);
        }
        cnt += 8;
        xout += 8.0 * step_out;
    }
    for (; k < n_emit; ++k) {
        const double tau = (xout - x) * inv_h;
        for (int d = 0; d < 3; ++d) {
            double pq = cq[8][d];
            for (int p = 7; p >= 0; --p) pq = std::fma(tau, pq, cq[p][d]);
            double pv = cv[7][d];
            for (int p = 6; p >= 0; --p) pv = std::fma(tau, pv, cv[p][d]);
            if (d == 0) { px[cnt] = pq; vx[cnt] = pv; }
            else if (d == 1) { py[cnt] = pq; vy[cnt] = pv; }
            else { pz[cnt] = pq; vz[cnt] = pv; }
        }
        cnt += 1;
        xout += step_out;
    }
}

static inline void eval_horner_deg6(
    double x, double xph, double inv_h, double step_out, int n_pts,
    double& xout, int& cnt,
    const double cq[7][3], const double cv[6][3],
    double* px, double* py, double* pz, double* vx, double* vy, double* vz) noexcept
{
    int n_rem = n_pts - cnt;
    int n_emit = static_cast<int>(std::floor((xph - xout) / step_out)) + 1;
    if (n_emit > n_rem) n_emit = n_rem;
    while (n_emit > 0 && xout + (n_emit - 1) * step_out > xph) n_emit--;
    while (n_emit < n_rem && xout + n_emit * step_out <= xph) n_emit++;

    const __m512d ramp = _mm512_setr_pd(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0);
    const __m512d v_step = _mm512_set1_pd(step_out);
    const __m512d v_x    = _mm512_set1_pd(x);
    const __m512d v_invh = _mm512_set1_pd(inv_h);

    int k = 0;
    for (; k + 8 <= n_emit; k += 8) {
        __m512d xo = _mm512_fmadd_pd(ramp, v_step, _mm512_set1_pd(xout));
        __m512d tau = _mm512_mul_pd(_mm512_sub_pd(xo, v_x), v_invh);
        for (int d = 0; d < 3; ++d) {
            __m512d pq = _mm512_set1_pd(cq[6][d]);
            for (int p = 5; p >= 0; --p) pq = _mm512_fmadd_pd(tau, pq, _mm512_set1_pd(cq[p][d]));
            __m512d pv = _mm512_set1_pd(cv[5][d]);
            for (int p = 4; p >= 0; --p) pv = _mm512_fmadd_pd(tau, pv, _mm512_set1_pd(cv[p][d]));
            double* dp = (d == 0) ? px : ((d == 1) ? py : pz);
            double* dv = (d == 0) ? vx : ((d == 1) ? vy : vz);
            _mm512_storeu_pd(dp + cnt, pq);
            _mm512_storeu_pd(dv + cnt, pv);
        }
        cnt += 8;
        xout += 8.0 * step_out;
    }
    for (; k < n_emit; ++k) {
        const double tau = (xout - x) * inv_h;
        for (int d = 0; d < 3; ++d) {
            double pq = cq[6][d];
            for (int p = 5; p >= 0; --p) pq = std::fma(tau, pq, cq[p][d]);
            double pv = cv[5][d];
            for (int p = 4; p >= 0; --p) pv = std::fma(tau, pv, cv[p][d]);
            if (d == 0) { px[cnt] = pq; vx[cnt] = pv; }
            else if (d == 1) { py[cnt] = pq; vy[cnt] = pv; }
            else { pz[cnt] = pq; vz[cnt] = pv; }
        }
        cnt += 1;
        xout += step_out;
    }
}

// ============================================================================
// DPRKN8 Coefficients + FREE76
// ============================================================================
constexpr double C8_2 = 1.0/20.0, C8_3 = 1.0/10.0, C8_4 = 3.0/10.0, C8_5 = 0.5, C8_6 = 7.0/10.0, C8_7 = 9.0/10.0;
constexpr double A8_21 = 1.0/800.0;
constexpr double A8_31 = 1.0/600.0, A8_32 = 1.0/300.0;
constexpr double A8_41 = 9.0/200.0, A8_42 = -9.0/100.0, A8_43 = 9.0/100.0;
constexpr double A8_51 = -66701.0/197352.0, A8_52 = 28325.0/32892.0, A8_53 = -2665.0/5482.0, A8_54 = 2170.0/24669.0;
constexpr double A8_61 = 227015747.0/304251000.0, A8_62 = -54897451.0/30425100.0, A8_63 = 12942349.0/10141700.0, A8_64 = -9499.0/304251.0, A8_65 = 539.0/9250.0;
constexpr double A8_71 = -1131891597.0/901789000.0, A8_72 = 41964921.0/12882700.0, A8_73 = -6663147.0/3220675.0, A8_74 = 270954.0/644135.0, A8_75 = -108.0/5875.0, A8_76 = 114.0/1645.0;
constexpr double A8_81 = 13836959.0/3667458.0, A8_82 = -17731450.0/1833729.0, A8_83 = 1063919505.0/156478208.0, A8_84 = -33213845.0/39119552.0, A8_85 = 13335.0/28544.0, A8_86 = -705.0/14272.0, A8_87 = 1645.0/57088.0;
constexpr double B8_1 = 223.0/7938.0, B8_3 = 1175.0/8064.0, B8_4 = 925.0/6048.0, B8_5 = 41.0/448.0, B8_6 = 925.0/14112.0, B8_7 = 1175.0/72576.0;
constexpr double BP8_1 = 223.0/7938.0, BP8_3 = 5875.0/36288.0, BP8_4 = 4625.0/21168.0, BP8_5 = 41.0/224.0, BP8_6 = 4625.0/21168.0, BP8_7 = 5875.0/36288.0, BP8_8 = 223.0/7938.0;
constexpr double BT8_1 = 223.0/7938.0 - 7987313.0/109941300.0, BT8_3 = 1175.0/8064.0 - 1610737.0/44674560.0;
constexpr double BT8_4 = 925.0/6048.0 - 10023263.0/33505920.0, BT8_5 = 41.0/448.0 + 497221.0/12409600.0;
constexpr double BT8_6 = 925.0/14112.0 - 10023263.0/78180480.0, BT8_7 = 1175.0/72576.0 - 1610737.0/402071040.0;
constexpr double BPT8_1 = 223.0/7938.0 - 7987313.0/109941300.0, BPT8_3 = 5875.0/36288.0 - 1610737.0/40207104.0;
constexpr double BPT8_4 = 4625.0/21168.0 - 10023263.0/23454144.0, BPT8_5 = 41.0/224.0 + 497221.0/6204800.0;
constexpr double BPT8_6 = 4625.0/21168.0 - 10023263.0/23454144.0, BPT8_7 = 5875.0/36288.0 - 1610737.0/40207104.0;
constexpr double BPT8_8 = 223.0/7938.0 + 4251941.0/54970650.0, BPT8_9 = -3.0/20.0;

constexpr double FREE76_W[6][8] = {
    {-8.10222506258908304e+00, +1.00234452666287606e+01, -1.55804902850733185e+00, -1.97435822408183381e+00,
     +2.90623668578142746e+00, -2.12933251115196231e+00, -1.42429013056735831e+00, +2.25857300448735776e+00},
    {+2.69392848270405985e+01, -4.66173538625219095e+01, +2.22104373092994152e+01, +7.55651565695357075e+00,
     -1.97869171880652246e+01, +1.62684486066233944e+01, +9.66813156784030880e+00, -1.62385469171698560e+01},
    {-4.28990610027373407e+01, +8.50393884478802420e+01, -5.82322055931924680e+01, -4.43992095258093666e+00,
     +4.54384293274490147e+01, -4.28541300706440111e+01, -2.28412996572840754e+01, +4.07887995011092954e+01},
    {+3.25672399579520189e+01, -6.93751208340988228e+01, +5.74208420648030327e+01, -4.85026100165323104e+00,
     -4.17855071415430857e+01, +4.63656199066384787e+01, +2.25214030871131392e+01, -4.28642160392135168e+01},
    {-9.48666187292654506e+00, +2.11175601945871776e+01, -1.96671402277587752e+01, +3.94726335364416503e+00,
     +1.34016428410241151e+01, -1.74626867189921064e+01, -7.87333379091621577e+00, +1.60233562213417891e+01},
    {+9.51587182927368137e-03, -2.60199620345377136e-02, +4.46056492033888446e-02, -5.62031179960386651e-02,
     +4.46056492010908773e-02, -2.60199620328450364e-02, -2.25183576169014459e-02, +3.20342294449441206e-02},
};

// ============================================================================
// 1. 8-Lane SIMT DPRKN8 (FREE76 + AVX-512 Vectorized Dense Emitter)
// ============================================================================
template <int Layout>
static void simt8_dprkn8_free76(
    int n_dith, const double* y0_in, const double* xend_in,
    double rtol, double atol, int nmax,
    const double* step_out_in, const double* xout_init_in, int n_pts,
    double* yend_out, double* pos_out, double* vel_out,
    int* cnt_out, int* idid_out,
    int64_t* tot_nfcn, int64_t* tot_nstep, int64_t* tot_naccpt, int64_t* tot_nrejct) noexcept
{
    alignas(64) double qx_a[8], qy_a[8], qz_a[8], vx_a[8], vy_a[8], vz_a[8];
    alignas(64) double k1x_a[8], k1y_a[8], k1z_a[8];
    alignas(64) double x_a[8], xend_a[8], h_a[8], facold_a[8], xout_a[8], step_a[8];
    int did[8], cnt[8], nst[8], nacc[8];
    uint8_t rej_mask = 0;
    int next_dith = 0, active_count = 0;

    auto load_lane = [&](int m) {
        if (next_dith < n_dith) {
            int d = next_dith++;
            did[m] = d;
            qx_a[m] = y0_in[6*d+0]; qy_a[m] = y0_in[6*d+1]; qz_a[m] = y0_in[6*d+2];
            vx_a[m] = y0_in[6*d+3]; vy_a[m] = y0_in[6*d+4]; vz_a[m] = y0_in[6*d+5];
            x_a[m] = 0.0; xend_a[m] = xend_in[d];
            step_a[m] = step_out_in[d]; xout_a[m] = xout_init_in[d];
            h_a[m] = std::min(step_a[m], xend_a[m]);
            facold_a[m] = 1.0e-4;
            cnt[m] = 0; nst[m] = 0; nacc[m] = 0;
            rej_mask &= ~(1u << m);
            ip_accel_scalar<Layout>(qx_a[m], qy_a[m], qz_a[m], k1x_a[m], k1y_a[m], k1z_a[m]);
            *tot_nfcn += 1;
            active_count++;
        } else {
            did[m] = -1;
            qx_a[m] = qx_a[0]; qy_a[m] = qy_a[0]; qz_a[m] = qz_a[0];
            vx_a[m] = vy_a[m] = vz_a[m] = k1x_a[m] = k1y_a[m] = k1z_a[m] = 0.0;
            x_a[m] = 0.0; xend_a[m] = 1.0; h_a[m] = 1.0e-6; facold_a[m] = 1.0e-4;
            step_a[m] = 1.0; xout_a[m] = 1.0e99; cnt[m] = n_pts; nst[m] = nacc[m] = 0;
            rej_mask &= ~(1u << m);
        }
    };
    for (int m = 0; m < 8; ++m) load_lane(m);

    __m512d qx = _mm512_load_pd(qx_a), qy = _mm512_load_pd(qy_a), qz = _mm512_load_pd(qz_a);
    __m512d vx = _mm512_load_pd(vx_a), vy = _mm512_load_pd(vy_a), vz = _mm512_load_pd(vz_a);
    __m512d k1x = _mm512_load_pd(k1x_a), k1y = _mm512_load_pd(k1y_a), k1z = _mm512_load_pd(k1z_a);
    __m512d x = _mm512_load_pd(x_a), xend = _mm512_load_pd(xend_a);
    __m512d h = _mm512_load_pd(h_a), facold = _mm512_load_pd(facold_a);

    const __m512d atol_v = _mm512_set1_pd(atol), rtol_v = _mm512_set1_pd(rtol);
    const __m512d one = _mm512_set1_pd(1.0), c101 = _mm512_set1_pd(1.01), inv6 = _mm512_set1_pd(1.0 / 6.0);
    const __m512d m_expo_pi = _mm512_set1_pd(-(1.0/7.0 - 0.03)), v_beta_pi = _mm512_set1_pd(0.04), m_expo_i = _mm512_set1_pd(-1.0/7.0);

    while (active_count > 0) {
        __mmask8 last_m = _mm512_cmp_pd_mask(_mm512_fmadd_pd(c101, h, x), xend, _CMP_GE_OQ);
        __m512d h_step = _mm512_mask_sub_pd(h, last_m, xend, x);
        __m512d h2 = _mm512_mul_pd(h_step, h_step);

        auto lin3 = [](__m512d s1, __m512d s2, __m512d s3, double a1, double a2, double a3) {
            return _mm512_fmadd_pd(_mm512_set1_pd(a3), s3, _mm512_fmadd_pd(_mm512_set1_pd(a2), s2, _mm512_mul_pd(_mm512_set1_pd(a1), s1)));
        };
        auto lin5 = [&](__m512d s1, __m512d s2, __m512d s3, __m512d s4, __m512d s5, double a1, double a2, double a3, double a4, double a5) {
            return _mm512_fmadd_pd(_mm512_set1_pd(a5), s5, _mm512_fmadd_pd(_mm512_set1_pd(a4), s4, lin3(s1, s2, s3, a1, a2, a3)));
        };
        auto lin6 = [&](__m512d s1, __m512d s3, __m512d s4, __m512d s5, __m512d s6, __m512d s7, double a1, double a3, double a4, double a5, double a6, double a7) {
            return _mm512_fmadd_pd(_mm512_set1_pd(a7), s7, lin5(s1, s3, s4, s5, s6, a1, a3, a4, a5, a6));
        };
        auto lin7 = [&](__m512d s1, __m512d s2, __m512d s3, __m512d s4, __m512d s5, __m512d s6, __m512d s7, double a1, double a2, double a3, double a4, double a5, double a6, double a7) {
            return _mm512_fmadd_pd(_mm512_set1_pd(a7), s7, _mm512_fmadd_pd(_mm512_set1_pd(a6), s6, lin5(s1, s2, s3, s4, s5, a1, a2, a3, a4, a5)));
        };

        __m512d qtx, qty, qtz, ch;
        __m512d k2x, k2y, k2z, k3x, k3y, k3z, k4x, k4y, k4z, k5x, k5y, k5z;
        __m512d k6x, k6y, k6z, k7x, k7y, k7z, k8x, k8y, k8z, k9x, k9y, k9z;

        ch = _mm512_mul_pd(_mm512_set1_pd(C8_2), h_step);
        __m512d h2a = _mm512_mul_pd(h2, _mm512_set1_pd(A8_21));
        qtx = _mm512_fmadd_pd(h2a, k1x, _mm512_fmadd_pd(ch, vx, qx));
        qty = _mm512_fmadd_pd(h2a, k1y, _mm512_fmadd_pd(ch, vy, qy));
        qtz = _mm512_fmadd_pd(h2a, k1z, _mm512_fmadd_pd(ch, vz, qz));
        ip_accel_vec8<Layout>(qtx, qty, qtz, k2x, k2y, k2z);

        ch = _mm512_mul_pd(_mm512_set1_pd(C8_3), h_step);
        qtx = _mm512_fmadd_pd(h2, _mm512_fmadd_pd(_mm512_set1_pd(A8_32), k2x, _mm512_mul_pd(_mm512_set1_pd(A8_31), k1x)), _mm512_fmadd_pd(ch, vx, qx));
        qty = _mm512_fmadd_pd(h2, _mm512_fmadd_pd(_mm512_set1_pd(A8_32), k2y, _mm512_mul_pd(_mm512_set1_pd(A8_31), k1y)), _mm512_fmadd_pd(ch, vy, qy));
        qtz = _mm512_fmadd_pd(h2, _mm512_fmadd_pd(_mm512_set1_pd(A8_32), k2z, _mm512_mul_pd(_mm512_set1_pd(A8_31), k1z)), _mm512_fmadd_pd(ch, vz, qz));
        ip_accel_vec8<Layout>(qtx, qty, qtz, k3x, k3y, k3z);

        ch = _mm512_mul_pd(_mm512_set1_pd(C8_4), h_step);
        qtx = _mm512_fmadd_pd(h2, lin3(k1x, k2x, k3x, A8_41, A8_42, A8_43), _mm512_fmadd_pd(ch, vx, qx));
        qty = _mm512_fmadd_pd(h2, lin3(k1y, k2y, k3y, A8_41, A8_42, A8_43), _mm512_fmadd_pd(ch, vy, qy));
        qtz = _mm512_fmadd_pd(h2, lin3(k1z, k2z, k3z, A8_41, A8_42, A8_43), _mm512_fmadd_pd(ch, vz, qz));
        ip_accel_vec8<Layout>(qtx, qty, qtz, k4x, k4y, k4z);

        ch = _mm512_mul_pd(_mm512_set1_pd(C8_5), h_step);
        qtx = _mm512_fmadd_pd(h2, _mm512_fmadd_pd(_mm512_set1_pd(A8_54), k4x, lin3(k1x, k2x, k3x, A8_51, A8_52, A8_53)), _mm512_fmadd_pd(ch, vx, qx));
        qty = _mm512_fmadd_pd(h2, _mm512_fmadd_pd(_mm512_set1_pd(A8_54), k4y, lin3(k1y, k2y, k3y, A8_51, A8_52, A8_53)), _mm512_fmadd_pd(ch, vy, qy));
        qtz = _mm512_fmadd_pd(h2, _mm512_fmadd_pd(_mm512_set1_pd(A8_54), k4z, lin3(k1z, k2z, k3z, A8_51, A8_52, A8_53)), _mm512_fmadd_pd(ch, vz, qz));
        ip_accel_vec8<Layout>(qtx, qty, qtz, k5x, k5y, k5z);

        ch = _mm512_mul_pd(_mm512_set1_pd(C8_6), h_step);
        qtx = _mm512_fmadd_pd(h2, lin5(k1x, k2x, k3x, k4x, k5x, A8_61, A8_62, A8_63, A8_64, A8_65), _mm512_fmadd_pd(ch, vx, qx));
        qty = _mm512_fmadd_pd(h2, lin5(k1y, k2y, k3y, k4y, k5y, A8_61, A8_62, A8_63, A8_64, A8_65), _mm512_fmadd_pd(ch, vy, qy));
        qtz = _mm512_fmadd_pd(h2, lin5(k1z, k2z, k3z, k4z, k5z, A8_61, A8_62, A8_63, A8_64, A8_65), _mm512_fmadd_pd(ch, vz, qz));
        ip_accel_vec8<Layout>(qtx, qty, qtz, k6x, k6y, k6z);

        ch = _mm512_mul_pd(_mm512_set1_pd(C8_7), h_step);
        qtx = _mm512_fmadd_pd(h2, _mm512_fmadd_pd(_mm512_set1_pd(A8_76), k6x, lin5(k1x, k2x, k3x, k4x, k5x, A8_71, A8_72, A8_73, A8_74, A8_75)), _mm512_fmadd_pd(ch, vx, qx));
        qty = _mm512_fmadd_pd(h2, _mm512_fmadd_pd(_mm512_set1_pd(A8_76), k6y, lin5(k1y, k2y, k3y, k4y, k5y, A8_71, A8_72, A8_73, A8_74, A8_75)), _mm512_fmadd_pd(ch, vy, qy));
        qtz = _mm512_fmadd_pd(h2, _mm512_fmadd_pd(_mm512_set1_pd(A8_76), k6z, lin5(k1z, k2z, k3z, k4z, k5z, A8_71, A8_72, A8_73, A8_74, A8_75)), _mm512_fmadd_pd(ch, vz, qz));
        ip_accel_vec8<Layout>(qtx, qty, qtz, k7x, k7y, k7z);

        qtx = _mm512_fmadd_pd(h2, lin7(k1x, k2x, k3x, k4x, k5x, k6x, k7x, A8_81, A8_82, A8_83, A8_84, A8_85, A8_86, A8_87), _mm512_fmadd_pd(h_step, vx, qx));
        qty = _mm512_fmadd_pd(h2, lin7(k1y, k2y, k3y, k4y, k5y, k6y, k7y, A8_81, A8_82, A8_83, A8_84, A8_85, A8_86, A8_87), _mm512_fmadd_pd(h_step, vy, qy));
        qtz = _mm512_fmadd_pd(h2, lin7(k1z, k2z, k3z, k4z, k5z, k6z, k7z, A8_81, A8_82, A8_83, A8_84, A8_85, A8_86, A8_87), _mm512_fmadd_pd(h_step, vz, qz));
        ip_accel_vec8<Layout>(qtx, qty, qtz, k8x, k8y, k8z);

        __m512d q1x = _mm512_fmadd_pd(h2, lin6(k1x, k3x, k4x, k5x, k6x, k7x, B8_1, B8_3, B8_4, B8_5, B8_6, B8_7), _mm512_fmadd_pd(h_step, vx, qx));
        __m512d q1y = _mm512_fmadd_pd(h2, lin6(k1y, k3y, k4y, k5y, k6y, k7y, B8_1, B8_3, B8_4, B8_5, B8_6, B8_7), _mm512_fmadd_pd(h_step, vy, qy));
        __m512d q1z = _mm512_fmadd_pd(h2, lin6(k1z, k3z, k4z, k5z, k6z, k7z, B8_1, B8_3, B8_4, B8_5, B8_6, B8_7), _mm512_fmadd_pd(h_step, vz, qz));
        ip_accel_vec8<Layout>(q1x, q1y, q1z, k9x, k9y, k9z);

        __m512d v1x = _mm512_fmadd_pd(h_step, lin7(k1x, k3x, k4x, k5x, k6x, k7x, k8x, BP8_1, BP8_3, BP8_4, BP8_5, BP8_6, BP8_7, BP8_8), vx);
        __m512d v1y = _mm512_fmadd_pd(h_step, lin7(k1y, k3y, k4y, k5y, k6y, k7y, k8y, BP8_1, BP8_3, BP8_4, BP8_5, BP8_6, BP8_7, BP8_8), vy);
        __m512d v1z = _mm512_fmadd_pd(h_step, lin7(k1z, k3z, k4z, k5z, k6z, k7z, k8z, BP8_1, BP8_3, BP8_4, BP8_5, BP8_6, BP8_7, BP8_8), vz);

        __m512d eqx = _mm512_mul_pd(h2, lin6(k1x, k3x, k4x, k5x, k6x, k7x, BT8_1, BT8_3, BT8_4, BT8_5, BT8_6, BT8_7));
        __m512d eqy = _mm512_mul_pd(h2, lin6(k1y, k3y, k4y, k5y, k6y, k7y, BT8_1, BT8_3, BT8_4, BT8_5, BT8_6, BT8_7));
        __m512d eqz = _mm512_mul_pd(h2, lin6(k1z, k3z, k4z, k5z, k6z, k7z, BT8_1, BT8_3, BT8_4, BT8_5, BT8_6, BT8_7));
        __m512d evx = _mm512_mul_pd(h_step, _mm512_fmadd_pd(_mm512_set1_pd(BPT8_9), k9x, lin7(k1x, k3x, k4x, k5x, k6x, k7x, k8x, BPT8_1, BPT8_3, BPT8_4, BPT8_5, BPT8_6, BPT8_7, BPT8_8)));
        __m512d evy = _mm512_mul_pd(h_step, _mm512_fmadd_pd(_mm512_set1_pd(BPT8_9), k9y, lin7(k1y, k3y, k4y, k5y, k6y, k7y, k8y, BPT8_1, BPT8_3, BPT8_4, BPT8_5, BPT8_6, BPT8_7, BPT8_8)));
        __m512d evz = _mm512_mul_pd(h_step, _mm512_fmadd_pd(_mm512_set1_pd(BPT8_9), k9z, lin7(k1z, k3z, k4z, k5z, k6z, k7z, k8z, BPT8_1, BPT8_3, BPT8_4, BPT8_5, BPT8_6, BPT8_7, BPT8_8)));

        auto sc_err2 = [&](__m512d e, __m512d a, __m512d b) {
            __m512d sc = _mm512_fmadd_pd(rtol_v, _mm512_max_pd(_mm512_abs_pd(a), _mm512_abs_pd(b)), atol_v);
            __m512d r = _mm512_div_pd(e, sc);
            return _mm512_mul_pd(r, r);
        };
        __m512d err2 = _mm512_add_pd(_mm512_add_pd(sc_err2(eqx, qx, q1x), sc_err2(eqy, qy, q1y)),
                       _mm512_add_pd(sc_err2(eqz, qz, q1z), _mm512_add_pd(sc_err2(evx, vx, v1x), _mm512_add_pd(sc_err2(evy, vy, v1y), sc_err2(evz, vz, v1z)))));
        __m512d err = _mm512_sqrt_pd(_mm512_mul_pd(err2, inv6));
        __mmask8 acc_m = _mm512_cmp_pd_mask(err, one, _CMP_LE_OQ);
        __m512d xph = _mm512_add_pd(x, h_step);

        __m512d log_err = v_log_pd(_mm512_max_pd(err, _mm512_set1_pd(1.0e-15)));
        __m512d fac_acc = _mm512_mul_pd(_mm512_set1_pd(0.9), v_exp_pd(_mm512_fmadd_pd(m_expo_pi, log_err, _mm512_mul_pd(v_beta_pi, v_log_pd(facold)))));
        fac_acc = _mm512_min_pd(_mm512_set1_pd(5.0), _mm512_max_pd(_mm512_set1_pd(0.2), fac_acc));
        fac_acc = _mm512_mask_min_pd(fac_acc, rej_mask, one, fac_acc);
        __m512d fac_rej = _mm512_min_pd(_mm512_set1_pd(0.5), _mm512_max_pd(_mm512_set1_pd(0.1), _mm512_mul_pd(_mm512_set1_pd(0.9), v_exp_pd(_mm512_mul_pd(m_expo_i, log_err)))));
        __m512d h_new = _mm512_mul_pd(h_step, _mm512_mask_blend_pd(acc_m, fac_rej, fac_acc));
        __m512d fo_new = _mm512_mask_max_pd(facold, acc_m, err, _mm512_set1_pd(1.0e-4));

        __mmask8 need_dense = acc_m & _mm512_cmp_pd_mask(xph, _mm512_load_pd(xout_a), _CMP_GE_OQ);
        if (need_dense) {
            alignas(64) double x_s[8], xph_s[8], h_s[8];
            alignas(64) double qxs[8], qys[8], qzs[8], vxs[8], vys[8], vzs[8];
            alignas(64) double k1xs[8], k1ys[8], k1zs[8], k3xs[8], k3ys[8], k3zs[8];
            alignas(64) double k4xs[8], k4ys[8], k4zs[8], k5xs[8], k5ys[8], k5zs[8];
            alignas(64) double k6xs[8], k6ys[8], k6zs[8], k7xs[8], k7ys[8], k7zs[8];
            alignas(64) double k8xs[8], k8ys[8], k8zs[8], k9xs[8], k9ys[8], k9zs[8];
            _mm512_store_pd(x_s, x); _mm512_store_pd(xph_s, xph); _mm512_store_pd(h_s, h_step);
            _mm512_store_pd(qxs, qx); _mm512_store_pd(qys, qy); _mm512_store_pd(qzs, qz);
            _mm512_store_pd(vxs, vx); _mm512_store_pd(vys, vy); _mm512_store_pd(vzs, vz);
            _mm512_store_pd(k1xs, k1x); _mm512_store_pd(k1ys, k1y); _mm512_store_pd(k1zs, k1z);
            _mm512_store_pd(k3xs, k3x); _mm512_store_pd(k3ys, k3y); _mm512_store_pd(k3zs, k3z);
            _mm512_store_pd(k4xs, k4x); _mm512_store_pd(k4ys, k4y); _mm512_store_pd(k4zs, k4z);
            _mm512_store_pd(k5xs, k5x); _mm512_store_pd(k5ys, k5y); _mm512_store_pd(k5zs, k5z);
            _mm512_store_pd(k6xs, k6x); _mm512_store_pd(k6ys, k6y); _mm512_store_pd(k6zs, k6z);
            _mm512_store_pd(k7xs, k7x); _mm512_store_pd(k7ys, k7y); _mm512_store_pd(k7zs, k7z);
            _mm512_store_pd(k8xs, k8x); _mm512_store_pd(k8ys, k8y); _mm512_store_pd(k8zs, k8z);
            _mm512_store_pd(k9xs, k9x); _mm512_store_pd(k9ys, k9y); _mm512_store_pd(k9zs, k9z);

            unsigned mm = need_dense;
            while (mm) {
                int m = __builtin_ctz(mm);
                mm &= mm - 1;
                if (did[m] < 0 || cnt[m] >= n_pts) continue;
                const double hm = h_s[m], h2m = hm * hm;
                const double qm[3]  = {qxs[m], qys[m], qzs[m]};
                const double vm[3]  = {vxs[m], vys[m], vzs[m]};
                const double ks[8][3] = {
                    {k1xs[m], k1ys[m], k1zs[m]}, {k3xs[m], k3ys[m], k3zs[m]},
                    {k4xs[m], k4ys[m], k4zs[m]}, {k5xs[m], k5ys[m], k5zs[m]},
                    {k6xs[m], k6ys[m], k6zs[m]}, {k7xs[m], k7ys[m], k7zs[m]},
                    {k8xs[m], k8ys[m], k8zs[m]}, {k9xs[m], k9ys[m], k9zs[m]},
                };
                double cq[9][3], cv[8][3];
                for (int d = 0; d < 3; ++d) {
                    cq[0][d] = qm[d]; cq[1][d] = hm * vm[d]; cq[2][d] = 0.5 * h2m * ks[0][d];
                    cv[0][d] = vm[d]; cv[1][d] = hm * ks[0][d];
                    for (int r = 0; r < 6; ++r) {
                        double s = 0.0;
                        for (int j = 0; j < 8; ++j) s += FREE76_W[r][j] * ks[j][d];
                        cv[r + 2][d] = hm * s;
                        cq[r + 3][d] = (hm / static_cast<double>(r + 3)) * cv[r + 2][d];
                    }
                }
                const size_t base = static_cast<size_t>(did[m]) * static_cast<size_t>(n_pts) * 3;
                eval_horner_deg8(x_s[m], xph_s[m], 1.0 / hm, step_a[m], n_pts, xout_a[m], cnt[m], cq, cv,
                                 pos_out + base, pos_out + base + n_pts, pos_out + base + 2*n_pts,
                                 vel_out + base, vel_out + base + n_pts, vel_out + base + 2*n_pts);
            }
        }

        x = _mm512_mask_mov_pd(x, acc_m, xph);
        qx = _mm512_mask_mov_pd(qx, acc_m, q1x); qy = _mm512_mask_mov_pd(qy, acc_m, q1y); qz = _mm512_mask_mov_pd(qz, acc_m, q1z);
        vx = _mm512_mask_mov_pd(vx, acc_m, v1x); vy = _mm512_mask_mov_pd(vy, acc_m, v1y); vz = _mm512_mask_mov_pd(vz, acc_m, v1z);
        k1x = _mm512_mask_mov_pd(k1x, acc_m, k9x); k1y = _mm512_mask_mov_pd(k1y, acc_m, k9y); k1z = _mm512_mask_mov_pd(k1z, acc_m, k9z);
        h = h_new; facold = fo_new; rej_mask = static_cast<uint8_t>((~acc_m) & 0xFF);

        uint8_t done_m = static_cast<uint8_t>(acc_m & last_m);
        bool any_refill = false;
        for (int m = 0; m < 8; ++m) {
            if (did[m] < 0) continue;
            *tot_nfcn += 8; *tot_nstep += 1; nst[m] += 1;
            if ((acc_m >> m) & 1) { *tot_naccpt += 1; nacc[m] += 1; }
            else if (nacc[m] >= 1) { *tot_nrejct += 1; }
            if (((done_m >> m) & 1) || nst[m] >= nmax) any_refill = true;
        }
        if (__builtin_expect(any_refill, 0)) {
            _mm512_store_pd(qx_a, qx); _mm512_store_pd(qy_a, qy); _mm512_store_pd(qz_a, qz);
            _mm512_store_pd(vx_a, vx); _mm512_store_pd(vy_a, vy); _mm512_store_pd(vz_a, vz);
            _mm512_store_pd(k1x_a, k1x); _mm512_store_pd(k1y_a, k1y); _mm512_store_pd(k1z_a, k1z);
            _mm512_store_pd(x_a, x); _mm512_store_pd(xend_a, xend); _mm512_store_pd(h_a, h); _mm512_store_pd(facold_a, facold);
            for (int m = 0; m < 8; ++m) {
                if (did[m] < 0) continue;
                bool fin = ((done_m >> m) & 1) != 0;
                if (fin || nst[m] >= nmax) {
                    int d = did[m];
                    yend_out[6*d+0] = qx_a[m]; yend_out[6*d+1] = qy_a[m]; yend_out[6*d+2] = qz_a[m];
                    yend_out[6*d+3] = vx_a[m]; yend_out[6*d+4] = vy_a[m]; yend_out[6*d+5] = vz_a[m];
                    cnt_out[d] = cnt[m]; idid_out[d] = fin ? 1 : -2;
                    active_count--;
                    load_lane(m);
                }
            }
            qx = _mm512_load_pd(qx_a); qy = _mm512_load_pd(qy_a); qz = _mm512_load_pd(qz_a);
            vx = _mm512_load_pd(vx_a); vy = _mm512_load_pd(vy_a); vz = _mm512_load_pd(vz_a);
            k1x = _mm512_load_pd(k1x_a); k1y = _mm512_load_pd(k1y_a); k1z = _mm512_load_pd(k1z_a);
            x = _mm512_load_pd(x_a); xend = _mm512_load_pd(xend_a); h = _mm512_load_pd(h_a); facold = _mm512_load_pd(facold_a);
        }
    }
}

// ============================================================================
// 2. 8-Lane SIMT DPRKN6 (ONLY 5 new evals/step, FSAL, built-in FREE O(h^6) dense!)
// ============================================================================
template <int Layout>
static void simt8_dprkn6_free(
    int n_dith, const double* y0_in, const double* xend_in,
    double rtol, double atol, int nmax,
    const double* step_out_in, const double* xout_init_in, int n_pts,
    double* yend_out, double* pos_out, double* vel_out,
    int* cnt_out, int* idid_out,
    int64_t* tot_nfcn, int64_t* tot_nstep, int64_t* tot_naccpt, int64_t* tot_nrejct) noexcept
{
    using namespace rkn_tab;
    alignas(64) double qx_a[8], qy_a[8], qz_a[8], vx_a[8], vy_a[8], vz_a[8];
    alignas(64) double k1x_a[8], k1y_a[8], k1z_a[8];
    alignas(64) double x_a[8], xend_a[8], h_a[8], facold_a[8], xout_a[8], step_a[8];
    int did[8], cnt[8], nst[8], nacc[8];
    uint8_t rej_mask = 0;
    int next_dith = 0, active_count = 0;

    auto load_lane = [&](int m) {
        if (next_dith < n_dith) {
            int d = next_dith++;
            did[m] = d;
            qx_a[m] = y0_in[6*d+0]; qy_a[m] = y0_in[6*d+1]; qz_a[m] = y0_in[6*d+2];
            vx_a[m] = y0_in[6*d+3]; vy_a[m] = y0_in[6*d+4]; vz_a[m] = y0_in[6*d+5];
            x_a[m] = 0.0; xend_a[m] = xend_in[d];
            step_a[m] = step_out_in[d]; xout_a[m] = xout_init_in[d];
            h_a[m] = std::min(step_a[m], xend_a[m]);
            facold_a[m] = 1.0e-4;
            cnt[m] = 0; nst[m] = 0; nacc[m] = 0;
            rej_mask &= ~(1u << m);
            ip_accel_scalar<Layout>(qx_a[m], qy_a[m], qz_a[m], k1x_a[m], k1y_a[m], k1z_a[m]);
            *tot_nfcn += 1;
            active_count++;
        } else {
            did[m] = -1;
            qx_a[m] = qx_a[0]; qy_a[m] = qy_a[0]; qz_a[m] = qz_a[0];
            vx_a[m] = vy_a[m] = vz_a[m] = k1x_a[m] = k1y_a[m] = k1z_a[m] = 0.0;
            x_a[m] = 0.0; xend_a[m] = 1.0; h_a[m] = 1.0e-6; facold_a[m] = 1.0e-4;
            step_a[m] = 1.0; xout_a[m] = 1.0e99; cnt[m] = n_pts; nst[m] = nacc[m] = 0;
            rej_mask &= ~(1u << m);
        }
    };
    for (int m = 0; m < 8; ++m) load_lane(m);

    __m512d qx = _mm512_load_pd(qx_a), qy = _mm512_load_pd(qy_a), qz = _mm512_load_pd(qz_a);
    __m512d vx = _mm512_load_pd(vx_a), vy = _mm512_load_pd(vy_a), vz = _mm512_load_pd(vz_a);
    __m512d k1x = _mm512_load_pd(k1x_a), k1y = _mm512_load_pd(k1y_a), k1z = _mm512_load_pd(k1z_a);
    __m512d x = _mm512_load_pd(x_a), xend = _mm512_load_pd(xend_a);
    __m512d h = _mm512_load_pd(h_a), facold = _mm512_load_pd(facold_a);

    const __m512d atol_v = _mm512_set1_pd(atol), rtol_v = _mm512_set1_pd(rtol);
    const __m512d one = _mm512_set1_pd(1.0), c101 = _mm512_set1_pd(1.01), inv6 = _mm512_set1_pd(1.0 / 6.0);
    // 6(4) pair: embedded order 4 -> exponent 1/5
    const __m512d m_expo_pi = _mm512_set1_pd(-(1.0/5.0 - 0.03)), v_beta_pi = _mm512_set1_pd(0.04), m_expo_i = _mm512_set1_pd(-1.0/5.0);

    while (active_count > 0) {
        __mmask8 last_m = _mm512_cmp_pd_mask(_mm512_fmadd_pd(c101, h, x), xend, _CMP_GE_OQ);
        __m512d h_step = _mm512_mask_sub_pd(h, last_m, xend, x);
        __m512d h2 = _mm512_mul_pd(h_step, h_step);

        __m512d qtx, qty, qtz, ch;
        __m512d k2x, k2y, k2z, k3x, k3y, k3z, k4x, k4y, k4z, k5x, k5y, k5z, k6x, k6y, k6z;

        // Stage 2
        ch = _mm512_mul_pd(_mm512_set1_pd(C6[1]), h_step);
        qtx = _mm512_fmadd_pd(h2, _mm512_mul_pd(_mm512_set1_pd(A6[1][0]), k1x), _mm512_fmadd_pd(ch, vx, qx));
        qty = _mm512_fmadd_pd(h2, _mm512_mul_pd(_mm512_set1_pd(A6[1][0]), k1y), _mm512_fmadd_pd(ch, vy, qy));
        qtz = _mm512_fmadd_pd(h2, _mm512_mul_pd(_mm512_set1_pd(A6[1][0]), k1z), _mm512_fmadd_pd(ch, vz, qz));
        ip_accel_vec8<Layout>(qtx, qty, qtz, k2x, k2y, k2z);

        // Stage 3
        ch = _mm512_mul_pd(_mm512_set1_pd(C6[2]), h_step);
        qtx = _mm512_fmadd_pd(h2, _mm512_fmadd_pd(_mm512_set1_pd(A6[2][1]), k2x, _mm512_mul_pd(_mm512_set1_pd(A6[2][0]), k1x)), _mm512_fmadd_pd(ch, vx, qx));
        qty = _mm512_fmadd_pd(h2, _mm512_fmadd_pd(_mm512_set1_pd(A6[2][1]), k2y, _mm512_mul_pd(_mm512_set1_pd(A6[2][0]), k1y)), _mm512_fmadd_pd(ch, vy, qy));
        qtz = _mm512_fmadd_pd(h2, _mm512_fmadd_pd(_mm512_set1_pd(A6[2][1]), k2z, _mm512_mul_pd(_mm512_set1_pd(A6[2][0]), k1z)), _mm512_fmadd_pd(ch, vz, qz));
        ip_accel_vec8<Layout>(qtx, qty, qtz, k3x, k3y, k3z);

        // Stage 4
        ch = _mm512_mul_pd(_mm512_set1_pd(C6[3]), h_step);
        auto l3 = [](__m512d s1, __m512d s2, __m512d s3, double a1, double a2, double a3) {
            return _mm512_fmadd_pd(_mm512_set1_pd(a3), s3, _mm512_fmadd_pd(_mm512_set1_pd(a2), s2, _mm512_mul_pd(_mm512_set1_pd(a1), s1)));
        };
        qtx = _mm512_fmadd_pd(h2, l3(k1x, k2x, k3x, A6[3][0], A6[3][1], A6[3][2]), _mm512_fmadd_pd(ch, vx, qx));
        qty = _mm512_fmadd_pd(h2, l3(k1y, k2y, k3y, A6[3][0], A6[3][1], A6[3][2]), _mm512_fmadd_pd(ch, vy, qy));
        qtz = _mm512_fmadd_pd(h2, l3(k1z, k2z, k3z, A6[3][0], A6[3][1], A6[3][2]), _mm512_fmadd_pd(ch, vz, qz));
        ip_accel_vec8<Layout>(qtx, qty, qtz, k4x, k4y, k4z);

        // Stage 5
        ch = _mm512_mul_pd(_mm512_set1_pd(C6[4]), h_step);
        qtx = _mm512_fmadd_pd(h2, _mm512_fmadd_pd(_mm512_set1_pd(A6[4][3]), k4x, l3(k1x, k2x, k3x, A6[4][0], A6[4][1], A6[4][2])), _mm512_fmadd_pd(ch, vx, qx));
        qty = _mm512_fmadd_pd(h2, _mm512_fmadd_pd(_mm512_set1_pd(A6[4][3]), k4y, l3(k1y, k2y, k3y, A6[4][0], A6[4][1], A6[4][2])), _mm512_fmadd_pd(ch, vy, qy));
        qtz = _mm512_fmadd_pd(h2, _mm512_fmadd_pd(_mm512_set1_pd(A6[4][3]), k4z, l3(k1z, k2z, k3z, A6[4][0], A6[4][1], A6[4][2])), _mm512_fmadd_pd(ch, vz, qz));
        ip_accel_vec8<Layout>(qtx, qty, qtz, k5x, k5y, k5z);

        // Stage 6 = FSAL q1 (b2 == 0)
        __m512d q1x = _mm512_fmadd_pd(h2, _mm512_fmadd_pd(_mm512_set1_pd(B6[4]), k5x, l3(k1x, k3x, k4x, B6[0], B6[2], B6[3])), _mm512_fmadd_pd(h_step, vx, qx));
        __m512d q1y = _mm512_fmadd_pd(h2, _mm512_fmadd_pd(_mm512_set1_pd(B6[4]), k5y, l3(k1y, k3y, k4y, B6[0], B6[2], B6[3])), _mm512_fmadd_pd(h_step, vy, qy));
        __m512d q1z = _mm512_fmadd_pd(h2, _mm512_fmadd_pd(_mm512_set1_pd(B6[4]), k5z, l3(k1z, k3z, k4z, B6[0], B6[2], B6[3])), _mm512_fmadd_pd(h_step, vz, qz));
        ip_accel_vec8<Layout>(q1x, q1y, q1z, k6x, k6y, k6z);

        auto l5s = [&](__m512d s1, __m512d s2, __m512d s3, __m512d s4, __m512d s5, double a1, double a2, double a3, double a4, double a5) {
            return _mm512_fmadd_pd(_mm512_set1_pd(a5), s5, _mm512_fmadd_pd(_mm512_set1_pd(a4), s4, l3(s1, s2, s3, a1, a2, a3)));
        };
        __m512d v1x = _mm512_fmadd_pd(h_step, l5s(k1x, k3x, k4x, k5x, k6x, BP6[0], BP6[2], BP6[3], BP6[4], BP6[5]), vx);
        __m512d v1y = _mm512_fmadd_pd(h_step, l5s(k1y, k3y, k4y, k5y, k6y, BP6[0], BP6[2], BP6[3], BP6[4], BP6[5]), vy);
        __m512d v1z = _mm512_fmadd_pd(h_step, l5s(k1z, k3z, k4z, k5z, k6z, BP6[0], BP6[2], BP6[3], BP6[4], BP6[5]), vz);

        __m512d eqx = _mm512_mul_pd(h2, l5s(k1x, k2x, k3x, k4x, k5x, BT6[0], BT6[1], BT6[2], BT6[3], BT6[4]));
        __m512d eqy = _mm512_mul_pd(h2, l5s(k1y, k2y, k3y, k4y, k5y, BT6[0], BT6[1], BT6[2], BT6[3], BT6[4]));
        __m512d eqz = _mm512_mul_pd(h2, l5s(k1z, k2z, k3z, k4z, k5z, BT6[0], BT6[1], BT6[2], BT6[3], BT6[4]));
        __m512d evx = _mm512_mul_pd(h_step, l5s(k1x, k3x, k4x, k5x, k6x, BPT6[0], BPT6[2], BPT6[3], BPT6[4], BPT6[5]));
        __m512d evy = _mm512_mul_pd(h_step, l5s(k1y, k3y, k4y, k5y, k6y, BPT6[0], BPT6[2], BPT6[3], BPT6[4], BPT6[5]));
        __m512d evz = _mm512_mul_pd(h_step, l5s(k1z, k3z, k4z, k5z, k6z, BPT6[0], BPT6[2], BPT6[3], BPT6[4], BPT6[5]));

        auto sc_err2 = [&](__m512d e, __m512d a, __m512d b) {
            __m512d sc = _mm512_fmadd_pd(rtol_v, _mm512_max_pd(_mm512_abs_pd(a), _mm512_abs_pd(b)), atol_v);
            __m512d r = _mm512_div_pd(e, sc);
            return _mm512_mul_pd(r, r);
        };
        __m512d err2 = _mm512_add_pd(_mm512_add_pd(sc_err2(eqx, qx, q1x), sc_err2(eqy, qy, q1y)),
                       _mm512_add_pd(sc_err2(eqz, qz, q1z), _mm512_add_pd(sc_err2(evx, vx, v1x), _mm512_add_pd(sc_err2(evy, vy, v1y), sc_err2(evz, vz, v1z)))));
        __m512d err = _mm512_sqrt_pd(_mm512_mul_pd(err2, inv6));
        __mmask8 acc_m = _mm512_cmp_pd_mask(err, one, _CMP_LE_OQ);
        __m512d xph = _mm512_add_pd(x, h_step);

        __m512d log_err = v_log_pd(_mm512_max_pd(err, _mm512_set1_pd(1.0e-15)));
        __m512d fac_acc = _mm512_mul_pd(_mm512_set1_pd(0.9), v_exp_pd(_mm512_fmadd_pd(m_expo_pi, log_err, _mm512_mul_pd(v_beta_pi, v_log_pd(facold)))));
        fac_acc = _mm512_min_pd(_mm512_set1_pd(5.0), _mm512_max_pd(_mm512_set1_pd(0.2), fac_acc));
        fac_acc = _mm512_mask_min_pd(fac_acc, rej_mask, one, fac_acc);
        __m512d fac_rej = _mm512_min_pd(_mm512_set1_pd(0.5), _mm512_max_pd(_mm512_set1_pd(0.1), _mm512_mul_pd(_mm512_set1_pd(0.9), v_exp_pd(_mm512_mul_pd(m_expo_i, log_err)))));
        __m512d h_new = _mm512_mul_pd(h_step, _mm512_mask_blend_pd(acc_m, fac_rej, fac_acc));
        __m512d fo_new = _mm512_mask_max_pd(facold, acc_m, err, _mm512_set1_pd(1.0e-4));

        __mmask8 need_dense = acc_m & _mm512_cmp_pd_mask(xph, _mm512_load_pd(xout_a), _CMP_GE_OQ);
        if (need_dense) {
            alignas(64) double x_s[8], xph_s[8], h_s[8];
            alignas(64) double qxs[8], qys[8], qzs[8], vxs[8], vys[8], vzs[8];
            alignas(64) double k1xs[8], k1ys[8], k1zs[8], k3xs[8], k3ys[8], k3zs[8];
            alignas(64) double k4xs[8], k4ys[8], k4zs[8], k5xs[8], k5ys[8], k5zs[8], k6xs[8], k6ys[8], k6zs[8];
            _mm512_store_pd(x_s, x); _mm512_store_pd(xph_s, xph); _mm512_store_pd(h_s, h_step);
            _mm512_store_pd(qxs, qx); _mm512_store_pd(qys, qy); _mm512_store_pd(qzs, qz);
            _mm512_store_pd(vxs, vx); _mm512_store_pd(vys, vy); _mm512_store_pd(vzs, vz);
            _mm512_store_pd(k1xs, k1x); _mm512_store_pd(k1ys, k1y); _mm512_store_pd(k1zs, k1z);
            _mm512_store_pd(k3xs, k3x); _mm512_store_pd(k3ys, k3y); _mm512_store_pd(k3zs, k3z);
            _mm512_store_pd(k4xs, k4x); _mm512_store_pd(k4ys, k4y); _mm512_store_pd(k4zs, k4z);
            _mm512_store_pd(k5xs, k5x); _mm512_store_pd(k5ys, k5y); _mm512_store_pd(k5zs, k5z);
            _mm512_store_pd(k6xs, k6x); _mm512_store_pd(k6ys, k6y); _mm512_store_pd(k6zs, k6z);

            unsigned mm = need_dense;
            while (mm) {
                int m = __builtin_ctz(mm);
                mm &= mm - 1;
                if (did[m] < 0 || cnt[m] >= n_pts) continue;
                const double hm = h_s[m], h2m = hm * hm;
                const double qm[3]  = {qxs[m], qys[m], qzs[m]};
                const double vm[3]  = {vxs[m], vys[m], vzs[m]};
                const double k1m[3] = {k1xs[m], k1ys[m], k1zs[m]};
                const double k3m[3] = {k3xs[m], k3ys[m], k3zs[m]};
                const double k4m[3] = {k4xs[m], k4ys[m], k4zs[m]};
                const double k5m[3] = {k5xs[m], k5ys[m], k5zs[m]};
                const double k6m[3] = {k6xs[m], k6ys[m], k6zs[m]};
                double cq[7][3], cv[6][3];
                for (int d = 0; d < 3; ++d) {
                    cq[0][d] = qm[d]; cq[1][d] = hm * vm[d];
                    cv[0][d] = vm[d];
                    for (int p = 0; p < 5; ++p) {
                        double sq = R6[0][p]*k1m[d] + R6[2][p]*k3m[d] + R6[3][p]*k4m[d] + R6[4][p]*k5m[d] + R6[5][p]*k6m[d];
                        cq[p + 2][d] = h2m * sq;
                        cv[p + 1][d] = hm * static_cast<double>(p + 2) * sq;
                    }
                }
                const size_t base = static_cast<size_t>(did[m]) * static_cast<size_t>(n_pts) * 3;
                eval_horner_deg6(x_s[m], xph_s[m], 1.0 / hm, step_a[m], n_pts, xout_a[m], cnt[m], cq, cv,
                                 pos_out + base, pos_out + base + n_pts, pos_out + base + 2*n_pts,
                                 vel_out + base, vel_out + base + n_pts, vel_out + base + 2*n_pts);
            }
        }

        x = _mm512_mask_mov_pd(x, acc_m, xph);
        qx = _mm512_mask_mov_pd(qx, acc_m, q1x); qy = _mm512_mask_mov_pd(qy, acc_m, q1y); qz = _mm512_mask_mov_pd(qz, acc_m, q1z);
        vx = _mm512_mask_mov_pd(vx, acc_m, v1x); vy = _mm512_mask_mov_pd(vy, acc_m, v1y); vz = _mm512_mask_mov_pd(vz, acc_m, v1z);
        k1x = _mm512_mask_mov_pd(k1x, acc_m, k6x); k1y = _mm512_mask_mov_pd(k1y, acc_m, k6y); k1z = _mm512_mask_mov_pd(k1z, acc_m, k6z);
        h = h_new; facold = fo_new; rej_mask = static_cast<uint8_t>((~acc_m) & 0xFF);

        uint8_t done_m = static_cast<uint8_t>(acc_m & last_m);
        bool any_refill = false;
        for (int m = 0; m < 8; ++m) {
            if (did[m] < 0) continue;
            *tot_nfcn += 5; *tot_nstep += 1; nst[m] += 1;
            if ((acc_m >> m) & 1) { *tot_naccpt += 1; nacc[m] += 1; }
            else if (nacc[m] >= 1) { *tot_nrejct += 1; }
            if (((done_m >> m) & 1) || nst[m] >= nmax) any_refill = true;
        }
        if (__builtin_expect(any_refill, 0)) {
            _mm512_store_pd(qx_a, qx); _mm512_store_pd(qy_a, qy); _mm512_store_pd(qz_a, qz);
            _mm512_store_pd(vx_a, vx); _mm512_store_pd(vy_a, vy); _mm512_store_pd(vz_a, vz);
            _mm512_store_pd(k1x_a, k1x); _mm512_store_pd(k1y_a, k1y); _mm512_store_pd(k1z_a, k1z);
            _mm512_store_pd(x_a, x); _mm512_store_pd(xend_a, xend); _mm512_store_pd(h_a, h); _mm512_store_pd(facold_a, facold);
            for (int m = 0; m < 8; ++m) {
                if (did[m] < 0) continue;
                bool fin = ((done_m >> m) & 1) != 0;
                if (fin || nst[m] >= nmax) {
                    int d = did[m];
                    yend_out[6*d+0] = qx_a[m]; yend_out[6*d+1] = qy_a[m]; yend_out[6*d+2] = qz_a[m];
                    yend_out[6*d+3] = vx_a[m]; yend_out[6*d+4] = vy_a[m]; yend_out[6*d+5] = vz_a[m];
                    cnt_out[d] = cnt[m]; idid_out[d] = fin ? 1 : -2;
                    active_count--;
                    load_lane(m);
                }
            }
            qx = _mm512_load_pd(qx_a); qy = _mm512_load_pd(qy_a); qz = _mm512_load_pd(qz_a);
            vx = _mm512_load_pd(vx_a); vy = _mm512_load_pd(vy_a); vz = _mm512_load_pd(vz_a);
            k1x = _mm512_load_pd(k1x_a); k1y = _mm512_load_pd(k1y_a); k1z = _mm512_load_pd(k1z_a);
            x = _mm512_load_pd(x_a); xend = _mm512_load_pd(xend_a); h = _mm512_load_pd(h_a); facold = _mm512_load_pd(facold_a);
        }
    }
}

// ============================================================================
// 3. 8-Lane SIMT DPRKN12 (12(10)17M, 17 evals/step + Quintic C^2 Hermite Dense)
// ============================================================================
template <int Layout>
static void simt8_dprkn12(
    int n_dith, const double* y0_in, const double* xend_in,
    double rtol, double atol, int nmax,
    const double* step_out_in, const double* xout_init_in, int n_pts,
    double* yend_out, double* pos_out, double* vel_out,
    int* cnt_out, int* idid_out,
    int64_t* tot_nfcn, int64_t* tot_nstep, int64_t* tot_naccpt, int64_t* tot_nrejct) noexcept
{
    using namespace rkn_tab;
    alignas(64) double qx_a[8], qy_a[8], qz_a[8], vx_a[8], vy_a[8], vz_a[8];
    alignas(64) double k0x_a[8], k0y_a[8], k0z_a[8];
    alignas(64) double x_a[8], xend_a[8], h_a[8], facold_a[8], xout_a[8], step_a[8];
    int did[8], cnt[8], nst[8], nacc[8];
    uint8_t rej_mask = 0;
    int next_dith = 0, active_count = 0;

    auto load_lane = [&](int m) {
        if (next_dith < n_dith) {
            int d = next_dith++;
            did[m] = d;
            qx_a[m] = y0_in[6*d+0]; qy_a[m] = y0_in[6*d+1]; qz_a[m] = y0_in[6*d+2];
            vx_a[m] = y0_in[6*d+3]; vy_a[m] = y0_in[6*d+4]; vz_a[m] = y0_in[6*d+5];
            x_a[m] = 0.0; xend_a[m] = xend_in[d];
            step_a[m] = step_out_in[d]; xout_a[m] = xout_init_in[d];
            h_a[m] = std::min(step_a[m], xend_a[m]);
            facold_a[m] = 1.0e-4;
            cnt[m] = 0; nst[m] = 0; nacc[m] = 0;
            rej_mask &= ~(1u << m);
            ip_accel_scalar<Layout>(qx_a[m], qy_a[m], qz_a[m], k0x_a[m], k0y_a[m], k0z_a[m]);
            *tot_nfcn += 1;
            active_count++;
        } else {
            did[m] = -1;
            qx_a[m] = qx_a[0]; qy_a[m] = qy_a[0]; qz_a[m] = qz_a[0];
            vx_a[m] = vy_a[m] = vz_a[m] = k0x_a[m] = k0y_a[m] = k0z_a[m] = 0.0;
            x_a[m] = 0.0; xend_a[m] = 1.0; h_a[m] = 1.0e-6; facold_a[m] = 1.0e-4;
            step_a[m] = 1.0; xout_a[m] = 1.0e99; cnt[m] = n_pts; nst[m] = nacc[m] = 0;
            rej_mask &= ~(1u << m);
        }
    };
    for (int m = 0; m < 8; ++m) load_lane(m);

    __m512d qx = _mm512_load_pd(qx_a), qy = _mm512_load_pd(qy_a), qz = _mm512_load_pd(qz_a);
    __m512d vx = _mm512_load_pd(vx_a), vy = _mm512_load_pd(vy_a), vz = _mm512_load_pd(vz_a);
    __m512d k_x[17], k_y[17], k_z[17];
    k_x[0] = _mm512_load_pd(k0x_a); k_y[0] = _mm512_load_pd(k0y_a); k_z[0] = _mm512_load_pd(k0z_a);
    __m512d x = _mm512_load_pd(x_a), xend = _mm512_load_pd(xend_a);
    __m512d h = _mm512_load_pd(h_a), facold = _mm512_load_pd(facold_a);

    const __m512d atol_v = _mm512_set1_pd(atol), rtol_v = _mm512_set1_pd(rtol);
    const __m512d one = _mm512_set1_pd(1.0), c101 = _mm512_set1_pd(1.01), inv6 = _mm512_set1_pd(1.0 / 6.0);
    const __m512d m_expo_pi = _mm512_set1_pd(-(1.0/11.0 - 0.03)), v_beta_pi = _mm512_set1_pd(0.04), m_expo_i = _mm512_set1_pd(-1.0/11.0);

    while (active_count > 0) {
        __mmask8 last_m = _mm512_cmp_pd_mask(_mm512_fmadd_pd(c101, h, x), xend, _CMP_GE_OQ);
        __m512d h_step = _mm512_mask_sub_pd(h, last_m, xend, x);
        __m512d h2 = _mm512_mul_pd(h_step, h_step);

        for (int s = 1; s < 17; ++s) {
            __m512d ch = _mm512_mul_pd(_mm512_set1_pd(C12[s]), h_step);
            __m512d sx = _mm512_setzero_pd(), sy = _mm512_setzero_pd(), sz = _mm512_setzero_pd();
            for (int j = 0; j < s; ++j) {
                if (A12[s][j] != 0.0) {
                    __m512d av = _mm512_set1_pd(A12[s][j]);
                    sx = _mm512_fmadd_pd(av, k_x[j], sx);
                    sy = _mm512_fmadd_pd(av, k_y[j], sy);
                    sz = _mm512_fmadd_pd(av, k_z[j], sz);
                }
            }
            __m512d qtx = _mm512_fmadd_pd(h2, sx, _mm512_fmadd_pd(ch, vx, qx));
            __m512d qty = _mm512_fmadd_pd(h2, sy, _mm512_fmadd_pd(ch, vy, qy));
            __m512d qtz = _mm512_fmadd_pd(h2, sz, _mm512_fmadd_pd(ch, vz, qz));
            ip_accel_vec8<Layout>(qtx, qty, qtz, k_x[s], k_y[s], k_z[s]);
        }

        __m512d sqx = _mm512_setzero_pd(), sqy = _mm512_setzero_pd(), sqz = _mm512_setzero_pd();
        __m512d svx = _mm512_setzero_pd(), svy = _mm512_setzero_pd(), svz = _mm512_setzero_pd();
        __m512d eqx = _mm512_setzero_pd(), eqy = _mm512_setzero_pd(), eqz = _mm512_setzero_pd();
        __m512d evx = _mm512_setzero_pd(), evy = _mm512_setzero_pd(), evz = _mm512_setzero_pd();
        for (int j = 0; j < 17; ++j) {
            if (B12[j] != 0.0) {
                __m512d bv = _mm512_set1_pd(B12[j]);
                sqx = _mm512_fmadd_pd(bv, k_x[j], sqx); sqy = _mm512_fmadd_pd(bv, k_y[j], sqy); sqz = _mm512_fmadd_pd(bv, k_z[j], sqz);
            }
            if (BP12[j] != 0.0) {
                __m512d bv = _mm512_set1_pd(BP12[j]);
                svx = _mm512_fmadd_pd(bv, k_x[j], svx); svy = _mm512_fmadd_pd(bv, k_y[j], svy); svz = _mm512_fmadd_pd(bv, k_z[j], svz);
            }
            if (BT12[j] != 0.0) {
                __m512d bv = _mm512_set1_pd(BT12[j]);
                eqx = _mm512_fmadd_pd(bv, k_x[j], eqx); eqy = _mm512_fmadd_pd(bv, k_y[j], eqy); eqz = _mm512_fmadd_pd(bv, k_z[j], eqz);
            }
            if (BPT12[j] != 0.0) {
                __m512d bv = _mm512_set1_pd(BPT12[j]);
                evx = _mm512_fmadd_pd(bv, k_x[j], evx); evy = _mm512_fmadd_pd(bv, k_y[j], evy); evz = _mm512_fmadd_pd(bv, k_z[j], evz);
            }
        }
        __m512d q1x = _mm512_fmadd_pd(h2, sqx, _mm512_fmadd_pd(h_step, vx, qx));
        __m512d q1y = _mm512_fmadd_pd(h2, sqy, _mm512_fmadd_pd(h_step, vy, qy));
        __m512d q1z = _mm512_fmadd_pd(h2, sqz, _mm512_fmadd_pd(h_step, vz, qz));
        __m512d v1x = _mm512_fmadd_pd(h_step, svx, vx);
        __m512d v1y = _mm512_fmadd_pd(h_step, svy, vy);
        __m512d v1z = _mm512_fmadd_pd(h_step, svz, vz);
        eqx = _mm512_mul_pd(h2, eqx); eqy = _mm512_mul_pd(h2, eqy); eqz = _mm512_mul_pd(h2, eqz);
        evx = _mm512_mul_pd(h_step, evx); evy = _mm512_mul_pd(h_step, evy); evz = _mm512_mul_pd(h_step, evz);

        // Evaluate next-step k0 at q1 (needed for next step AND quintic Hermite dense output)
        __m512d knx, kny, knz;
        ip_accel_vec8<Layout>(q1x, q1y, q1z, knx, kny, knz);

        auto sc_err2 = [&](__m512d e, __m512d a, __m512d b) {
            __m512d sc = _mm512_fmadd_pd(rtol_v, _mm512_max_pd(_mm512_abs_pd(a), _mm512_abs_pd(b)), atol_v);
            __m512d r = _mm512_div_pd(e, sc);
            return _mm512_mul_pd(r, r);
        };
        __m512d err2 = _mm512_add_pd(_mm512_add_pd(sc_err2(eqx, qx, q1x), sc_err2(eqy, qy, q1y)),
                       _mm512_add_pd(sc_err2(eqz, qz, q1z), _mm512_add_pd(sc_err2(evx, vx, v1x), _mm512_add_pd(sc_err2(evy, vy, v1y), sc_err2(evz, vz, v1z)))));
        __m512d err = _mm512_sqrt_pd(_mm512_mul_pd(err2, inv6));
        __mmask8 acc_m = _mm512_cmp_pd_mask(err, one, _CMP_LE_OQ);
        __m512d xph = _mm512_add_pd(x, h_step);

        __m512d log_err = v_log_pd(_mm512_max_pd(err, _mm512_set1_pd(1.0e-15)));
        __m512d fac_acc = _mm512_mul_pd(_mm512_set1_pd(0.9), v_exp_pd(_mm512_fmadd_pd(m_expo_pi, log_err, _mm512_mul_pd(v_beta_pi, v_log_pd(facold)))));
        fac_acc = _mm512_min_pd(_mm512_set1_pd(5.0), _mm512_max_pd(_mm512_set1_pd(0.2), fac_acc));
        fac_acc = _mm512_mask_min_pd(fac_acc, rej_mask, one, fac_acc);
        __m512d fac_rej = _mm512_min_pd(_mm512_set1_pd(0.5), _mm512_max_pd(_mm512_set1_pd(0.1), _mm512_mul_pd(_mm512_set1_pd(0.9), v_exp_pd(_mm512_mul_pd(m_expo_i, log_err)))));
        __m512d h_new = _mm512_mul_pd(h_step, _mm512_mask_blend_pd(acc_m, fac_rej, fac_acc));
        __m512d fo_new = _mm512_mask_max_pd(facold, acc_m, err, _mm512_set1_pd(1.0e-4));

        // Quintic C^2 Hermite dense output (q0, v0, a0, q1, v1, a1)
        __mmask8 need_dense = acc_m & _mm512_cmp_pd_mask(xph, _mm512_load_pd(xout_a), _CMP_GE_OQ);
        if (need_dense) {
            alignas(64) double x_s[8], xph_s[8], h_s[8];
            alignas(64) double q0x[8], q0y[8], q0z[8], v0x[8], v0y[8], v0z[8], a0x[8], a0y[8], a0z[8];
            alignas(64) double q1xs[8], q1ys[8], q1zs[8], v1xs[8], v1ys[8], v1zs[8], a1x[8], a1y[8], a1z[8];
            _mm512_store_pd(x_s, x); _mm512_store_pd(xph_s, xph); _mm512_store_pd(h_s, h_step);
            _mm512_store_pd(q0x, qx); _mm512_store_pd(q0y, qy); _mm512_store_pd(q0z, qz);
            _mm512_store_pd(v0x, vx); _mm512_store_pd(v0y, vy); _mm512_store_pd(v0z, vz);
            _mm512_store_pd(a0x, k_x[0]); _mm512_store_pd(a0y, k_y[0]); _mm512_store_pd(a0z, k_z[0]);
            _mm512_store_pd(q1xs, q1x); _mm512_store_pd(q1ys, q1y); _mm512_store_pd(q1zs, q1z);
            _mm512_store_pd(v1xs, v1x); _mm512_store_pd(v1ys, v1y); _mm512_store_pd(v1zs, v1z);
            _mm512_store_pd(a1x, knx); _mm512_store_pd(a1y, kny); _mm512_store_pd(a1z, knz);
            unsigned mm = need_dense;
            while (mm) {
                int m = __builtin_ctz(mm);
                mm &= mm - 1;
                if (did[m] < 0 || cnt[m] >= n_pts) continue;
                const double hm = h_s[m], h2m = hm * hm, inv_hm = 1.0 / hm;
                const double q0[3] = {q0x[m], q0y[m], q0z[m]}, v0[3] = {v0x[m], v0y[m], v0z[m]}, a0[3] = {a0x[m], a0y[m], a0z[m]};
                const double q1[3] = {q1xs[m], q1ys[m], q1zs[m]}, v1[3] = {v1xs[m], v1ys[m], v1zs[m]}, a1[3] = {a1x[m], a1y[m], a1z[m]};
                double cq[7][3], cv[6][3];
                for (int d = 0; d < 3; ++d) {
                    double dq = q1[d] - q0[d];
                    double c0 = q0[d], c1 = hm * v0[d], c2 = 0.5 * h2m * a0[d];
                    double c3 = 10.0*dq - hm*(6.0*v0[d] + 4.0*v1[d]) - 0.5*h2m*(3.0*a0[d] - a1[d]);
                    double c4 = -15.0*dq + hm*(8.0*v0[d] + 7.0*v1[d]) + 0.5*h2m*(3.0*a0[d] - 2.0*a1[d]);
                    double c5 = 6.0*dq - 3.0*hm*(v0[d] + v1[d]) - 0.5*h2m*(a0[d] - a1[d]);
                    cq[0][d]=c0; cq[1][d]=c1; cq[2][d]=c2; cq[3][d]=c3; cq[4][d]=c4; cq[5][d]=c5; cq[6][d]=0.0;
                    cv[0][d]=v0[d]; cv[1][d]=hm*a0[d]; cv[2][d]=3.0*c3*inv_hm; cv[3][d]=4.0*c4*inv_hm; cv[4][d]=5.0*c5*inv_hm; cv[5][d]=0.0;
                }
                const size_t base = static_cast<size_t>(did[m]) * static_cast<size_t>(n_pts) * 3;
                eval_horner_deg6(x_s[m], xph_s[m], inv_hm, step_a[m], n_pts, xout_a[m], cnt[m], cq, cv,
                                 pos_out + base, pos_out + base + n_pts, pos_out + base + 2*n_pts,
                                 vel_out + base, vel_out + base + n_pts, vel_out + base + 2*n_pts);
            }
        }

        x = _mm512_mask_mov_pd(x, acc_m, xph);
        qx = _mm512_mask_mov_pd(qx, acc_m, q1x); qy = _mm512_mask_mov_pd(qy, acc_m, q1y); qz = _mm512_mask_mov_pd(qz, acc_m, q1z);
        vx = _mm512_mask_mov_pd(vx, acc_m, v1x); vy = _mm512_mask_mov_pd(vy, acc_m, v1y); vz = _mm512_mask_mov_pd(vz, acc_m, v1z);
        k_x[0] = _mm512_mask_mov_pd(k_x[0], acc_m, knx); k_y[0] = _mm512_mask_mov_pd(k_y[0], acc_m, kny); k_z[0] = _mm512_mask_mov_pd(k_z[0], acc_m, knz);
        h = h_new; facold = fo_new; rej_mask = static_cast<uint8_t>((~acc_m) & 0xFF);

        uint8_t done_m = static_cast<uint8_t>(acc_m & last_m);
        bool any_refill = false;
        for (int m = 0; m < 8; ++m) {
            if (did[m] < 0) continue;
            *tot_nfcn += 17; *tot_nstep += 1; nst[m] += 1;
            if ((acc_m >> m) & 1) { *tot_naccpt += 1; nacc[m] += 1; }
            else if (nacc[m] >= 1) { *tot_nrejct += 1; }
            if (((done_m >> m) & 1) || nst[m] >= nmax) any_refill = true;
        }
        if (__builtin_expect(any_refill, 0)) {
            _mm512_store_pd(qx_a, qx); _mm512_store_pd(qy_a, qy); _mm512_store_pd(qz_a, qz);
            _mm512_store_pd(vx_a, vx); _mm512_store_pd(vy_a, vy); _mm512_store_pd(vz_a, vz);
            _mm512_store_pd(k0x_a, k_x[0]); _mm512_store_pd(k0y_a, k_y[0]); _mm512_store_pd(k0z_a, k_z[0]);
            _mm512_store_pd(x_a, x); _mm512_store_pd(xend_a, xend); _mm512_store_pd(h_a, h); _mm512_store_pd(facold_a, facold);
            for (int m = 0; m < 8; ++m) {
                if (did[m] < 0) continue;
                bool fin = ((done_m >> m) & 1) != 0;
                if (fin || nst[m] >= nmax) {
                    int d = did[m];
                    yend_out[6*d+0] = qx_a[m]; yend_out[6*d+1] = qy_a[m]; yend_out[6*d+2] = qz_a[m];
                    yend_out[6*d+3] = vx_a[m]; yend_out[6*d+4] = vy_a[m]; yend_out[6*d+5] = vz_a[m];
                    cnt_out[d] = cnt[m]; idid_out[d] = fin ? 1 : -2;
                    active_count--;
                    load_lane(m);
                }
            }
            qx = _mm512_load_pd(qx_a); qy = _mm512_load_pd(qy_a); qz = _mm512_load_pd(qz_a);
            vx = _mm512_load_pd(vx_a); vy = _mm512_load_pd(vy_a); vz = _mm512_load_pd(vz_a);
            k_x[0] = _mm512_load_pd(k0x_a); k_y[0] = _mm512_load_pd(k0y_a); k_z[0] = _mm512_load_pd(k0z_a);
            x = _mm512_load_pd(x_a); xend = _mm512_load_pd(xend_a); h = _mm512_load_pd(h_a); facold = _mm512_load_pd(facold_a);
        }
    }
}

}  // namespace

extern "C" {

void r2_pot_init_c(
    const double* cx, const double* cy, const double* cz,
    double inv_lnrstep, double lnrminp, double inv_etastep, double inv_xistep,
    double rmin2, double rmax2, double rc3,
    double core_ax, double core_ay, double core_az, int use_harmonic_core,
    double gm_bh, double soft2, TpAccelFn tp_cb)
{
    const size_t ntot = static_cast<size_t>(NR2) * NT2 * NP2;
    g_pot.c_C.resize(3 * ntot);
    g_pot.c_D.assign(4 * ntot, 0.0);
    g_pot.c_Dr.assign(4 * ntot, 0.0);

    for (int ix = 0; ix < NP2; ++ix) {
        for (int ie = 0; ie < NT2; ++ie) {
            for (int ir = 0; ir < NR2; ++ir) {
                size_t ia = (static_cast<size_t>(ix) * NT2 + ie) * NR2 + ir;
                size_t ic = (static_cast<size_t>(ir) * NT2 + ie) * (3 * NP2) + ix;
                size_t id = ((static_cast<size_t>(ir) * NT2 + ie) * NP2 + ix) * 4;
                size_t idr = ((static_cast<size_t>(ix) * NT2 + ie) * NR2 + ir) * 4;
                double vx = cx[ia], vy = cy[ia], vz = cz[ia];
                g_pot.c_C[ic] = vx; g_pot.c_C[ic + NP2] = vy; g_pot.c_C[ic + 2 * NP2] = vz;
                g_pot.c_D[id + 0] = vx; g_pot.c_D[id + 1] = vy; g_pot.c_D[id + 2] = vz; g_pot.c_D[id + 3] = 0.0;
                g_pot.c_Dr[idr + 0] = vx; g_pot.c_Dr[idr + 1] = vy; g_pot.c_Dr[idr + 2] = vz; g_pot.c_Dr[idr + 3] = 0.0;
            }
        }
    }
    g_pot.inv_lnrstep = inv_lnrstep; g_pot.lnrminp = lnrminp;
    g_pot.inv_etastep = inv_etastep; g_pot.inv_xistep = inv_xistep;
    g_pot.rmin2 = rmin2; g_pot.rmax2 = rmax2; g_pot.rc3 = rc3;
    g_pot.core_ax = core_ax; g_pot.core_ay = core_ay; g_pot.core_az = core_az;
    g_pot.use_harmonic_core = use_harmonic_core;
    g_pot.gm_bh = gm_bh; g_pot.soft2 = soft2;
    g_pot.tp_accel_cb = tp_cb;
}

void r2_bench_force_c(int layout, int n_pts, int n_rep,
                      const double* xs, const double* ys, const double* zs,
                      double* out_ax, double* out_ay, double* out_az, double* sink_out)
{
    double sx = 0.0, sy = 0.0, sz = 0.0;
    for (int rep = 0; rep < n_rep; ++rep) {
        for (int i = 0; i < n_pts; i += 8) {
            __m512d vx, vy, vz;
            __m512d x = _mm512_loadu_pd(xs + i), y = _mm512_loadu_pd(ys + i), z = _mm512_loadu_pd(zs + i);
            if (layout == 0) ip_accel_vec8<0>(x, y, z, vx, vy, vz);
            else if (layout == 1) ip_accel_vec8<1>(x, y, z, vx, vy, vz);
            else if (layout == 2) ip_accel_vec8<2>(x, y, z, vx, vy, vz);
            else ip_accel_vec8<3>(x, y, z, vx, vy, vz);
            if (rep == 0) {
                _mm512_storeu_pd(out_ax + i, vx);
                _mm512_storeu_pd(out_ay + i, vy);
                _mm512_storeu_pd(out_az + i, vz);
            }
            sx += _mm512_reduce_add_pd(vx);
            sy += _mm512_reduce_add_pd(vy);
            sz += _mm512_reduce_add_pd(vz);
        }
    }
    *sink_out = sx + sy + sz;
}

void r2_run_ode_c(
    int method, int layout, int n_dith,
    const double* y0_in, const double* xend_in, double rtol, double atol, int nmax,
    const double* step_out_in, const double* xout_init_in, int n_pts,
    double* yend_out, double* pos_out, double* vel_out,
    int* cnt_out, int* idid_out,
    int64_t* tot_nfcn, int64_t* tot_nstep, int64_t* tot_naccpt, int64_t* tot_nrejct)
{
    *tot_nfcn = 0; *tot_nstep = 0; *tot_naccpt = 0; *tot_nrejct = 0;
    // method: 0 = DPRKN8_FREE76, 1 = DPRKN6_FREE, 2 = DPRKN12_HERM5
    // layout: 0 = C, 1 = D, 2 = D_pf, 3 = D_r
    if (method == 0) {
        if (layout == 0) simt8_dprkn8_free76<0>(n_dith, y0_in, xend_in, rtol, atol, nmax, step_out_in, xout_init_in, n_pts, yend_out, pos_out, vel_out, cnt_out, idid_out, tot_nfcn, tot_nstep, tot_naccpt, tot_nrejct);
        else if (layout == 1) simt8_dprkn8_free76<1>(n_dith, y0_in, xend_in, rtol, atol, nmax, step_out_in, xout_init_in, n_pts, yend_out, pos_out, vel_out, cnt_out, idid_out, tot_nfcn, tot_nstep, tot_naccpt, tot_nrejct);
        else if (layout == 2) simt8_dprkn8_free76<2>(n_dith, y0_in, xend_in, rtol, atol, nmax, step_out_in, xout_init_in, n_pts, yend_out, pos_out, vel_out, cnt_out, idid_out, tot_nfcn, tot_nstep, tot_naccpt, tot_nrejct);
        else simt8_dprkn8_free76<3>(n_dith, y0_in, xend_in, rtol, atol, nmax, step_out_in, xout_init_in, n_pts, yend_out, pos_out, vel_out, cnt_out, idid_out, tot_nfcn, tot_nstep, tot_naccpt, tot_nrejct);
    } else if (method == 1) {
        if (layout == 2) simt8_dprkn6_free<2>(n_dith, y0_in, xend_in, rtol, atol, nmax, step_out_in, xout_init_in, n_pts, yend_out, pos_out, vel_out, cnt_out, idid_out, tot_nfcn, tot_nstep, tot_naccpt, tot_nrejct);
        else simt8_dprkn6_free<1>(n_dith, y0_in, xend_in, rtol, atol, nmax, step_out_in, xout_init_in, n_pts, yend_out, pos_out, vel_out, cnt_out, idid_out, tot_nfcn, tot_nstep, tot_naccpt, tot_nrejct);
    } else {
        simt8_dprkn12<2>(n_dith, y0_in, xend_in, rtol, atol, nmax, step_out_in, xout_init_in, n_pts, yend_out, pos_out, vel_out, cnt_out, idid_out, tot_nfcn, tot_nstep, tot_naccpt, tot_nrejct);
    }
}

}  // extern "C"
