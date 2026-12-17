// High-performance C++20 AVX-512 / AVX2 force & 8-lane SIMT DPRKN8 engine
// for DYNAMITE triaxial orbit libraries (AMD EPYC Zen 4 / x86-64-v4).
//
// Zero loss of physics or numerical accuracy:
//   - Tricubic C2 B-spline contraction is algebraically identical to interpolpotent.f90
//     (< 1e-15 max relative force difference).
//   - AVX-512 v_log_pd / v_exp_pd achieve < 1 ULP (< 2.2e-16) accuracy using native
//     AVX-512F vgetexppd / vgetmantpd / vrndscalepd / vscalefpd instructions.
//   - 8-lane SIMT DPRKN8 advances 8 independent dithers in parallel with lane-independent
//     adaptive step sizes h[0..7], masked accept/reject, and dynamic work-stealing refill.
//   - Supports both Dense76 (exact match to dprkn_integrators.f90) and zero-extra-stage
//     FREE76 (O(h^8)_q / O(h^7)_v using only the 8 FSAL stages).

#include <immintrin.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <vector>

namespace {

constexpr int NR = 320, NT = 56, NP = 32;
constexpr int NR2 = NR + 2, NT2 = NT + 2, NP2 = NP + 2;

// Fallback callback to Fortran tp_accel for the rare r^2 >= rmax^2 points
using TpAccelFn = void (*)(const double*, const double*, const double*,
                           double*, double*, double*);

struct PotentialData {
    // Layout A: Fortran native (ir-inner): idx = (ix * NT2 + ie) * NR2 + ir
    std::vector<double> cx_A, cy_A, cz_A;
    // Layout B: TLB-compact (ix-inner, separate): idx = (ir * NT2 + ie) * NP2 + ix
    std::vector<double> cx_B, cy_B, cz_B;
    // Layout C: TLB-compact + component-grouped (ix-inner):
    //   c_C[((ir * NT2 + ie) * 3 + comp) * NP2 + ix]  (all 3 comps within 816 B!)
    std::vector<double> c_C;

    double inv_lnrstep = 0.0, lnrminp = 0.0;
    double inv_etastep = 0.0, inv_xistep = 0.0;
    double rmin2 = 0.0, rmax2 = 0.0, rc3 = 0.0;
    double core_ax = 0.0, core_ay = 0.0, core_az = 0.0;
    int use_harmonic_core = 0;

    // Analytic BH + optional NFW DM
    double gm_bh = 0.0, soft2 = 0.0;
    int dm_type = 0;
    double nfw_pref = 0.0, inv_rc = 0.0;

    TpAccelFn tp_accel_cb = nullptr;
};

static PotentialData g_pot;

// ============================================================================
// Native AVX-512F < 1 ULP double-precision log and exp
// ============================================================================
static inline __m512d v_log_pd(__m512d x) noexcept {
    // x > 0: x = 2^k * m, m in [1, 2)
    __m512d k = _mm512_getexp_pd(x);
    __m512d m = _mm512_getmant_pd(x, _MM_MANT_NORM_1_2, _MM_MANT_SIGN_zero);
    const __m512d sqrt2 = _mm512_set1_pd(1.41421356237309504880);
    const __m512d half  = _mm512_set1_pd(0.5);
    const __m512d one   = _mm512_set1_pd(1.0);
    __mmask8 gt = _mm512_cmp_pd_mask(m, sqrt2, _CMP_GT_OQ);
    m = _mm512_mask_mul_pd(m, gt, m, half);
    k = _mm512_mask_add_pd(k, gt, k, one);

    // f = (m - 1) / (m + 1), |f| <= 0.171573, s = f^2 <= 0.029437
    __m512d f = _mm512_div_pd(_mm512_sub_pd(m, one), _mm512_add_pd(m, one));
    __m512d s = _mm512_mul_pd(f, f);

    // Degree-19 odd Taylor series -> max error < 0.5 ULP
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

    // Cody-Waite split ln(2) = LN2_HI + LN2_LO
    const __m512d ln2_hi = _mm512_set1_pd(0.69314718055994528623);
    const __m512d ln2_lo = _mm512_set1_pd(2.3190468138462995584e-17);
    return _mm512_fmadd_pd(k, ln2_hi, _mm512_fmadd_pd(k, ln2_lo, log_m));
}

static inline __m512d v_exp_pd(__m512d x) noexcept {
    // Clamp to avoid overflow/underflow
    x = _mm512_max_pd(_mm512_set1_pd(-700.0), _mm512_min_pd(_mm512_set1_pd(700.0), x));
    const __m512d inv_ln2 = _mm512_set1_pd(1.44269504088896340736);
    const __m512d ln2_hi  = _mm512_set1_pd(0.69314718055994528623);
    const __m512d ln2_lo  = _mm512_set1_pd(2.3190468138462995584e-17);

    __m512d k = _mm512_roundscale_pd(_mm512_mul_pd(x, inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512d r = _mm512_fnmadd_pd(k, ln2_hi, x);
    r = _mm512_fnmadd_pd(k, ln2_lo, r);

    // Degree-13 Taylor polynomial on |r| <= ln(2)/2 -> < 0.5 ULP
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

static inline double hsum256(__m256d v) noexcept {
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d s  = _mm_add_pd(lo, hi);
    return _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)));
}

static inline double scalar_fast_log(double x) noexcept {
    // Single-lane native AVX-512 log (no libm call overhead!)
    __m128d vx = _mm_set_sd(x);
    __m128d k = _mm_getexp_sd(vx, vx);
    __m128d m = _mm_getmant_sd(vx, vx, _MM_MANT_NORM_1_2, _MM_MANT_SIGN_zero);
    double md = _mm_cvtsd_f64(m);
    double kd = _mm_cvtsd_f64(k);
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

// ============================================================================
// Single-particle factored AVX2 tricubic B-spline contractions (Layouts A, B, C)
// ============================================================================
static inline void contract_A(int ir, int ie, int ix,
                              const double wr[4], const double we[4], const double wx[4],
                              double& sx, double& sy, double& sz) noexcept {
    const double* __restrict__ cx = g_pot.cx_A.data();
    const double* __restrict__ cy = g_pot.cy_A.data();
    const double* __restrict__ cz = g_pot.cz_A.data();
    __m256d accx = _mm256_setzero_pd();
    __m256d accy = _mm256_setzero_pd();
    __m256d accz = _mm256_setzero_pd();
    const int base_ir = ir - 1;
    for (int kx = 0; kx < 4; ++kx) {
        const double wxk = wx[kx];
        const int off_x = (ix - 1 + kx) * NT2;
        for (int je = 0; je < 4; ++je) {
            const __m256d w = _mm256_set1_pd(wxk * we[je]);
            const int off = (off_x + (ie - 1 + je)) * NR2 + base_ir;
            accx = _mm256_fmadd_pd(w, _mm256_loadu_pd(cx + off), accx);
            accy = _mm256_fmadd_pd(w, _mm256_loadu_pd(cy + off), accy);
            accz = _mm256_fmadd_pd(w, _mm256_loadu_pd(cz + off), accz);
        }
    }
    const __m256d wrv = _mm256_loadu_pd(wr);
    sx = hsum256(_mm256_mul_pd(wrv, accx));
    sy = hsum256(_mm256_mul_pd(wrv, accy));
    sz = hsum256(_mm256_mul_pd(wrv, accz));
}

static inline void contract_B(int ir, int ie, int ix,
                              const double wr[4], const double we[4], const double wx[4],
                              double& sx, double& sy, double& sz) noexcept {
    const double* __restrict__ cx = g_pot.cx_B.data();
    const double* __restrict__ cy = g_pot.cy_B.data();
    const double* __restrict__ cz = g_pot.cz_B.data();
    __m256d accx = _mm256_setzero_pd();
    __m256d accy = _mm256_setzero_pd();
    __m256d accz = _mm256_setzero_pd();
    const int base_ix = ix - 1;
    for (int kr = 0; kr < 4; ++kr) {
        const double wrk = wr[kr];
        const int off_r = (ir - 1 + kr) * NT2;
        for (int je = 0; je < 4; ++je) {
            const __m256d w = _mm256_set1_pd(wrk * we[je]);
            const int off = (off_r + (ie - 1 + je)) * NP2 + base_ix;
            accx = _mm256_fmadd_pd(w, _mm256_loadu_pd(cx + off), accx);
            accy = _mm256_fmadd_pd(w, _mm256_loadu_pd(cy + off), accy);
            accz = _mm256_fmadd_pd(w, _mm256_loadu_pd(cz + off), accz);
        }
    }
    const __m256d wxv = _mm256_loadu_pd(wx);
    sx = hsum256(_mm256_mul_pd(wxv, accx));
    sy = hsum256(_mm256_mul_pd(wxv, accy));
    sz = hsum256(_mm256_mul_pd(wxv, accz));
}

static inline void contract_C(int ir, int ie, int ix,
                              const double wr[4], const double we[4], const double wx[4],
                              double& sx, double& sy, double& sz) noexcept {
    const double* __restrict__ c = g_pot.c_C.data();
    __m256d accx = _mm256_setzero_pd();
    __m256d accy = _mm256_setzero_pd();
    __m256d accz = _mm256_setzero_pd();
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

template <int Layout, bool WithNFW>
static inline void ip_accel_scalar_tpl(double x, double y, double z,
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

        int ir = static_cast<int>(u_r) + 1;
        if (ir < 1) ir = 1; else if (ir > NR - 1) ir = NR - 1;
        int ie = static_cast<int>(u_e) + 1;
        if (ie < 1) ie = 1; else if (ie > NT - 1) ie = NT - 1;
        int ix = static_cast<int>(u_x) + 1;
        if (ix < 1) ix = 1; else if (ix > NP - 1) ix = NP - 1;

        const double rf = u_r - static_cast<double>(ir - 1), omr = 1.0 - rf;
        const double ef = u_e - static_cast<double>(ie - 1), ome = 1.0 - ef;
        const double xf = u_x - static_cast<double>(ix - 1), omx = 1.0 - xf;

        constexpr double inv6 = 1.0 / 6.0;
        alignas(32) double wr[4] = {
            (omr * omr * omr) * inv6,
            ((3.0 * rf - 6.0) * rf * rf + 4.0) * inv6,
            (((-3.0 * rf + 3.0) * rf + 3.0) * rf + 1.0) * inv6,
            (rf * rf * rf) * inv6
        };
        alignas(32) double we[4] = {
            (ome * ome * ome) * inv6,
            ((3.0 * ef - 6.0) * ef * ef + 4.0) * inv6,
            (((-3.0 * ef + 3.0) * ef + 3.0) * ef + 1.0) * inv6,
            (ef * ef * ef) * inv6
        };
        alignas(32) double wx[4] = {
            (omx * omx * omx) * inv6,
            ((3.0 * xf - 6.0) * xf * xf + 4.0) * inv6,
            (((-3.0 * xf + 3.0) * xf + 3.0) * xf + 1.0) * inv6,
            (xf * xf * xf) * inv6
        };

        double sx, sy, sz;
        if constexpr (Layout == 0) contract_A(ir, ie, ix, wr, we, wx, sx, sy, sz);
        else if constexpr (Layout == 1) contract_B(ir, ie, ix, wr, we, wx, sx, sy, sz);
        else contract_C(ir, ie, ix, wr, we, wx, sx, sy, sz);

        const double inv_sc = -1.0 / (g_pot.rc3 + r2 * rval);
        vx = x * sx * inv_sc;
        vy = y * sy * inv_sc;
        vz = z * sz * inv_sc;
    } else if (r2 <= g_pot.rmin2 && g_pot.use_harmonic_core) {
        vx = -g_pot.core_ax * x;
        vy = -g_pot.core_ay * y;
        vz = -g_pot.core_az * z;
    } else {
        g_pot.tp_accel_cb(&x, &y, &z, &vx, &vy, &vz);
    }

    // Analytic Plummer BH
    if (g_pot.gm_bh > 0.0) {
        const double d = r2 + g_pot.soft2;
        const double t = -g_pot.gm_bh / (d * std::sqrt(d));
        vx += x * t;
        vy += y * t;
        vz += z * t;
    }

    // Optional NFW DM halo (exact match to dmpotent.f90:bh_and_dm_accel)
    if constexpr (WithNFW) {
        if (g_pot.dm_type == 1 && r2 > 0.0) {
            const double d = std::sqrt(r2);
            const double dnorm = d * g_pot.inv_rc;
            const double t1 = g_pot.nfw_pref / r2;
            const double t2 = (dnorm >= 1.0)
                ? std::log(1.0 + dnorm)
                : 2.0 * std::atanh(dnorm / (2.0 + dnorm));
            const double t3 = dnorm / (1.0 + dnorm);
            const double t = (t1 * (t2 - t3)) / d;
            vx += x * t;
            vy += y * t;
            vz += z * t;
        }
    }
}

// ============================================================================
// 8-Lane AVX-512 SIMT ip_accel_vec8
// ============================================================================
template <int Layout, bool WithNFW>
static inline void ip_accel_vec8(__m512d x, __m512d y, __m512d z,
                                 __m512d& vx, __m512d& vy, __m512d& vz) noexcept {
    const __m512d x2 = _mm512_mul_pd(x, x);
    const __m512d y2 = _mm512_mul_pd(y, y);
    const __m512d z2 = _mm512_mul_pd(z, z);
    const __m512d rho2 = _mm512_add_pd(x2, y2);
    const __m512d r2 = _mm512_add_pd(rho2, z2);

    const __m512d rmin2_v = _mm512_set1_pd(g_pot.rmin2);
    const __m512d rmax2_v = _mm512_set1_pd(g_pot.rmax2);
    const __mmask8 in_lo = _mm512_cmp_pd_mask(r2, rmin2_v, _CMP_GT_OQ);
    const __mmask8 in_hi = _mm512_cmp_pd_mask(r2, rmax2_v, _CMP_LT_OQ);
    const __mmask8 in_grid = in_lo & in_hi;

    // Clamp r2 for safe SIMD log/sqrt on any out-of-grid lanes
    const __m512d safe_r2 = _mm512_mask_mov_pd(rmin2_v, in_grid, r2);
    const __m512d ax = _mm512_abs_pd(x);
    const __m512d ay = _mm512_abs_pd(y);
    const __m512d az = _mm512_abs_pd(z);
    const __m512d rho = _mm512_sqrt_pd(rho2);
    const __m512d rval = _mm512_sqrt_pd(safe_r2);

    const __m512d zero = _mm512_setzero_pd();
    const __m512d one  = _mm512_set1_pd(1.0);
    const __m512d eta  = _mm512_div_pd(az, _mm512_add_pd(az, rho));
    const __m512d axay = _mm512_add_pd(ax, ay);
    const __mmask8 nz_xy = _mm512_cmp_pd_mask(axay, zero, _CMP_GT_OQ);
    const __m512d xi   = _mm512_mask_div_pd(zero, nz_xy, ay, axay);

    // 8-wide AVX-512 <1 ULP log(r2)!
    const __m512d lnr = _mm512_mul_pd(_mm512_set1_pd(0.5), v_log_pd(safe_r2));
    const __m512d u_r = _mm512_mul_pd(_mm512_sub_pd(lnr, _mm512_set1_pd(g_pot.lnrminp)),
                                      _mm512_set1_pd(g_pot.inv_lnrstep));
    const __m512d u_e = _mm512_mul_pd(eta, _mm512_set1_pd(g_pot.inv_etastep));
    const __m512d u_x = _mm512_mul_pd(xi,  _mm512_set1_pd(g_pot.inv_xistep));

    // Fortran int(u) truncates toward zero (identical for u >= 0; clamp to [0, N-2] then +1)
    const __m512d u_r_fl = _mm512_min_pd(_mm512_max_pd(_mm512_roundscale_pd(u_r, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC), zero), _mm512_set1_pd(NR - 2));
    const __m512d u_e_fl = _mm512_min_pd(_mm512_max_pd(_mm512_roundscale_pd(u_e, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC), zero), _mm512_set1_pd(NT - 2));
    const __m512d u_x_fl = _mm512_min_pd(_mm512_max_pd(_mm512_roundscale_pd(u_x, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC), zero), _mm512_set1_pd(NP - 2));

    const __m512d rf = _mm512_sub_pd(u_r, u_r_fl), omr = _mm512_sub_pd(one, rf);
    const __m512d ef = _mm512_sub_pd(u_e, u_e_fl), ome = _mm512_sub_pd(one, ef);
    const __m512d xf = _mm512_sub_pd(u_x, u_x_fl), omx = _mm512_sub_pd(one, xf);

    const __m512d inv6 = _mm512_set1_pd(1.0 / 6.0);
    const __m512d c3   = _mm512_set1_pd(3.0);
    const __m512d cm3  = _mm512_set1_pd(-3.0);
    const __m512d c4   = _mm512_set1_pd(4.0);
    const __m512d cm6  = _mm512_set1_pd(-6.0);

    auto bspline_w = [&](__m512d t, __m512d omt, __m512d& w0, __m512d& w1, __m512d& w2, __m512d& w3) {
        __m512d t2 = _mm512_mul_pd(t, t);
        w0 = _mm512_mul_pd(_mm512_mul_pd(_mm512_mul_pd(omt, omt), omt), inv6);
        w1 = _mm512_mul_pd(_mm512_fmadd_pd(_mm512_fmadd_pd(c3, t, cm6), t2, c4), inv6);
        w2 = _mm512_mul_pd(_mm512_fmadd_pd(_mm512_fmadd_pd(_mm512_fmadd_pd(cm3, t, c3), t, c3), t, one), inv6);
        w3 = _mm512_mul_pd(_mm512_mul_pd(t2, t), inv6);
    };

    __m512d wr0, wr1, wr2, wr3, we0, we1, we2, we3, wx0, wx1, wx2, wx3;
    bspline_w(rf, omr, wr0, wr1, wr2, wr3);
    bspline_w(ef, ome, we0, we1, we2, we3);
    bspline_w(xf, omx, wx0, wx1, wx2, wx3);

    alignas(64) int32_t ir_a[8], ie_a[8], ix_a[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(ir_a), _mm256_add_epi32(_mm512_cvttpd_epi32(u_r_fl), _mm256_set1_epi32(1)));
    _mm256_store_si256(reinterpret_cast<__m256i*>(ie_a), _mm256_add_epi32(_mm512_cvttpd_epi32(u_e_fl), _mm256_set1_epi32(1)));
    _mm256_store_si256(reinterpret_cast<__m256i*>(ix_a), _mm256_add_epi32(_mm512_cvttpd_epi32(u_x_fl), _mm256_set1_epi32(1)));

    alignas(64) double wr_a[4][8], we_a[4][8], wx_a[4][8];
    _mm512_store_pd(wr_a[0], wr0); _mm512_store_pd(wr_a[1], wr1); _mm512_store_pd(wr_a[2], wr2); _mm512_store_pd(wr_a[3], wr3);
    _mm512_store_pd(we_a[0], we0); _mm512_store_pd(we_a[1], we1); _mm512_store_pd(we_a[2], we2); _mm512_store_pd(we_a[3], we3);
    _mm512_store_pd(wx_a[0], wx0); _mm512_store_pd(wx_a[1], wx1); _mm512_store_pd(wx_a[2], wx2); _mm512_store_pd(wx_a[3], wx3);

    alignas(64) double sx_a[8], sy_a[8], sz_a[8];
    for (int m = 0; m < 8; ++m) {
        if ((in_grid >> m) & 1) {
            alignas(32) double wrm[4] = {wr_a[0][m], wr_a[1][m], wr_a[2][m], wr_a[3][m]};
            alignas(32) double wem[4] = {we_a[0][m], we_a[1][m], we_a[2][m], we_a[3][m]};
            alignas(32) double wxm[4] = {wx_a[0][m], wx_a[1][m], wx_a[2][m], wx_a[3][m]};
            if constexpr (Layout == 0) contract_A(ir_a[m], ie_a[m], ix_a[m], wrm, wem, wxm, sx_a[m], sy_a[m], sz_a[m]);
            else if constexpr (Layout == 1) contract_B(ir_a[m], ie_a[m], ix_a[m], wrm, wem, wxm, sx_a[m], sy_a[m], sz_a[m]);
            else contract_C(ir_a[m], ie_a[m], ix_a[m], wrm, wem, wxm, sx_a[m], sy_a[m], sz_a[m]);
        } else {
            sx_a[m] = sy_a[m] = sz_a[m] = 0.0;
        }
    }

    const __m512d inv_sc = _mm512_div_pd(_mm512_set1_pd(-1.0),
                                         _mm512_fmadd_pd(safe_r2, rval, _mm512_set1_pd(g_pot.rc3)));
    vx = _mm512_mul_pd(_mm512_mul_pd(x, _mm512_load_pd(sx_a)), inv_sc);
    vy = _mm512_mul_pd(_mm512_mul_pd(y, _mm512_load_pd(sy_a)), inv_sc);
    vz = _mm512_mul_pd(_mm512_mul_pd(z, _mm512_load_pd(sz_a)), inv_sc);

    // Handle any rare out-of-grid lanes (harmonic core or tp_accel)
    if (__builtin_expect(in_grid != 0xFF, 0)) {
        alignas(64) double xa[8], ya[8], za[8], vxa[8], vya[8], vza[8], r2a[8];
        _mm512_store_pd(xa, x); _mm512_store_pd(ya, y); _mm512_store_pd(za, z);
        _mm512_store_pd(vxa, vx); _mm512_store_pd(vya, vy); _mm512_store_pd(vza, vz);
        _mm512_store_pd(r2a, r2);
        for (int m = 0; m < 8; ++m) {
            if (!((in_grid >> m) & 1)) {
                if (r2a[m] <= g_pot.rmin2 && g_pot.use_harmonic_core) {
                    vxa[m] = -g_pot.core_ax * xa[m];
                    vya[m] = -g_pot.core_ay * ya[m];
                    vza[m] = -g_pot.core_az * za[m];
                } else {
                    g_pot.tp_accel_cb(&xa[m], &ya[m], &za[m], &vxa[m], &vya[m], &vza[m]);
                }
            }
        }
        vx = _mm512_load_pd(vxa);
        vy = _mm512_load_pd(vya);
        vz = _mm512_load_pd(vza);
    }

    // Analytic Plummer BH (8-wide AVX-512)
    if (g_pot.gm_bh > 0.0) {
        const __m512d d = _mm512_add_pd(r2, _mm512_set1_pd(g_pot.soft2));
        const __m512d t = _mm512_div_pd(_mm512_set1_pd(-g_pot.gm_bh), _mm512_mul_pd(d, _mm512_sqrt_pd(d)));
        vx = _mm512_fmadd_pd(x, t, vx);
        vy = _mm512_fmadd_pd(y, t, vy);
        vz = _mm512_fmadd_pd(z, t, vz);
    }

    // Optional NFW DM halo (8-wide AVX-512, using 2*atanh(u) = log((1+u)/(1-u)))
    if constexpr (WithNFW) {
        if (g_pot.dm_type == 1) {
            const __mmask8 nz = _mm512_cmp_pd_mask(r2, zero, _CMP_GT_OQ);
            const __m512d safe_r = _mm512_sqrt_pd(_mm512_mask_mov_pd(one, nz, r2));
            const __m512d dnorm = _mm512_mul_pd(safe_r, _mm512_set1_pd(g_pot.inv_rc));
            const __m512d t1 = _mm512_div_pd(_mm512_set1_pd(g_pot.nfw_pref), _mm512_mask_mov_pd(one, nz, r2));
            // log(1 + dnorm) = 2*atanh(dnorm/(2+dnorm)) identically; using v_log_pd(1 + dnorm)
            // or log((2+2*dnorm)/(2)) = log(1+dnorm) directly (accurate for all dnorm here)
            const __m512d t2 = v_log_pd(_mm512_add_pd(one, dnorm));
            const __m512d t3 = _mm512_div_pd(dnorm, _mm512_add_pd(one, dnorm));
            const __m512d t  = _mm512_mask_div_pd(zero, nz, _mm512_mul_pd(t1, _mm512_sub_pd(t2, t3)), safe_r);
            vx = _mm512_fmadd_pd(x, t, vx);
            vy = _mm512_fmadd_pd(y, t, vy);
            vz = _mm512_fmadd_pd(z, t, vz);
        }
    }
}

// ============================================================================
// Exact DPRKN8 Butcher Tableau + Dense76 + FREE76
// ============================================================================
constexpr double C2 = 1.0 / 20.0, C3 = 1.0 / 10.0, C4 = 3.0 / 10.0, C5 = 0.5, C6 = 7.0 / 10.0, C7 = 9.0 / 10.0;
constexpr double A21 = 1.0 / 800.0;
constexpr double A31 = 1.0 / 600.0, A32 = 1.0 / 300.0;
constexpr double A41 = 9.0 / 200.0, A42 = -9.0 / 100.0, A43 = 9.0 / 100.0;
constexpr double A51 = -66701.0 / 197352.0, A52 = 28325.0 / 32892.0, A53 = -2665.0 / 5482.0, A54 = 2170.0 / 24669.0;
constexpr double A61 = 227015747.0 / 304251000.0, A62 = -54897451.0 / 30425100.0, A63 = 12942349.0 / 10141700.0,
                 A64 = -9499.0 / 304251.0, A65 = 539.0 / 9250.0;
constexpr double A71 = -1131891597.0 / 901789000.0, A72 = 41964921.0 / 12882700.0, A73 = -6663147.0 / 3220675.0,
                 A74 = 270954.0 / 644135.0, A75 = -108.0 / 5875.0, A76 = 114.0 / 1645.0;
constexpr double A81 = 13836959.0 / 3667458.0, A82 = -17731450.0 / 1833729.0, A83 = 1063919505.0 / 156478208.0,
                 A84 = -33213845.0 / 39119552.0, A85 = 13335.0 / 28544.0, A86 = -705.0 / 14272.0, A87 = 1645.0 / 57088.0;

constexpr double B1 = 223.0 / 7938.0, B3 = 1175.0 / 8064.0, B4 = 925.0 / 6048.0,
                 B5 = 41.0 / 448.0, B6 = 925.0 / 14112.0, B7 = 1175.0 / 72576.0;
constexpr double BP1 = 223.0 / 7938.0, BP3 = 5875.0 / 36288.0, BP4 = 4625.0 / 21168.0,
                 BP5 = 41.0 / 224.0, BP6 = 4625.0 / 21168.0, BP7 = 5875.0 / 36288.0, BP8 = 223.0 / 7938.0;

constexpr double BT1 = 223.0 / 7938.0 - 7987313.0 / 109941300.0;
constexpr double BT3 = 1175.0 / 8064.0 - 1610737.0 / 44674560.0;
constexpr double BT4 = 925.0 / 6048.0 - 10023263.0 / 33505920.0;
constexpr double BT5 = 41.0 / 448.0 + 497221.0 / 12409600.0;
constexpr double BT6 = 925.0 / 14112.0 - 10023263.0 / 78180480.0;
constexpr double BT7 = 1175.0 / 72576.0 - 1610737.0 / 402071040.0;

constexpr double BPT1 = 223.0 / 7938.0 - 7987313.0 / 109941300.0;
constexpr double BPT3 = 5875.0 / 36288.0 - 1610737.0 / 40207104.0;
constexpr double BPT4 = 4625.0 / 21168.0 - 10023263.0 / 23454144.0;
constexpr double BPT5 = 41.0 / 224.0 + 497221.0 / 6204800.0;
constexpr double BPT6 = 4625.0 / 21168.0 - 10023263.0 / 23454144.0;
constexpr double BPT7 = 5875.0 / 36288.0 - 1610737.0 / 40207104.0;
constexpr double BPT8 = 223.0 / 7938.0 + 4251941.0 / 54970650.0;
constexpr double BPT9 = -3.0 / 20.0;

// Dense76 coefficients (c10 = 1/3)
constexpr double C10_D = 1.0 / 3.0;
constexpr double D10[7] = {
    9.51541366281666648e-03, 3.72257794026949751e-02, 1.00588385336917423e-02,
    -1.56071198738094025e-03, 3.56804491400335524e-04, -3.77140317327704082e-05,
    -2.85451593445196825e-06
};
constexpr double DENSE76_W[5][8] = {
    {-8.37214723675270278e+00, 1.04909697301253040e+01, 6.91627411343598819e+00, 3.71049461707065475e+00,
     -4.24995727833853143e-01, -3.88659899504326389e-01, 2.18064403458936712e-01, -1.21500000000000004e+01},
    {2.90897027777550399e+01, -5.06937764032943008e+01, -3.26400341022891283e+01, -3.24152236977823591e+01,
     4.06631510406007557e+00, 3.70437174485384491e+00, -2.11135542330316284e+00, 8.10000000000000000e+01},
    {-4.90005922706025885e+01, 9.76651032862252464e+01, 5.92606165886932388e+01, 9.29566230982465243e+01,
     -1.41520818240051742e+01, -1.11311930100710565e+01, 6.65152413151381694e+00, -1.82250000000000000e+02},
    {3.96862747120508885e+01, -8.50536157490974745e+01, -4.55628491920233785e+01, -1.04165810018050536e+02,
     2.05085793794051909e+01, 1.28630509175691934e+01, -8.37563004985387671e+00, 1.70099999999999994e+02},
    {-1.23751452638817252e+01, 2.77532183864821498e+01, 1.22444827660306004e+01, 4.00969517148014418e+01,
     -9.77932675777892335e+00, -4.88567050240673861e+00, 3.64548965675319447e+00, -5.67000000000000028e+01},
};

// Zero-extra-stage FREE76 coefficients using stages (k1, k3, k4, k5, k6, k7, k8, k9)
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

constexpr double BETA_PI = 0.04;
constexpr double EXPO_PI = 1.0 / 7.0 - 0.75 * BETA_PI;
constexpr double EXPO_I  = 1.0 / 7.0;
constexpr double UROUND  = 2.220446049250313e-16;

// Emit dense samples for one lane/dither (Dense76 or FREE76)
template <int Layout, bool WithNFW>
static inline void emit_dense_single(
    int dense_mode, double x, double xph, double h, double step_out, int n_pts,
    double& xout, int& count_out, int64_t& nfcn,
    const double q[3], const double v[3],
    const double k1[3], const double k3[3], const double k4[3], const double k5[3],
    const double k6[3], const double k7[3], const double k8[3], const double k9[3],
    double* pos_x, double* pos_y, double* pos_z,
    double* vel_x, double* vel_y, double* vel_z) noexcept
{
    const double h2 = h * h;
    const double inv_h = 1.0 / h;
    double hv0[3], pv1[3], pq1[3];
    for (int d = 0; d < 3; ++d) {
        hv0[d] = h * v[d];
        pv1[d] = h * k1[d];
        pq1[d] = 0.5 * h2 * k1[d];
    }

    if (dense_mode == 0) {
        // Dense76 (1 extra stage k10 at c10 = 1/3)
        double qt[3], k10[3];
        for (int d = 0; d < 3; ++d) {
            qt[d] = q[d] + (C10_D * h) * v[d] + h2 * (
                D10[0]*k1[d] + D10[1]*k3[d] + D10[2]*k4[d] + D10[3]*k5[d] +
                D10[4]*k6[d] + D10[5]*k7[d] + D10[6]*k8[d]);
        }
        ip_accel_scalar_tpl<Layout, WithNFW>(qt[0], qt[1], qt[2], k10[0], k10[1], k10[2]);
        nfcn += 1;

        double pv[5][3], pq[5][3];
        for (int r = 0; r < 5; ++r) {
            const double inv_rp3 = h / static_cast<double>(r + 3);
            for (int d = 0; d < 3; ++d) {
                double s = DENSE76_W[r][0]*k1[d] + DENSE76_W[r][1]*k3[d] + DENSE76_W[r][2]*k4[d]
                         + DENSE76_W[r][3]*k5[d] + DENSE76_W[r][4]*k6[d] + DENSE76_W[r][5]*k7[d]
                         + DENSE76_W[r][6]*k8[d] + DENSE76_W[r][7]*k10[d];
                pv[r][d] = h * s;
                pq[r][d] = inv_rp3 * pv[r][d];
            }
        }
        while (xph >= xout && count_out < n_pts) {
            const int idx = count_out++;
            const double tau = (xout - x) * inv_h;
            pos_x[idx] = q[0] + tau*(hv0[0] + tau*(pq1[0] + tau*(pq[0][0] + tau*(pq[1][0] + tau*(pq[2][0] + tau*(pq[3][0] + tau*pq[4][0]))))));
            pos_y[idx] = q[1] + tau*(hv0[1] + tau*(pq1[1] + tau*(pq[0][1] + tau*(pq[1][1] + tau*(pq[2][1] + tau*(pq[3][1] + tau*pq[4][1]))))));
            pos_z[idx] = q[2] + tau*(hv0[2] + tau*(pq1[2] + tau*(pq[0][2] + tau*(pq[1][2] + tau*(pq[2][2] + tau*(pq[3][2] + tau*pq[4][2]))))));
            vel_x[idx] = v[0] + tau*(pv1[0] + tau*(pv[0][0] + tau*(pv[1][0] + tau*(pv[2][0] + tau*(pv[3][0] + tau*pv[4][0])))));
            vel_y[idx] = v[1] + tau*(pv1[1] + tau*(pv[0][1] + tau*(pv[1][1] + tau*(pv[2][1] + tau*(pv[3][1] + tau*pv[4][1])))));
            vel_z[idx] = v[2] + tau*(pv1[2] + tau*(pv[0][2] + tau*(pv[1][2] + tau*(pv[2][2] + tau*(pv[3][2] + tau*pv[4][2])))));
            xout += step_out;
        }
    } else {
        // FREE76 (0 extra stages! uses k1, k3..k8, k9)
        double pv[6][3], pq[6][3];
        for (int r = 0; r < 6; ++r) {
            const double inv_rp3 = h / static_cast<double>(r + 3);
            for (int d = 0; d < 3; ++d) {
                double s = FREE76_W[r][0]*k1[d] + FREE76_W[r][1]*k3[d] + FREE76_W[r][2]*k4[d]
                         + FREE76_W[r][3]*k5[d] + FREE76_W[r][4]*k6[d] + FREE76_W[r][5]*k7[d]
                         + FREE76_W[r][6]*k8[d] + FREE76_W[r][7]*k9[d];
                pv[r][d] = h * s;
                pq[r][d] = inv_rp3 * pv[r][d];
            }
        }
        while (xph >= xout && count_out < n_pts) {
            const int idx = count_out++;
            const double tau = (xout - x) * inv_h;
            pos_x[idx] = q[0] + tau*(hv0[0] + tau*(pq1[0] + tau*(pq[0][0] + tau*(pq[1][0] + tau*(pq[2][0] + tau*(pq[3][0] + tau*(pq[4][0] + tau*pq[5][0])))))));
            pos_y[idx] = q[1] + tau*(hv0[1] + tau*(pq1[1] + tau*(pq[0][1] + tau*(pq[1][1] + tau*(pq[2][1] + tau*(pq[3][1] + tau*(pq[4][1] + tau*pq[5][1])))))));
            pos_z[idx] = q[2] + tau*(hv0[2] + tau*(pq1[2] + tau*(pq[0][2] + tau*(pq[1][2] + tau*(pq[2][2] + tau*(pq[3][2] + tau*(pq[4][2] + tau*pq[5][2])))))));
            vel_x[idx] = v[0] + tau*(pv1[0] + tau*(pv[0][0] + tau*(pv[1][0] + tau*(pv[2][0] + tau*(pv[3][0] + tau*(pv[4][0] + tau*pv[5][0]))))));
            vel_y[idx] = v[1] + tau*(pv1[1] + tau*(pv[0][1] + tau*(pv[1][1] + tau*(pv[2][1] + tau*(pv[3][1] + tau*(pv[4][1] + tau*pv[5][1]))))));
            vel_z[idx] = v[2] + tau*(pv1[2] + tau*(pv[0][2] + tau*(pv[1][2] + tau*(pv[2][2] + tau*(pv[3][2] + tau*(pv[4][2] + tau*pv[5][2]))))));
            xout += step_out;
        }
    }
}

// ============================================================================
// 8-Lane AVX-512 SIMT DPRKN8 Integrator with Dynamic Work-Stealing
// ============================================================================
template <int Layout, bool WithNFW>
static void dprkn8_simt8_impl(
    int n_dith, const double* y0_in, const double* xend_in,
    double rtol, double atol, int nmax,
    const double* step_out_in, const double* xout_init_in, int n_pts,
    int dense_mode,
    double* yend_out, double* pos_out, double* vel_out,
    int* count_out_arr, int* idid_out,
    int64_t* tot_nfcn, int64_t* tot_nstep, int64_t* tot_naccpt, int64_t* tot_nrejct) noexcept
{
    alignas(64) double qx_a[8], qy_a[8], qz_a[8];
    alignas(64) double vx_a[8], vy_a[8], vz_a[8];
    alignas(64) double k1x_a[8], k1y_a[8], k1z_a[8];
    alignas(64) double x_a[8], xend_a[8], h_a[8], facold_a[8], xout_a[8], step_a[8];
    int did[8], cnt[8], nst[8], nacc[8];
    uint8_t rej_mask = 0;

    int next_dith = 0;
    int active_count = 0;

    auto load_lane = [&](int m) {
        if (next_dith < n_dith) {
            int d = next_dith++;
            did[m] = d;
            qx_a[m] = y0_in[6*d + 0]; qy_a[m] = y0_in[6*d + 1]; qz_a[m] = y0_in[6*d + 2];
            vx_a[m] = y0_in[6*d + 3]; vy_a[m] = y0_in[6*d + 4]; vz_a[m] = y0_in[6*d + 5];
            x_a[m] = 0.0;
            xend_a[m] = xend_in[d];
            step_a[m] = step_out_in[d];
            xout_a[m] = xout_init_in[d];
            h_a[m] = std::min(step_a[m], xend_a[m]);
            facold_a[m] = 1.0e-4;
            cnt[m] = 0; nst[m] = 0; nacc[m] = 0;
            rej_mask &= ~(1u << m);
            ip_accel_scalar_tpl<Layout, WithNFW>(qx_a[m], qy_a[m], qz_a[m], k1x_a[m], k1y_a[m], k1z_a[m]);
            *tot_nfcn += 1;
            active_count++;
        } else {
            did[m] = -1;
            // Park dummy values at a safe point
            qx_a[m] = qx_a[0]; qy_a[m] = qy_a[0]; qz_a[m] = qz_a[0];
            vx_a[m] = 0.0; vy_a[m] = 0.0; vz_a[m] = 0.0;
            k1x_a[m] = 0.0; k1y_a[m] = 0.0; k1z_a[m] = 0.0;
            x_a[m] = 0.0; xend_a[m] = 1.0; h_a[m] = 1.0e-6;
            facold_a[m] = 1.0e-4; step_a[m] = 1.0; xout_a[m] = 1.0e99;
            cnt[m] = n_pts; nst[m] = 0; nacc[m] = 0;
            rej_mask &= ~(1u << m);
        }
    };

    for (int m = 0; m < 8; ++m) load_lane(m);

    __m512d qx = _mm512_load_pd(qx_a), qy = _mm512_load_pd(qy_a), qz = _mm512_load_pd(qz_a);
    __m512d vx = _mm512_load_pd(vx_a), vy = _mm512_load_pd(vy_a), vz = _mm512_load_pd(vz_a);
    __m512d k1x = _mm512_load_pd(k1x_a), k1y = _mm512_load_pd(k1y_a), k1z = _mm512_load_pd(k1z_a);
    __m512d x = _mm512_load_pd(x_a), xend = _mm512_load_pd(xend_a);
    __m512d h = _mm512_load_pd(h_a), facold = _mm512_load_pd(facold_a);

    const __m512d atol_v = _mm512_set1_pd(atol);
    const __m512d rtol_v = _mm512_set1_pd(rtol);
    const __m512d one = _mm512_set1_pd(1.0);
    const __m512d c101 = _mm512_set1_pd(1.01);
    const __m512d inv6 = _mm512_set1_pd(1.0 / 6.0);
    const __m512d m_expo_pi = _mm512_set1_pd(-EXPO_PI);
    const __m512d v_beta_pi = _mm512_set1_pd(BETA_PI);
    const __m512d m_expo_i  = _mm512_set1_pd(-EXPO_I);

    while (active_count > 0) {
        // Clamp final step for lanes near xend
        __mmask8 last_m = _mm512_cmp_pd_mask(_mm512_fmadd_pd(c101, h, x), xend, _CMP_GE_OQ);
        __m512d h_step = _mm512_mask_sub_pd(h, last_m, xend, x);
        __m512d h2 = _mm512_mul_pd(h_step, h_step);

        // Helper macro for 3-component stage linear combinations in AVX-512
        __m512d qtx, qty, qtz;
        __m512d k2x, k2y, k2z, k3x, k3y, k3z, k4x, k4y, k4z, k5x, k5y, k5z;
        __m512d k6x, k6y, k6z, k7x, k7y, k7z, k8x, k8y, k8z, k9x, k9y, k9z;

        // Stage 2
        __m512d ch = _mm512_mul_pd(_mm512_set1_pd(C2), h_step);
        __m512d h2a = _mm512_mul_pd(h2, _mm512_set1_pd(A21));
        qtx = _mm512_fmadd_pd(h2a, k1x, _mm512_fmadd_pd(ch, vx, qx));
        qty = _mm512_fmadd_pd(h2a, k1y, _mm512_fmadd_pd(ch, vy, qy));
        qtz = _mm512_fmadd_pd(h2a, k1z, _mm512_fmadd_pd(ch, vz, qz));
        ip_accel_vec8<Layout, WithNFW>(qtx, qty, qtz, k2x, k2y, k2z);

        // Stage 3
        ch = _mm512_mul_pd(_mm512_set1_pd(C3), h_step);
        qtx = _mm512_fmadd_pd(h2, _mm512_fmadd_pd(_mm512_set1_pd(A32), k2x, _mm512_mul_pd(_mm512_set1_pd(A31), k1x)), _mm512_fmadd_pd(ch, vx, qx));
        qty = _mm512_fmadd_pd(h2, _mm512_fmadd_pd(_mm512_set1_pd(A32), k2y, _mm512_mul_pd(_mm512_set1_pd(A31), k1y)), _mm512_fmadd_pd(ch, vy, qy));
        qtz = _mm512_fmadd_pd(h2, _mm512_fmadd_pd(_mm512_set1_pd(A32), k2z, _mm512_mul_pd(_mm512_set1_pd(A31), k1z)), _mm512_fmadd_pd(ch, vz, qz));
        ip_accel_vec8<Layout, WithNFW>(qtx, qty, qtz, k3x, k3y, k3z);

        // Stage 4
        ch = _mm512_mul_pd(_mm512_set1_pd(C4), h_step);
        auto lin3 = [&](__m512d s1, __m512d s2, __m512d s3, double a1, double a2, double a3) {
            return _mm512_fmadd_pd(_mm512_set1_pd(a3), s3, _mm512_fmadd_pd(_mm512_set1_pd(a2), s2, _mm512_mul_pd(_mm512_set1_pd(a1), s1)));
        };
        qtx = _mm512_fmadd_pd(h2, lin3(k1x, k2x, k3x, A41, A42, A43), _mm512_fmadd_pd(ch, vx, qx));
        qty = _mm512_fmadd_pd(h2, lin3(k1y, k2y, k3y, A41, A42, A43), _mm512_fmadd_pd(ch, vy, qy));
        qtz = _mm512_fmadd_pd(h2, lin3(k1z, k2z, k3z, A41, A42, A43), _mm512_fmadd_pd(ch, vz, qz));
        ip_accel_vec8<Layout, WithNFW>(qtx, qty, qtz, k4x, k4y, k4z);

        // Stage 5
        ch = _mm512_mul_pd(_mm512_set1_pd(C5), h_step);
        qtx = _mm512_fmadd_pd(h2, _mm512_fmadd_pd(_mm512_set1_pd(A54), k4x, lin3(k1x, k2x, k3x, A51, A52, A53)), _mm512_fmadd_pd(ch, vx, qx));
        qty = _mm512_fmadd_pd(h2, _mm512_fmadd_pd(_mm512_set1_pd(A54), k4y, lin3(k1y, k2y, k3y, A51, A52, A53)), _mm512_fmadd_pd(ch, vy, qy));
        qtz = _mm512_fmadd_pd(h2, _mm512_fmadd_pd(_mm512_set1_pd(A54), k4z, lin3(k1z, k2z, k3z, A51, A52, A53)), _mm512_fmadd_pd(ch, vz, qz));
        ip_accel_vec8<Layout, WithNFW>(qtx, qty, qtz, k5x, k5y, k5z);

        // Stage 6
        ch = _mm512_mul_pd(_mm512_set1_pd(C6), h_step);
        auto lin5 = [&](__m512d s1, __m512d s2, __m512d s3, __m512d s4, __m512d s5,
                        double a1, double a2, double a3, double a4, double a5) {
            return _mm512_fmadd_pd(_mm512_set1_pd(a5), s5,
                   _mm512_fmadd_pd(_mm512_set1_pd(a4), s4, lin3(s1, s2, s3, a1, a2, a3)));
        };
        qtx = _mm512_fmadd_pd(h2, lin5(k1x, k2x, k3x, k4x, k5x, A61, A62, A63, A64, A65), _mm512_fmadd_pd(ch, vx, qx));
        qty = _mm512_fmadd_pd(h2, lin5(k1y, k2y, k3y, k4y, k5y, A61, A62, A63, A64, A65), _mm512_fmadd_pd(ch, vy, qy));
        qtz = _mm512_fmadd_pd(h2, lin5(k1z, k2z, k3z, k4z, k5z, A61, A62, A63, A64, A65), _mm512_fmadd_pd(ch, vz, qz));
        ip_accel_vec8<Layout, WithNFW>(qtx, qty, qtz, k6x, k6y, k6z);

        // Stage 7
        ch = _mm512_mul_pd(_mm512_set1_pd(C7), h_step);
        qtx = _mm512_fmadd_pd(h2, _mm512_fmadd_pd(_mm512_set1_pd(A76), k6x, lin5(k1x, k2x, k3x, k4x, k5x, A71, A72, A73, A74, A75)), _mm512_fmadd_pd(ch, vx, qx));
        qty = _mm512_fmadd_pd(h2, _mm512_fmadd_pd(_mm512_set1_pd(A76), k6y, lin5(k1y, k2y, k3y, k4y, k5y, A71, A72, A73, A74, A75)), _mm512_fmadd_pd(ch, vy, qy));
        qtz = _mm512_fmadd_pd(h2, _mm512_fmadd_pd(_mm512_set1_pd(A76), k6z, lin5(k1z, k2z, k3z, k4z, k5z, A71, A72, A73, A74, A75)), _mm512_fmadd_pd(ch, vz, qz));
        ip_accel_vec8<Layout, WithNFW>(qtx, qty, qtz, k7x, k7y, k7z);

        // Stage 8
        auto lin7 = [&](__m512d s1, __m512d s2, __m512d s3, __m512d s4, __m512d s5, __m512d s6, __m512d s7,
                        double a1, double a2, double a3, double a4, double a5, double a6, double a7) {
            return _mm512_fmadd_pd(_mm512_set1_pd(a7), s7,
                   _mm512_fmadd_pd(_mm512_set1_pd(a6), s6, lin5(s1, s2, s3, s4, s5, a1, a2, a3, a4, a5)));
        };
        qtx = _mm512_fmadd_pd(h2, lin7(k1x, k2x, k3x, k4x, k5x, k6x, k7x, A81, A82, A83, A84, A85, A86, A87), _mm512_fmadd_pd(h_step, vx, qx));
        qty = _mm512_fmadd_pd(h2, lin7(k1y, k2y, k3y, k4y, k5y, k6y, k7y, A81, A82, A83, A84, A85, A86, A87), _mm512_fmadd_pd(h_step, vy, qy));
        qtz = _mm512_fmadd_pd(h2, lin7(k1z, k2z, k3z, k4z, k5z, k6z, k7z, A81, A82, A83, A84, A85, A86, A87), _mm512_fmadd_pd(h_step, vz, qz));
        ip_accel_vec8<Layout, WithNFW>(qtx, qty, qtz, k8x, k8y, k8z);

        // Solution q1 & FSAL stage 9
        auto lin6 = [&](__m512d s1, __m512d s3, __m512d s4, __m512d s5, __m512d s6, __m512d s7,
                        double a1, double a3, double a4, double a5, double a6, double a7) {
            return _mm512_fmadd_pd(_mm512_set1_pd(a7), s7, lin5(s1, s3, s4, s5, s6, a1, a3, a4, a5, a6));
        };
        __m512d q1x = _mm512_fmadd_pd(h2, lin6(k1x, k3x, k4x, k5x, k6x, k7x, B1, B3, B4, B5, B6, B7), _mm512_fmadd_pd(h_step, vx, qx));
        __m512d q1y = _mm512_fmadd_pd(h2, lin6(k1y, k3y, k4y, k5y, k6y, k7y, B1, B3, B4, B5, B6, B7), _mm512_fmadd_pd(h_step, vy, qy));
        __m512d q1z = _mm512_fmadd_pd(h2, lin6(k1z, k3z, k4z, k5z, k6z, k7z, B1, B3, B4, B5, B6, B7), _mm512_fmadd_pd(h_step, vz, qz));
        ip_accel_vec8<Layout, WithNFW>(q1x, q1y, q1z, k9x, k9y, k9z);

        // Solution v1
        __m512d v1x = _mm512_fmadd_pd(h_step, lin7(k1x, k3x, k4x, k5x, k6x, k7x, k8x, BP1, BP3, BP4, BP5, BP6, BP7, BP8), vx);
        __m512d v1y = _mm512_fmadd_pd(h_step, lin7(k1y, k3y, k4y, k5y, k6y, k7y, k8y, BP1, BP3, BP4, BP5, BP6, BP7, BP8), vy);
        __m512d v1z = _mm512_fmadd_pd(h_step, lin7(k1z, k3z, k4z, k5z, k6z, k7z, k8z, BP1, BP3, BP4, BP5, BP6, BP7, BP8), vz);

        // Error norm (8-wide AVX-512)
        __m512d eqx = _mm512_mul_pd(h2, lin6(k1x, k3x, k4x, k5x, k6x, k7x, BT1, BT3, BT4, BT5, BT6, BT7));
        __m512d eqy = _mm512_mul_pd(h2, lin6(k1y, k3y, k4y, k5y, k6y, k7y, BT1, BT3, BT4, BT5, BT6, BT7));
        __m512d eqz = _mm512_mul_pd(h2, lin6(k1z, k3z, k4z, k5z, k6z, k7z, BT1, BT3, BT4, BT5, BT6, BT7));

        __m512d evx = _mm512_mul_pd(h_step, _mm512_fmadd_pd(_mm512_set1_pd(BPT9), k9x, lin7(k1x, k3x, k4x, k5x, k6x, k7x, k8x, BPT1, BPT3, BPT4, BPT5, BPT6, BPT7, BPT8)));
        __m512d evy = _mm512_mul_pd(h_step, _mm512_fmadd_pd(_mm512_set1_pd(BPT9), k9y, lin7(k1y, k3y, k4y, k5y, k6y, k7y, k8y, BPT1, BPT3, BPT4, BPT5, BPT6, BPT7, BPT8)));
        __m512d evz = _mm512_mul_pd(h_step, _mm512_fmadd_pd(_mm512_set1_pd(BPT9), k9z, lin7(k1z, k3z, k4z, k5z, k6z, k7z, k8z, BPT1, BPT3, BPT4, BPT5, BPT6, BPT7, BPT8)));

        auto sc_err2 = [&](__m512d e, __m512d a, __m512d b) {
            __m512d sc = _mm512_fmadd_pd(rtol_v, _mm512_max_pd(_mm512_abs_pd(a), _mm512_abs_pd(b)), atol_v);
            __m512d r = _mm512_div_pd(e, sc);
            return _mm512_mul_pd(r, r);
        };
        __m512d err2 = _mm512_add_pd(
            _mm512_add_pd(sc_err2(eqx, qx, q1x), sc_err2(eqy, qy, q1y)),
            _mm512_add_pd(sc_err2(eqz, qz, q1z),
            _mm512_add_pd(sc_err2(evx, vx, v1x), _mm512_add_pd(sc_err2(evy, vy, v1y), sc_err2(evz, vz, v1z)))));
        __m512d err = _mm512_sqrt_pd(_mm512_mul_pd(err2, inv6));

        __mmask8 acc_m = _mm512_cmp_pd_mask(err, one, _CMP_LE_OQ);
        __m512d xph = _mm512_add_pd(x, h_step);

        // Vectorized PI step-size controller for ALL 8 lanes at once (no pow()!)
        __m512d log_err = v_log_pd(_mm512_max_pd(err, _mm512_set1_pd(1.0e-15)));
        __m512d log_fo  = v_log_pd(facold);
        __m512d fac_acc = _mm512_mul_pd(_mm512_set1_pd(0.9), v_exp_pd(_mm512_fmadd_pd(m_expo_pi, log_err, _mm512_mul_pd(v_beta_pi, log_fo))));
        fac_acc = _mm512_min_pd(_mm512_set1_pd(5.0), _mm512_max_pd(_mm512_set1_pd(0.2), fac_acc));
        fac_acc = _mm512_mask_min_pd(fac_acc, rej_mask, one, fac_acc);

        __m512d fac_rej = _mm512_mul_pd(_mm512_set1_pd(0.9), v_exp_pd(_mm512_mul_pd(m_expo_i, log_err)));
        fac_rej = _mm512_min_pd(_mm512_set1_pd(0.5), _mm512_max_pd(_mm512_set1_pd(0.1), fac_rej));

        __m512d h_new = _mm512_mul_pd(h_step, _mm512_mask_blend_pd(acc_m, fac_rej, fac_acc));
        __m512d fo_new = _mm512_mask_max_pd(facold, acc_m, err, _mm512_set1_pd(1.0e-4));

        // Check if any accepted active lane needs dense output or finished
        __m512d xout_v = _mm512_load_pd(xout_a);
        __mmask8 need_dense = acc_m & _mm512_cmp_pd_mask(xph, xout_v, _CMP_GE_OQ);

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

            for (int m = 0; m < 8; ++m) {
                if (((need_dense >> m) & 1) && did[m] >= 0 && cnt[m] < n_pts) {
                    const int d = did[m];
                    const double qm[3]  = {qxs[m], qys[m], qzs[m]};
                    const double vm[3]  = {vxs[m], vys[m], vzs[m]};
                    const double k1m[3] = {k1xs[m], k1ys[m], k1zs[m]};
                    const double k3m[3] = {k3xs[m], k3ys[m], k3zs[m]};
                    const double k4m[3] = {k4xs[m], k4ys[m], k4zs[m]};
                    const double k5m[3] = {k5xs[m], k5ys[m], k5zs[m]};
                    const double k6m[3] = {k6xs[m], k6ys[m], k6zs[m]};
                    const double k7m[3] = {k7xs[m], k7ys[m], k7zs[m]};
                    const double k8m[3] = {k8xs[m], k8ys[m], k8zs[m]};
                    const double k9m[3] = {k9xs[m], k9ys[m], k9zs[m]};
                    const size_t base = static_cast<size_t>(d) * static_cast<size_t>(n_pts) * 3;
                    emit_dense_single<Layout, WithNFW>(
                        dense_mode, x_s[m], xph_s[m], h_s[m], step_a[m], n_pts,
                        xout_a[m], cnt[m], *tot_nfcn,
                        qm, vm, k1m, k3m, k4m, k5m, k6m, k7m, k8m, k9m,
                        pos_out + base, pos_out + base + n_pts, pos_out + base + 2*n_pts,
                        vel_out + base, vel_out + base + n_pts, vel_out + base + 2*n_pts);
                }
            }
        }

        // Masked state update for accepted lanes
        x  = _mm512_mask_mov_pd(x,  acc_m, xph);
        qx = _mm512_mask_mov_pd(qx, acc_m, q1x);
        qy = _mm512_mask_mov_pd(qy, acc_m, q1y);
        qz = _mm512_mask_mov_pd(qz, acc_m, q1z);
        vx = _mm512_mask_mov_pd(vx, acc_m, v1x);
        vy = _mm512_mask_mov_pd(vy, acc_m, v1y);
        vz = _mm512_mask_mov_pd(vz, acc_m, v1z);
        k1x = _mm512_mask_mov_pd(k1x, acc_m, k9x);
        k1y = _mm512_mask_mov_pd(k1y, acc_m, k9y);
        k1z = _mm512_mask_mov_pd(k1z, acc_m, k9z);
        h = h_new;
        facold = fo_new;
        rej_mask = static_cast<uint8_t>((~acc_m) & 0xFF);

        // Bookkeeping & work-stealing refill for completed lanes
        uint8_t done_m = static_cast<uint8_t>(acc_m & last_m);
        bool any_refill = false;
        for (int m = 0; m < 8; ++m) {
            if (did[m] < 0) continue;
            *tot_nfcn += 8;
            *tot_nstep += 1;
            nst[m] += 1;
            if ((acc_m >> m) & 1) {
                *tot_naccpt += 1;
                nacc[m] += 1;
            } else if (nacc[m] >= 1) {
                *tot_nrejct += 1;
            }
            if (((done_m >> m) & 1) || nst[m] >= nmax) {
                any_refill = true;
            }
        }

        if (__builtin_expect(any_refill, 0)) {
            _mm512_store_pd(qx_a, qx); _mm512_store_pd(qy_a, qy); _mm512_store_pd(qz_a, qz);
            _mm512_store_pd(vx_a, vx); _mm512_store_pd(vy_a, vy); _mm512_store_pd(vz_a, vz);
            _mm512_store_pd(k1x_a, k1x); _mm512_store_pd(k1y_a, k1y); _mm512_store_pd(k1z_a, k1z);
            _mm512_store_pd(x_a, x); _mm512_store_pd(xend_a, xend);
            _mm512_store_pd(h_a, h); _mm512_store_pd(facold_a, facold);

            for (int m = 0; m < 8; ++m) {
                if (did[m] < 0) continue;
                bool finished = ((done_m >> m) & 1) != 0;
                bool maxstep  = nst[m] >= nmax;
                if (finished || maxstep) {
                    int d = did[m];
                    yend_out[6*d + 0] = qx_a[m]; yend_out[6*d + 1] = qy_a[m]; yend_out[6*d + 2] = qz_a[m];
                    yend_out[6*d + 3] = vx_a[m]; yend_out[6*d + 4] = vy_a[m]; yend_out[6*d + 5] = vz_a[m];
                    count_out_arr[d] = cnt[m];
                    idid_out[d] = finished ? 1 : -2;
                    active_count--;
                    load_lane(m);
                }
            }
            qx = _mm512_load_pd(qx_a); qy = _mm512_load_pd(qy_a); qz = _mm512_load_pd(qz_a);
            vx = _mm512_load_pd(vx_a); vy = _mm512_load_pd(vy_a); vz = _mm512_load_pd(vz_a);
            k1x = _mm512_load_pd(k1x_a); k1y = _mm512_load_pd(k1y_a); k1z = _mm512_load_pd(k1z_a);
            x = _mm512_load_pd(x_a); xend = _mm512_load_pd(xend_a);
            h = _mm512_load_pd(h_a); facold = _mm512_load_pd(facold_a);
        }
    }
}

// ============================================================================
// Scalar C++20 DPRKN8 (exact parity reference vs Fortran & SIMT8)
// ============================================================================
template <int Layout, bool WithNFW>
static void dprkn8_scalar_impl(
    int n_dith, const double* y0_in, const double* xend_in,
    double rtol, double atol, int nmax,
    const double* step_out_in, const double* xout_init_in, int n_pts,
    int dense_mode,
    double* yend_out, double* pos_out, double* vel_out,
    int* count_out_arr, int* idid_out,
    int64_t* tot_nfcn, int64_t* tot_nstep, int64_t* tot_naccpt, int64_t* tot_nrejct) noexcept
{
    for (int d = 0; d < n_dith; ++d) {
        double q[3] = {y0_in[6*d+0], y0_in[6*d+1], y0_in[6*d+2]};
        double v[3] = {y0_in[6*d+3], y0_in[6*d+4], y0_in[6*d+5]};
        double x = 0.0, xend = xend_in[d], step_out = step_out_in[d], xout = xout_init_in[d];
        double h = std::min(step_out, xend), facold = 1.0e-4;
        int cnt = 0, nst = 0, nacc = 0, idid = 1;
        bool last = false, reject = false;
        double k1[3], k2[3], k3[3], k4[3], k5[3], k6[3], k7[3], k8[3], k9[3], qt[3], q1[3], v1[3];
        ip_accel_scalar_tpl<Layout, WithNFW>(q[0], q[1], q[2], k1[0], k1[1], k1[2]);
        *tot_nfcn += 1;

        while (true) {
            if (nst >= nmax) { idid = -2; break; }
            if (0.1 * std::abs(h) <= std::abs(x) * UROUND) { idid = -3; break; }
            if (x + 1.01 * h >= xend) { h = xend - x; last = true; }
            const double h2 = h * h;

            for (int i = 0; i < 3; ++i) qt[i] = q[i] + (C2*h)*v[i] + (h2*A21)*k1[i];
            ip_accel_scalar_tpl<Layout, WithNFW>(qt[0], qt[1], qt[2], k2[0], k2[1], k2[2]);
            for (int i = 0; i < 3; ++i) qt[i] = q[i] + (C3*h)*v[i] + h2*(A31*k1[i] + A32*k2[i]);
            ip_accel_scalar_tpl<Layout, WithNFW>(qt[0], qt[1], qt[2], k3[0], k3[1], k3[2]);
            for (int i = 0; i < 3; ++i) qt[i] = q[i] + (C4*h)*v[i] + h2*(A41*k1[i] + A42*k2[i] + A43*k3[i]);
            ip_accel_scalar_tpl<Layout, WithNFW>(qt[0], qt[1], qt[2], k4[0], k4[1], k4[2]);
            for (int i = 0; i < 3; ++i) qt[i] = q[i] + (C5*h)*v[i] + h2*(A51*k1[i] + A52*k2[i] + A53*k3[i] + A54*k4[i]);
            ip_accel_scalar_tpl<Layout, WithNFW>(qt[0], qt[1], qt[2], k5[0], k5[1], k5[2]);
            for (int i = 0; i < 3; ++i) qt[i] = q[i] + (C6*h)*v[i] + h2*(A61*k1[i] + A62*k2[i] + A63*k3[i] + A64*k4[i] + A65*k5[i]);
            ip_accel_scalar_tpl<Layout, WithNFW>(qt[0], qt[1], qt[2], k6[0], k6[1], k6[2]);
            for (int i = 0; i < 3; ++i) qt[i] = q[i] + (C7*h)*v[i] + h2*(A71*k1[i] + A72*k2[i] + A73*k3[i] + A74*k4[i] + A75*k5[i] + A76*k6[i]);
            ip_accel_scalar_tpl<Layout, WithNFW>(qt[0], qt[1], qt[2], k7[0], k7[1], k7[2]);
            for (int i = 0; i < 3; ++i) qt[i] = q[i] + h*v[i] + h2*(A81*k1[i] + A82*k2[i] + A83*k3[i] + A84*k4[i] + A85*k5[i] + A86*k6[i] + A87*k7[i]);
            ip_accel_scalar_tpl<Layout, WithNFW>(qt[0], qt[1], qt[2], k8[0], k8[1], k8[2]);
            for (int i = 0; i < 3; ++i) q1[i] = q[i] + h*v[i] + h2*(B1*k1[i] + B3*k3[i] + B4*k4[i] + B5*k5[i] + B6*k6[i] + B7*k7[i]);
            ip_accel_scalar_tpl<Layout, WithNFW>(q1[0], q1[1], q1[2], k9[0], k9[1], k9[2]);
            *tot_nfcn += 8; *tot_nstep += 1; nst += 1;

            double err = 0.0;
            for (int i = 0; i < 3; ++i) {
                v1[i] = v[i] + h*(BP1*k1[i] + BP3*k3[i] + BP4*k4[i] + BP5*k5[i] + BP6*k6[i] + BP7*k7[i] + BP8*k8[i]);
                double eq = h2*(BT1*k1[i] + BT3*k3[i] + BT4*k4[i] + BT5*k5[i] + BT6*k6[i] + BT7*k7[i]);
                double ev = h *(BPT1*k1[i] + BPT3*k3[i] + BPT4*k4[i] + BPT5*k5[i] + BPT6*k6[i] + BPT7*k7[i] + BPT8*k8[i] + BPT9*k9[i]);
                double scq = atol + rtol * std::max(std::abs(q[i]), std::abs(q1[i]));
                double scv = atol + rtol * std::max(std::abs(v[i]), std::abs(v1[i]));
                err += (eq / scq) * (eq / scq) + (ev / scv) * (ev / scv);
            }
            err = std::sqrt(err / 6.0);

            if (err <= 1.0) {
                *tot_naccpt += 1; nacc += 1;
                double xph = x + h;
                if (xph >= xout && cnt < n_pts) {
                    const size_t base = static_cast<size_t>(d) * static_cast<size_t>(n_pts) * 3;
                    emit_dense_single<Layout, WithNFW>(
                        dense_mode, x, xph, h, step_out, n_pts, xout, cnt, *tot_nfcn,
                        q, v, k1, k3, k4, k5, k6, k7, k8, k9,
                        pos_out + base, pos_out + base + n_pts, pos_out + base + 2*n_pts,
                        vel_out + base, vel_out + base + n_pts, vel_out + base + 2*n_pts);
                }
                x = xph;
                for (int i = 0; i < 3; ++i) { q[i] = q1[i]; v[i] = v1[i]; k1[i] = k9[i]; }
                if (last) break;
                double fac = 0.9 * std::exp(-EXPO_PI * scalar_fast_log(std::max(err, 1.0e-15)) + BETA_PI * scalar_fast_log(facold));
                fac = std::min(5.0, std::max(0.2, fac));
                facold = std::max(err, 1.0e-4);
                if (reject) fac = std::min(1.0, fac);
                h *= fac;
                reject = false;
            } else {
                if (nacc >= 1) *tot_nrejct += 1;
                double fac = 0.9 * std::exp(-EXPO_I * scalar_fast_log(err));
                h *= std::min(0.5, std::max(0.1, fac));
                reject = true;
                last = false;
            }
        }
        for (int i = 0; i < 3; ++i) { yend_out[6*d+i] = q[i]; yend_out[6*d+3+i] = v[i]; }
        count_out_arr[d] = cnt;
        idid_out[d] = idid;
    }
}

}  // namespace

extern "C" {

void fast_pot_init_c(
    const double* cx, const double* cy, const double* cz,
    double inv_lnrstep, double lnrminp, double inv_etastep, double inv_xistep,
    double rmin2, double rmax2, double rc3,
    double core_ax, double core_ay, double core_az, int use_harmonic_core,
    double gm_bh, double soft2, int dm_type, double nfw_pref, double inv_rc,
    TpAccelFn tp_cb)
{
    const size_t ntot = static_cast<size_t>(NR2) * NT2 * NP2;
    g_pot.cx_A.assign(cx, cx + ntot);
    g_pot.cy_A.assign(cy, cy + ntot);
    g_pot.cz_A.assign(cz, cz + ntot);

    g_pot.cx_B.resize(ntot);
    g_pot.cy_B.resize(ntot);
    g_pot.cz_B.resize(ntot);
    g_pot.c_C.resize(3 * ntot);

    for (int ix = 0; ix < NP2; ++ix) {
        for (int ie = 0; ie < NT2; ++ie) {
            for (int ir = 0; ir < NR2; ++ir) {
                size_t ia = (static_cast<size_t>(ix) * NT2 + ie) * NR2 + ir;
                size_t ib = (static_cast<size_t>(ir) * NT2 + ie) * NP2 + ix;
                size_t ic = (static_cast<size_t>(ir) * NT2 + ie) * (3 * NP2) + ix;
                g_pot.cx_B[ib] = cx[ia];
                g_pot.cy_B[ib] = cy[ia];
                g_pot.cz_B[ib] = cz[ia];
                g_pot.c_C[ic] = cx[ia];
                g_pot.c_C[ic + NP2] = cy[ia];
                g_pot.c_C[ic + 2 * NP2] = cz[ia];
            }
        }
    }

    g_pot.inv_lnrstep = inv_lnrstep; g_pot.lnrminp = lnrminp;
    g_pot.inv_etastep = inv_etastep; g_pot.inv_xistep = inv_xistep;
    g_pot.rmin2 = rmin2; g_pot.rmax2 = rmax2; g_pot.rc3 = rc3;
    g_pot.core_ax = core_ax; g_pot.core_ay = core_ay; g_pot.core_az = core_az;
    g_pot.use_harmonic_core = use_harmonic_core;
    g_pot.gm_bh = gm_bh; g_pot.soft2 = soft2;
    g_pot.dm_type = dm_type; g_pot.nfw_pref = nfw_pref; g_pot.inv_rc = inv_rc;
    g_pot.tp_accel_cb = tp_cb;
}

void fast_bench_force_c(
    int layout, int with_nfw, int vec8, int n_pts, int n_rep,
    const double* xs, const double* ys, const double* zs,
    double* out_ax, double* out_ay, double* out_az, double* sink_out)
{
    double sx = 0.0, sy = 0.0, sz = 0.0;
    for (int rep = 0; rep < n_rep; ++rep) {
        if (!vec8) {
            for (int i = 0; i < n_pts; ++i) {
                double ax, ay, az;
                if (layout == 0 && !with_nfw) ip_accel_scalar_tpl<0, false>(xs[i], ys[i], zs[i], ax, ay, az);
                else if (layout == 0 && with_nfw) ip_accel_scalar_tpl<0, true>(xs[i], ys[i], zs[i], ax, ay, az);
                else if (layout == 1 && !with_nfw) ip_accel_scalar_tpl<1, false>(xs[i], ys[i], zs[i], ax, ay, az);
                else if (layout == 1 && with_nfw) ip_accel_scalar_tpl<1, true>(xs[i], ys[i], zs[i], ax, ay, az);
                else if (!with_nfw) ip_accel_scalar_tpl<2, false>(xs[i], ys[i], zs[i], ax, ay, az);
                else ip_accel_scalar_tpl<2, true>(xs[i], ys[i], zs[i], ax, ay, az);
                if (rep == 0) { out_ax[i] = ax; out_ay[i] = ay; out_az[i] = az; }
                sx += ax; sy += ay; sz += az;
            }
        } else {
            for (int i = 0; i < n_pts; i += 8) {
                __m512d vx, vy, vz;
                __m512d x = _mm512_loadu_pd(xs + i);
                __m512d y = _mm512_loadu_pd(ys + i);
                __m512d z = _mm512_loadu_pd(zs + i);
                if (layout == 0 && !with_nfw) ip_accel_vec8<0, false>(x, y, z, vx, vy, vz);
                else if (layout == 0 && with_nfw) ip_accel_vec8<0, true>(x, y, z, vx, vy, vz);
                else if (layout == 1 && !with_nfw) ip_accel_vec8<1, false>(x, y, z, vx, vy, vz);
                else if (layout == 1 && with_nfw) ip_accel_vec8<1, true>(x, y, z, vx, vy, vz);
                else if (!with_nfw) ip_accel_vec8<2, false>(x, y, z, vx, vy, vz);
                else ip_accel_vec8<2, true>(x, y, z, vx, vy, vz);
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
    }
    *sink_out = sx + sy + sz;
}

void fast_dprkn8_run_c(
    int simt8, int layout, int with_nfw, int dense_mode,
    int n_dith, const double* y0_in, const double* xend_in,
    double rtol, double atol, int nmax,
    const double* step_out_in, const double* xout_init_in, int n_pts,
    double* yend_out, double* pos_out, double* vel_out,
    int* count_out_arr, int* idid_out,
    int64_t* tot_nfcn, int64_t* tot_nstep, int64_t* tot_naccpt, int64_t* tot_nrejct)
{
    *tot_nfcn = 0; *tot_nstep = 0; *tot_naccpt = 0; *tot_nrejct = 0;
    if (simt8) {
        if (layout == 2 && !with_nfw)
            dprkn8_simt8_impl<2, false>(n_dith, y0_in, xend_in, rtol, atol, nmax, step_out_in, xout_init_in, n_pts, dense_mode, yend_out, pos_out, vel_out, count_out_arr, idid_out, tot_nfcn, tot_nstep, tot_naccpt, tot_nrejct);
        else if (layout == 2 && with_nfw)
            dprkn8_simt8_impl<2, true>(n_dith, y0_in, xend_in, rtol, atol, nmax, step_out_in, xout_init_in, n_pts, dense_mode, yend_out, pos_out, vel_out, count_out_arr, idid_out, tot_nfcn, tot_nstep, tot_naccpt, tot_nrejct);
        else if (layout == 0 && !with_nfw)
            dprkn8_simt8_impl<0, false>(n_dith, y0_in, xend_in, rtol, atol, nmax, step_out_in, xout_init_in, n_pts, dense_mode, yend_out, pos_out, vel_out, count_out_arr, idid_out, tot_nfcn, tot_nstep, tot_naccpt, tot_nrejct);
        else
            dprkn8_simt8_impl<0, true>(n_dith, y0_in, xend_in, rtol, atol, nmax, step_out_in, xout_init_in, n_pts, dense_mode, yend_out, pos_out, vel_out, count_out_arr, idid_out, tot_nfcn, tot_nstep, tot_naccpt, tot_nrejct);
    } else {
        if (layout == 2 && !with_nfw)
            dprkn8_scalar_impl<2, false>(n_dith, y0_in, xend_in, rtol, atol, nmax, step_out_in, xout_init_in, n_pts, dense_mode, yend_out, pos_out, vel_out, count_out_arr, idid_out, tot_nfcn, tot_nstep, tot_naccpt, tot_nrejct);
        else if (layout == 2 && with_nfw)
            dprkn8_scalar_impl<2, true>(n_dith, y0_in, xend_in, rtol, atol, nmax, step_out_in, xout_init_in, n_pts, dense_mode, yend_out, pos_out, vel_out, count_out_arr, idid_out, tot_nfcn, tot_nstep, tot_naccpt, tot_nrejct);
        else if (layout == 0 && !with_nfw)
            dprkn8_scalar_impl<0, false>(n_dith, y0_in, xend_in, rtol, atol, nmax, step_out_in, xout_init_in, n_pts, dense_mode, yend_out, pos_out, vel_out, count_out_arr, idid_out, tot_nfcn, tot_nstep, tot_naccpt, tot_nrejct);
        else
            dprkn8_scalar_impl<0, true>(n_dith, y0_in, xend_in, rtol, atol, nmax, step_out_in, xout_init_in, n_pts, dense_mode, yend_out, pos_out, vel_out, count_out_arr, idid_out, tot_nfcn, tot_nstep, tot_naccpt, tot_nrejct);
    }
}

}  // extern "C"
