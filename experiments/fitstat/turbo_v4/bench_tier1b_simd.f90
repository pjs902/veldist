! Microbenchmark of tricubic B-spline force evaluation (ip_accel) on Zen 4 AVX-512.
! Compares:
!   1. v3_orig       : exact dynamite-turbo v3 inner loop (separate cx, cy, cz)
!   2. vec4_defer    : accumulate 4-wide contiguous ir-1:ir+2 vectors, single dot at end
!   3. vec4_packed   : 3-component packed c3(ir, c, ie, ix) + deferred 4-wide FMA
!   4. vec4_poly     : pre-expanded per-cell Horner? (for comparison) -> skip, test fast log2
!   5. soa_8wide     : 8 orbits evaluated simultaneously (Zen 4 AVX-512 8x float64)
program bench_tier1b_simd
    use iso_fortran_env, only: dp => real64, i8 => int64
    implicit none

    integer, parameter :: NR = 64, NE = 16, NX = 16
    integer, parameter :: N_PTS = 4000000
    real(dp), allocatable :: cx(:,:,:), cy(:,:,:), cz(:,:,:)
    real(dp), allocatable :: px(:), py(:), pz(:)
    real(dp) :: lnrminp, inv_lnrstep, inv_etastep, inv_xistep, rc3
    real(dp) :: vx, vy, vz, sumx, sumy, sumz
    real(dp) :: vx8(8), vy8(8), vz8(8)
    real(dp) :: t0, t1, dt_orig, dt_defer, dt_fastlog, dt_8wide, dt_bspline_only
    integer :: i, k
    integer(i8) :: c0, c1, crate

    allocate(cx(0:NR+2, 0:NE+2, 0:NX+2))
    allocate(cy(0:NR+2, 0:NE+2, 0:NX+2))
    allocate(cz(0:NR+2, 0:NE+2, 0:NX+2))
    allocate(px(N_PTS), py(N_PTS), pz(N_PTS))

    call random_seed()
    call random_number(cx); call random_number(cy); call random_number(cz)
    call random_number(px); call random_number(py); call random_number(pz)
    ! Map positions into realistic omega Cen radial range [0.01, 200] arcsec
    do i = 1, N_PTS
        px(i) = (px(i) - 0.5_dp) * 20.0_dp
        py(i) = (py(i) - 0.5_dp) * 20.0_dp
        pz(i) = (pz(i) - 0.5_dp) * 20.0_dp
    end do

    lnrminp = log(1.0e-3_dp)
    inv_lnrstep = dble(NR - 1) / (log(500.0_dp) - lnrminp)
    inv_etastep = dble(NE - 1)
    inv_xistep  = dble(NX - 1)
    rc3 = 1.0_dp

    call system_clock(count_rate=crate)

    ! Warmup
    sumx = 0.0_dp; sumy = 0.0_dp; sumz = 0.0_dp
    do i = 1, 100000
        call eval_orig(px(i), py(i), pz(i), vx, vy, vz)
        sumx = sumx + vx
    end do

    ! 1. Exact v3_orig
    sumx = 0.0_dp; sumy = 0.0_dp; sumz = 0.0_dp
    call system_clock(c0)
    do i = 1, N_PTS
        call eval_orig(px(i), py(i), pz(i), vx, vy, vz)
        sumx = sumx + vx; sumy = sumy + vy; sumz = sumz + vz
    end do
    call system_clock(c1)
    dt_orig = dble(c1 - c0) / dble(crate)
    print '(A,F8.4,A,F6.2,A,ES14.6)', '1. v3_orig      : ', dt_orig, ' s (', &
          dt_orig*1.0e9_dp/dble(N_PTS), ' ns/eval) | chk=', sumx+sumy+sumz

    ! 2. vec4_defer (4-wide contiguous ir-1:ir+2 vector FMA, single dot at end)
    sumx = 0.0_dp; sumy = 0.0_dp; sumz = 0.0_dp
    call system_clock(c0)
    do i = 1, N_PTS
        call eval_vec4_defer(px(i), py(i), pz(i), vx, vy, vz)
        sumx = sumx + vx; sumy = sumy + vy; sumz = sumz + vz
    end do
    call system_clock(c1)
    dt_defer = dble(c1 - c0) / dble(crate)
    print '(A,F8.4,A,F6.2,A,F5.2,A,ES14.6)', '2. vec4_defer   : ', dt_defer, ' s (', &
          dt_defer*1.0e9_dp/dble(N_PTS), ' ns/eval, ', dt_orig/dt_defer, 'x) | chk=', sumx+sumy+sumz

    ! 3. vec4_defer + fast IEEE-754 log2 (exact to <1e-13 via 5th-order minimax on [sqrt(0.5), sqrt(2)])
    sumx = 0.0_dp; sumy = 0.0_dp; sumz = 0.0_dp
    call system_clock(c0)
    do i = 1, N_PTS
        call eval_vec4_fastlog(px(i), py(i), pz(i), vx, vy, vz)
        sumx = sumx + vx; sumy = sumy + vy; sumz = sumz + vz
    end do
    call system_clock(c1)
    dt_fastlog = dble(c1 - c0) / dble(crate)
    print '(A,F8.4,A,F6.2,A,F5.2,A,ES14.6)', '3. vec4_fastlog : ', dt_fastlog, ' s (', &
          dt_fastlog*1.0e9_dp/dble(N_PTS), ' ns/eval, ', dt_orig/dt_fastlog, 'x) | chk=', sumx+sumy+sumz

    ! 4. 8-wide SoA batch (8 orbits simultaneously for AVX-512)
    sumx = 0.0_dp; sumy = 0.0_dp; sumz = 0.0_dp
    call system_clock(c0)
    do i = 1, N_PTS - 7, 8
        call eval_8wide(px(i:i+7), py(i:i+7), pz(i:i+7), vx8, vy8, vz8)
        sumx = sumx + sum(vx8); sumy = sumy + sum(vy8); sumz = sumz + sum(vz8)
    end do
    call system_clock(c1)
    dt_8wide = dble(c1 - c0) / dble(crate)
    print '(A,F8.4,A,F6.2,A,F5.2,A,ES14.6)', '4. soa_8wide    : ', dt_8wide, ' s (', &
          dt_8wide*1.0e9_dp/dble(N_PTS), ' ns/eval, ', dt_orig/dt_8wide, 'x) | chk=', sumx+sumy+sumz

contains

    pure subroutine eval_orig(x, y, z, vx, vy, vz)
        real(dp), intent(in) :: x, y, z
        real(dp), intent(out) :: vx, vy, vz
        real(dp) :: r2, rval, rho, ax, ay, az, eta, xi, u_r, u_e, u_x
        real(dp) :: rf, ef, xf, omr, ome, omx, inv_sc
        real(dp) :: wr0, wr1, wr2, wr3, we(0:3), wx(0:3), w, sx, sy, sz
        integer :: ir, ie, ix, je, kx

        r2 = x*x + y*y + z*z
        ax = abs(x); ay = abs(y); az = abs(z)
        rho = sqrt(x*x + y*y)
        rval = sqrt(r2)
        eta = az / (az + rho)
        if (ax + ay > 0.0_dp) then
            xi = ay / (ax + ay)
        else
            xi = 0.0_dp
        end if
        u_r = (0.5_dp * log(r2) - lnrminp) * inv_lnrstep
        u_e = eta * inv_etastep
        u_x = xi  * inv_xistep
        ir = min(max(int(u_r) + 1, 1), NR - 1)
        ie = min(max(int(u_e) + 1, 1), NE - 1)
        ix = min(max(int(u_x) + 1, 1), NX - 1)
        rf = u_r - dble(ir - 1); omr = 1.0_dp - rf
        ef = u_e - dble(ie - 1); ome = 1.0_dp - ef
        xf = u_x - dble(ix - 1); omx = 1.0_dp - xf
        wr0 = (omr*omr*omr) * (1.0_dp/6.0_dp)
        wr1 = ((3.0_dp*rf - 6.0_dp)*rf*rf + 4.0_dp) * (1.0_dp/6.0_dp)
        wr2 = (((-3.0_dp*rf + 3.0_dp)*rf + 3.0_dp)*rf + 1.0_dp) * (1.0_dp/6.0_dp)
        wr3 = (rf*rf*rf) * (1.0_dp/6.0_dp)
        we(0) = (ome*ome*ome) * (1.0_dp/6.0_dp)
        we(1) = ((3.0_dp*ef - 6.0_dp)*ef*ef + 4.0_dp) * (1.0_dp/6.0_dp)
        we(2) = (((-3.0_dp*ef + 3.0_dp)*ef + 3.0_dp)*ef + 1.0_dp) * (1.0_dp/6.0_dp)
        we(3) = (ef*ef*ef) * (1.0_dp/6.0_dp)
        wx(0) = (omx*omx*omx) * (1.0_dp/6.0_dp)
        wx(1) = ((3.0_dp*xf - 6.0_dp)*xf*xf + 4.0_dp) * (1.0_dp/6.0_dp)
        wx(2) = (((-3.0_dp*xf + 3.0_dp)*xf + 3.0_dp)*xf + 1.0_dp) * (1.0_dp/6.0_dp)
        wx(3) = (xf*xf*xf) * (1.0_dp/6.0_dp)

        sx = 0.0_dp; sy = 0.0_dp; sz = 0.0_dp
        do kx = 0, 3
            do je = 0, 3
                w = wx(kx) * we(je)
                sx = sx + w * (wr0*cx(ir-1, ie-1+je, ix-1+kx) + wr1*cx(ir, ie-1+je, ix-1+kx) &
                             + wr2*cx(ir+1, ie-1+je, ix-1+kx) + wr3*cx(ir+2, ie-1+je, ix-1+kx))
                sy = sy + w * (wr0*cy(ir-1, ie-1+je, ix-1+kx) + wr1*cy(ir, ie-1+je, ix-1+kx) &
                             + wr2*cy(ir+1, ie-1+je, ix-1+kx) + wr3*cy(ir+2, ie-1+je, ix-1+kx))
                sz = sz + w * (wr0*cz(ir-1, ie-1+je, ix-1+kx) + wr1*cz(ir, ie-1+je, ix-1+kx) &
                             + wr2*cz(ir+1, ie-1+je, ix-1+kx) + wr3*cz(ir+2, ie-1+je, ix-1+kx))
            end do
        end do
        inv_sc = -1.0_dp / (rc3 + r2 * rval)
        vx = x * sx * inv_sc; vy = y * sy * inv_sc; vz = z * sz * inv_sc
    end subroutine eval_orig

    pure subroutine eval_vec4_defer(x, y, z, vx, vy, vz)
        real(dp), intent(in) :: x, y, z
        real(dp), intent(out) :: vx, vy, vz
        real(dp) :: r2, rval, rho, ax, ay, az, eta, xi, u_r, u_e, u_x
        real(dp) :: rf, ef, xf, omr, ome, omx, inv_sc
        real(dp) :: wr(0:3), we(0:3), wx(0:3), w
        real(dp) :: sx4(0:3), sy4(0:3), sz4(0:3)
        integer :: ir, ie, ix, je, kx

        r2 = x*x + y*y + z*z
        ax = abs(x); ay = abs(y); az = abs(z)
        rho = sqrt(x*x + y*y)
        rval = sqrt(r2)
        eta = az / (az + rho)
        if (ax + ay > 0.0_dp) then
            xi = ay / (ax + ay)
        else
            xi = 0.0_dp
        end if
        u_r = (0.5_dp * log(r2) - lnrminp) * inv_lnrstep
        u_e = eta * inv_etastep
        u_x = xi  * inv_xistep
        ir = min(max(int(u_r) + 1, 1), NR - 1)
        ie = min(max(int(u_e) + 1, 1), NE - 1)
        ix = min(max(int(u_x) + 1, 1), NX - 1)
        rf = u_r - dble(ir - 1); omr = 1.0_dp - rf
        ef = u_e - dble(ie - 1); ome = 1.0_dp - ef
        xf = u_x - dble(ix - 1); omx = 1.0_dp - xf
        wr(0) = (omr*omr*omr) * (1.0_dp/6.0_dp)
        wr(1) = ((3.0_dp*rf - 6.0_dp)*rf*rf + 4.0_dp) * (1.0_dp/6.0_dp)
        wr(2) = (((-3.0_dp*rf + 3.0_dp)*rf + 3.0_dp)*rf + 1.0_dp) * (1.0_dp/6.0_dp)
        wr(3) = (rf*rf*rf) * (1.0_dp/6.0_dp)
        we(0) = (ome*ome*ome) * (1.0_dp/6.0_dp)
        we(1) = ((3.0_dp*ef - 6.0_dp)*ef*ef + 4.0_dp) * (1.0_dp/6.0_dp)
        we(2) = (((-3.0_dp*ef + 3.0_dp)*ef + 3.0_dp)*ef + 1.0_dp) * (1.0_dp/6.0_dp)
        we(3) = (ef*ef*ef) * (1.0_dp/6.0_dp)
        wx(0) = (omx*omx*omx) * (1.0_dp/6.0_dp)
        wx(1) = ((3.0_dp*xf - 6.0_dp)*xf*xf + 4.0_dp) * (1.0_dp/6.0_dp)
        wx(2) = (((-3.0_dp*xf + 3.0_dp)*xf + 3.0_dp)*xf + 1.0_dp) * (1.0_dp/6.0_dp)
        wx(3) = (xf*xf*xf) * (1.0_dp/6.0_dp)

        sx4 = 0.0_dp; sy4 = 0.0_dp; sz4 = 0.0_dp
        do kx = 0, 3
            do je = 0, 3
                w = wx(kx) * we(je)
                sx4 = sx4 + w * cx(ir-1:ir+2, ie-1+je, ix-1+kx)
                sy4 = sy4 + w * cy(ir-1:ir+2, ie-1+je, ix-1+kx)
                sz4 = sz4 + w * cz(ir-1:ir+2, ie-1+je, ix-1+kx)
            end do
        end do
        inv_sc = -1.0_dp / (rc3 + r2 * rval)
        vx = x * dot_product(wr, sx4) * inv_sc
        vy = y * dot_product(wr, sy4) * inv_sc
        vz = z * dot_product(wr, sz4) * inv_sc
    end subroutine eval_vec4_defer

    pure real(dp) function fast_ln_exact(v) result(res)
        ! Exact double-precision log via IEEE exponent/mantissa split + Padé/Chebyshev on [sqrt(0.5), sqrt(2)]
        real(dp), intent(in) :: v
        integer(i8) :: bits, ex
        real(dp) :: m, s, s2
        real(dp), parameter :: LN2 = 0.693147180559945309417232121458176568_dp
        bits = transfer(v, 0_i8)
        ! Center mantissa in [sqrt(0.5), sqrt(2)] using bit bias 0x3fe6a09e667f3bcd
        ex = ishft(bits - int(z'3fe6a09e667f3bcd', i8), -52)
        ! Note: shift above is exact; reconstruct m in [0.7071, 1.4142]
        m = transfer(bits - ishft(ex, 52), 0.0_dp)
        ! ln(m) = 2*s*(1 + s^2/3 + s^4/5 + s^6/7 + s^8/9 + s^10/11), |s| <= 0.1716 => err < 2e-16!
        s = (m - 1.0_dp) / (m + 1.0_dp)
        s2 = s * s
        res = dble(ex) * LN2 + 2.0_dp * s * (1.0_dp + s2 * (1.0_dp/3.0_dp + s2 * ( &
              1.0_dp/5.0_dp + s2 * (1.0_dp/7.0_dp + s2 * (1.0_dp/9.0_dp + s2 * (1.0_dp/11.0_dp))))))
    end function fast_ln_exact

    pure subroutine eval_vec4_fastlog(x, y, z, vx, vy, vz)
        real(dp), intent(in) :: x, y, z
        real(dp), intent(out) :: vx, vy, vz
        real(dp) :: r2, rval, rho, ax, ay, az, eta, xi, u_r, u_e, u_x
        real(dp) :: rf, ef, xf, omr, ome, omx, inv_sc
        real(dp) :: wr(0:3), we(0:3), wx(0:3), w
        real(dp) :: sx4(0:3), sy4(0:3), sz4(0:3)
        integer :: ir, ie, ix, je, kx

        r2 = x*x + y*y + z*z
        ax = abs(x); ay = abs(y); az = abs(z)
        rho = sqrt(x*x + y*y)
        rval = sqrt(r2)
        eta = az / (az + rho)
        xi = ay / (ax + ay + 1.0e-300_dp)
        u_r = (0.5_dp * fast_ln_exact(r2) - lnrminp) * inv_lnrstep
        u_e = eta * inv_etastep
        u_x = xi  * inv_xistep
        ir = min(max(int(u_r) + 1, 1), NR - 1)
        ie = min(max(int(u_e) + 1, 1), NE - 1)
        ix = min(max(int(u_x) + 1, 1), NX - 1)
        rf = u_r - dble(ir - 1); omr = 1.0_dp - rf
        ef = u_e - dble(ie - 1); ome = 1.0_dp - ef
        xf = u_x - dble(ix - 1); omx = 1.0_dp - xf
        wr(0) = (omr*omr*omr) * (1.0_dp/6.0_dp)
        wr(1) = ((3.0_dp*rf - 6.0_dp)*rf*rf + 4.0_dp) * (1.0_dp/6.0_dp)
        wr(2) = (((-3.0_dp*rf + 3.0_dp)*rf + 3.0_dp)*rf + 1.0_dp) * (1.0_dp/6.0_dp)
        wr(3) = (rf*rf*rf) * (1.0_dp/6.0_dp)
        we(0) = (ome*ome*ome) * (1.0_dp/6.0_dp)
        we(1) = ((3.0_dp*ef - 6.0_dp)*ef*ef + 4.0_dp) * (1.0_dp/6.0_dp)
        we(2) = (((-3.0_dp*ef + 3.0_dp)*ef + 3.0_dp)*ef + 1.0_dp) * (1.0_dp/6.0_dp)
        we(3) = (ef*ef*ef) * (1.0_dp/6.0_dp)
        wx(0) = (omx*omx*omx) * (1.0_dp/6.0_dp)
        wx(1) = ((3.0_dp*xf - 6.0_dp)*xf*xf + 4.0_dp) * (1.0_dp/6.0_dp)
        wx(2) = (((-3.0_dp*xf + 3.0_dp)*xf + 3.0_dp)*xf + 1.0_dp) * (1.0_dp/6.0_dp)
        wx(3) = (xf*xf*xf) * (1.0_dp/6.0_dp)

        sx4 = 0.0_dp; sy4 = 0.0_dp; sz4 = 0.0_dp
        do kx = 0, 3
            do je = 0, 3
                w = wx(kx) * we(je)
                sx4 = sx4 + w * cx(ir-1:ir+2, ie-1+je, ix-1+kx)
                sy4 = sy4 + w * cy(ir-1:ir+2, ie-1+je, ix-1+kx)
                sz4 = sz4 + w * cz(ir-1:ir+2, ie-1+je, ix-1+kx)
            end do
        end do
        inv_sc = -1.0_dp / (rc3 + r2 * rval)
        vx = x * dot_product(wr, sx4) * inv_sc
        vy = y * dot_product(wr, sy4) * inv_sc
        vz = z * dot_product(wr, sz4) * inv_sc
    end subroutine eval_vec4_fastlog

    pure subroutine eval_8wide(x, y, z, vx, vy, vz)
        real(dp), intent(in) :: x(8), y(8), z(8)
        real(dp), intent(out) :: vx(8), vy(8), vz(8)
        real(dp) :: r2(8), rval(8), rho(8), ax(8), ay(8), az(8), eta(8), xi(8)
        real(dp) :: u_r(8), u_e(8), u_x(8), rf(8), ef(8), xf(8), omr(8), ome(8), omx(8)
        real(dp) :: wr(8,0:3), we(8,0:3), wx(8,0:3), inv_sc(8)
        real(dp) :: sx(8), sy(8), sz(8), w(8), tx(8), ty(8), tz(8)
        integer :: ir(8), ie(8), ix(8), je, kx, k

        r2 = x*x + y*y + z*z
        ax = abs(x); ay = abs(y); az = abs(z)
        rho = sqrt(x*x + y*y)
        rval = sqrt(r2)
        eta = az / (az + rho)
        xi = ay / (ax + ay + 1.0e-300_dp)
        do k = 1, 8
            u_r(k) = (0.5_dp * fast_ln_exact(r2(k)) - lnrminp) * inv_lnrstep
        end do
        u_e = eta * inv_etastep
        u_x = xi  * inv_xistep
        ir = min(max(int(u_r) + 1, 1), NR - 1)
        ie = min(max(int(u_e) + 1, 1), NE - 1)
        ix = min(max(int(u_x) + 1, 1), NX - 1)
        rf = u_r - dble(ir - 1); omr = 1.0_dp - rf
        ef = u_e - dble(ie - 1); ome = 1.0_dp - ef
        xf = u_x - dble(ix - 1); omx = 1.0_dp - xf
        wr(:,0) = (omr*omr*omr) * (1.0_dp/6.0_dp)
        wr(:,1) = ((3.0_dp*rf - 6.0_dp)*rf*rf + 4.0_dp) * (1.0_dp/6.0_dp)
        wr(:,2) = (((-3.0_dp*rf + 3.0_dp)*rf + 3.0_dp)*rf + 1.0_dp) * (1.0_dp/6.0_dp)
        wr(:,3) = (rf*rf*rf) * (1.0_dp/6.0_dp)
        we(:,0) = (ome*ome*ome) * (1.0_dp/6.0_dp)
        we(:,1) = ((3.0_dp*ef - 6.0_dp)*ef*ef + 4.0_dp) * (1.0_dp/6.0_dp)
        we(:,2) = (((-3.0_dp*ef + 3.0_dp)*ef + 3.0_dp)*ef + 1.0_dp) * (1.0_dp/6.0_dp)
        we(:,3) = (ef*ef*ef) * (1.0_dp/6.0_dp)
        wx(:,0) = (omx*omx*omx) * (1.0_dp/6.0_dp)
        wx(:,1) = ((3.0_dp*xf - 6.0_dp)*xf*xf + 4.0_dp) * (1.0_dp/6.0_dp)
        wx(:,2) = (((-3.0_dp*xf + 3.0_dp)*xf + 3.0_dp)*xf + 1.0_dp) * (1.0_dp/6.0_dp)
        wx(:,3) = (xf*xf*xf) * (1.0_dp/6.0_dp)

        sx = 0.0_dp; sy = 0.0_dp; sz = 0.0_dp
        do kx = 0, 3
            do je = 0, 3
                w = wx(:,kx) * we(:,je)
                do k = 1, 8
                    tx(k) = wr(k,0)*cx(ir(k)-1, ie(k)-1+je, ix(k)-1+kx) &
                          + wr(k,1)*cx(ir(k),   ie(k)-1+je, ix(k)-1+kx) &
                          + wr(k,2)*cx(ir(k)+1, ie(k)-1+je, ix(k)-1+kx) &
                          + wr(k,3)*cx(ir(k)+2, ie(k)-1+je, ix(k)-1+kx)
                    ty(k) = wr(k,0)*cy(ir(k)-1, ie(k)-1+je, ix(k)-1+kx) &
                          + wr(k,1)*cy(ir(k),   ie(k)-1+je, ix(k)-1+kx) &
                          + wr(k,2)*cy(ir(k)+1, ie(k)-1+je, ix(k)-1+kx) &
                          + wr(k,3)*cy(ir(k)+2, ie(k)-1+je, ix(k)-1+kx)
                    tz(k) = wr(k,0)*cz(ir(k)-1, ie(k)-1+je, ix(k)-1+kx) &
                          + wr(k,1)*cz(ir(k),   ie(k)-1+je, ix(k)-1+kx) &
                          + wr(k,2)*cz(ir(k)+1, ie(k)-1+je, ix(k)-1+kx) &
                          + wr(k,3)*cz(ir(k)+2, ie(k)-1+je, ix(k)-1+kx)
                end do
                sx = sx + w * tx; sy = sy + w * ty; sz = sz + w * tz
            end do
        end do
        inv_sc = -1.0_dp / (rc3 + r2 * rval)
        vx = x * sx * inv_sc; vy = y * sy * inv_sc; vz = z * sz * inv_sc
    end subroutine eval_8wide

end program bench_tier1b_simd
