! L1-hot orbit-coherent microbenchmark of ip_accel variants on Zen 4 AVX-512:
!   1. v3_f64_3spl  : exact dynamite-turbo v3 (3 float64 tricubic B-splines: cx, cy, cz)
!   2. v4_f32_3spl  : float32 B-spline coeffs (6e-8 eps < 3e-7 spline err -> 2x less cache!)
!   3. v4_f64_1phi  : SINGLE float64 tricubic B-spline for scalar Phi -> analytic -grad(Phi)
!                     (3x fewer loads, EXACTLY conservative curl(a)=0!)
!   4. v4_f32_1phi  : SINGLE float32 tricubic B-spline for scalar Phi -> analytic -grad(Phi)
!                     (6x fewer bytes loaded, 100% L1-resident!)
program bench_tier1b_l1hot
    use iso_fortran_env, only: dp => real64, sp => real32, i8 => int64
    implicit none

    integer, parameter :: NR = 64, NE = 16, NX = 16
    integer, parameter :: N_PTS = 10000000
    real(dp), allocatable :: cx(:,:,:), cy(:,:,:), cz(:,:,:), cphi(:,:,:)
    real(sp), allocatable :: cx32(:,:,:), cy32(:,:,:), cz32(:,:,:), cphi32(:,:,:)
    real(dp), allocatable :: px(:), py(:), pz(:)
    real(dp) :: lnrminp, inv_lnrstep, inv_etastep, inv_xistep, rc3
    real(dp) :: vx, vy, vz, sumx, sumy, sumz
    real(dp) :: dt1, dt2, dt3, dt4, theta
    integer :: i
    integer(i8) :: c0, c1, crate

    allocate(cx(0:NR+2, 0:NE+2, 0:NX+2), cy(0:NR+2, 0:NE+2, 0:NX+2), cz(0:NR+2, 0:NE+2, 0:NX+2))
    allocate(cphi(0:NR+2, 0:NE+2, 0:NX+2))
    allocate(cx32(0:NR+2, 0:NE+2, 0:NX+2), cy32(0:NR+2, 0:NE+2, 0:NX+2), cz32(0:NR+2, 0:NE+2, 0:NX+2))
    allocate(cphi32(0:NR+2, 0:NE+2, 0:NX+2))
    allocate(px(N_PTS), py(N_PTS), pz(N_PTS))

    call random_seed()
    call random_number(cx); call random_number(cy); call random_number(cz); call random_number(cphi)
    cx32 = real(cx, sp); cy32 = real(cy, sp); cz32 = real(cz, sp); cphi32 = real(cphi, sp)

    ! Realistic smooth orbit trajectory (coherent cell locality, moving across radial shells)
    do i = 1, N_PTS
        theta = dble(i) * 0.005_dp
        px(i) = 1.5_dp * cos(theta) * (1.0_dp + 0.8_dp * sin(0.037_dp * theta))
        py(i) = 1.2_dp * sin(1.13_dp * theta) + 0.02_dp
        pz(i) = 0.9_dp * cos(0.79_dp * theta) + 0.01_dp
    end do

    lnrminp = log(1.0e-3_dp)
    inv_lnrstep = dble(NR - 1) / (log(500.0_dp) - lnrminp)
    inv_etastep = dble(NE - 1)
    inv_xistep  = dble(NX - 1)
    rc3 = 1.0_dp

    call system_clock(count_rate=crate)

    ! 1. v3_f64_3spl
    sumx = 0.0_dp; sumy = 0.0_dp; sumz = 0.0_dp
    call system_clock(c0)
    do i = 1, N_PTS
        call eval_f64_3spl(px(i), py(i), pz(i), vx, vy, vz)
        sumx = sumx + vx; sumy = sumy + vy; sumz = sumz + vz
    end do
    call system_clock(c1)
    dt1 = dble(c1 - c0) / dble(crate)
    print '(A,F7.4,A,F5.2,A,ES12.4)', '1. v3_f64_3spl : ', dt1, ' s (', dt1*1e9_dp/N_PTS, ' ns/eval, 1.00x) chk=', sumx+sumy+sumz

    ! 2. v4_f32_3spl
    sumx = 0.0_dp; sumy = 0.0_dp; sumz = 0.0_dp
    call system_clock(c0)
    do i = 1, N_PTS
        call eval_f32_3spl(px(i), py(i), pz(i), vx, vy, vz)
        sumx = sumx + vx; sumy = sumy + vy; sumz = sumz + vz
    end do
    call system_clock(c1)
    dt2 = dble(c1 - c0) / dble(crate)
    print '(A,F7.4,A,F5.2,A,F4.2,A,ES12.4)', '2. v4_f32_3spl : ', dt2, ' s (', dt2*1e9_dp/N_PTS, ' ns/eval, ', dt1/dt2, 'x) chk=', sumx+sumy+sumz

    ! 3. v4_f64_1phi (1 scalar Phi spline -> analytic -grad Phi)
    sumx = 0.0_dp; sumy = 0.0_dp; sumz = 0.0_dp
    call system_clock(c0)
    do i = 1, N_PTS
        call eval_f64_1phi(px(i), py(i), pz(i), vx, vy, vz)
        sumx = sumx + vx; sumy = sumy + vy; sumz = sumz + vz
    end do
    call system_clock(c1)
    dt3 = dble(c1 - c0) / dble(crate)
    print '(A,F7.4,A,F5.2,A,F4.2,A,ES12.4)', '3. v4_f64_1phi : ', dt3, ' s (', dt3*1e9_dp/N_PTS, ' ns/eval, ', dt1/dt3, 'x) chk=', sumx+sumy+sumz

    ! 4. v4_f32_1phi
    sumx = 0.0_dp; sumy = 0.0_dp; sumz = 0.0_dp
    call system_clock(c0)
    do i = 1, N_PTS
        call eval_f32_1phi(px(i), py(i), pz(i), vx, vy, vz)
        sumx = sumx + vx; sumy = sumy + vy; sumz = sumz + vz
    end do
    call system_clock(c1)
    dt4 = dble(c1 - c0) / dble(crate)
    print '(A,F7.4,A,F5.2,A,F4.2,A,ES12.4)', '4. v4_f32_1phi : ', dt4, ' s (', dt4*1e9_dp/N_PTS, ' ns/eval, ', dt1/dt4, 'x) chk=', sumx+sumy+sumz

contains

    pure subroutine eval_f64_3spl(x, y, z, vx, vy, vz)
        real(dp), intent(in) :: x, y, z
        real(dp), intent(out) :: vx, vy, vz
        real(dp) :: r2, rval, rho, ax, ay, az, eta, xi, u_r, u_e, u_x
        real(dp) :: rf, ef, xf, omr, ome, omx, inv_sc
        real(dp) :: wr0, wr1, wr2, wr3, we(0:3), wx(0:3), w, sx, sy, sz
        integer :: ir, ie, ix, je, kx
        r2 = x*x + y*y + z*z; ax = abs(x); ay = abs(y); az = abs(z)
        rho = sqrt(x*x + y*y); rval = sqrt(r2)
        eta = az / (az + rho); xi = ay / (ax + ay + 1.0e-300_dp)
        u_r = (0.5_dp * log(r2) - lnrminp) * inv_lnrstep
        u_e = eta * inv_etastep; u_x = xi * inv_xistep
        ir = min(max(int(u_r) + 1, 1), NR - 1)
        ie = min(max(int(u_e) + 1, 1), NE - 1)
        ix = min(max(int(u_x) + 1, 1), NX - 1)
        rf = u_r - dble(ir - 1); omr = 1.0_dp - rf
        ef = u_e - dble(ie - 1); ome = 1.0_dp - ef
        xf = u_x - dble(ix - 1); omx = 1.0_dp - xf
        wr0 = (omr*omr*omr)*(1.0_dp/6.0_dp); wr1 = ((3.0_dp*rf-6.0_dp)*rf*rf+4.0_dp)*(1.0_dp/6.0_dp)
        wr2 = (((-3.0_dp*rf+3.0_dp)*rf+3.0_dp)*rf+1.0_dp)*(1.0_dp/6.0_dp); wr3 = (rf*rf*rf)*(1.0_dp/6.0_dp)
        we(0) = (ome*ome*ome)*(1.0_dp/6.0_dp); we(1) = ((3.0_dp*ef-6.0_dp)*ef*ef+4.0_dp)*(1.0_dp/6.0_dp)
        we(2) = (((-3.0_dp*ef+3.0_dp)*ef+3.0_dp)*ef+1.0_dp)*(1.0_dp/6.0_dp); we(3) = (ef*ef*ef)*(1.0_dp/6.0_dp)
        wx(0) = (omx*omx*omx)*(1.0_dp/6.0_dp); wx(1) = ((3.0_dp*xf-6.0_dp)*xf*xf+4.0_dp)*(1.0_dp/6.0_dp)
        wx(2) = (((-3.0_dp*xf+3.0_dp)*xf+3.0_dp)*xf+1.0_dp)*(1.0_dp/6.0_dp); wx(3) = (xf*xf*xf)*(1.0_dp/6.0_dp)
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
    end subroutine eval_f64_3spl

    pure subroutine eval_f32_3spl(x, y, z, vx, vy, vz)
        real(dp), intent(in) :: x, y, z
        real(dp), intent(out) :: vx, vy, vz
        real(dp) :: r2, rval, rho, ax, ay, az, eta, xi, u_r, u_e, u_x, inv_sc
        real(sp) :: rf, ef, xf, omr, ome, omx
        real(sp) :: wr0, wr1, wr2, wr3, we(0:3), wx(0:3), w, sx, sy, sz
        integer :: ir, ie, ix, je, kx
        r2 = x*x + y*y + z*z; ax = abs(x); ay = abs(y); az = abs(z)
        rho = sqrt(x*x + y*y); rval = sqrt(r2)
        eta = az / (az + rho); xi = ay / (ax + ay + 1.0e-300_dp)
        u_r = (0.5_dp * log(r2) - lnrminp) * inv_lnrstep
        u_e = eta * inv_etastep; u_x = xi * inv_xistep
        ir = min(max(int(u_r) + 1, 1), NR - 1)
        ie = min(max(int(u_e) + 1, 1), NE - 1)
        ix = min(max(int(u_x) + 1, 1), NX - 1)
        rf = real(u_r - dble(ir - 1), sp); omr = 1.0_sp - rf
        ef = real(u_e - dble(ie - 1), sp); ome = 1.0_sp - ef
        xf = real(u_x - dble(ix - 1), sp); omx = 1.0_sp - xf
        wr0 = (omr*omr*omr)*(1.0_sp/6.0_sp); wr1 = ((3.0_sp*rf-6.0_sp)*rf*rf+4.0_sp)*(1.0_sp/6.0_sp)
        wr2 = (((-3.0_sp*rf+3.0_sp)*rf+3.0_sp)*rf+1.0_sp)*(1.0_sp/6.0_sp); wr3 = (rf*rf*rf)*(1.0_sp/6.0_sp)
        we(0) = (ome*ome*ome)*(1.0_sp/6.0_sp); we(1) = ((3.0_sp*ef-6.0_sp)*ef*ef+4.0_sp)*(1.0_sp/6.0_sp)
        we(2) = (((-3.0_sp*ef+3.0_sp)*ef+3.0_sp)*ef+1.0_sp)*(1.0_sp/6.0_sp); we(3) = (ef*ef*ef)*(1.0_sp/6.0_sp)
        wx(0) = (omx*omx*omx)*(1.0_sp/6.0_sp); wx(1) = ((3.0_sp*xf-6.0_sp)*xf*xf+4.0_sp)*(1.0_sp/6.0_sp)
        wx(2) = (((-3.0_sp*xf+3.0_sp)*xf+3.0_sp)*xf+1.0_sp)*(1.0_sp/6.0_sp); wx(3) = (xf*xf*xf)*(1.0_sp/6.0_sp)
        sx = 0.0_sp; sy = 0.0_sp; sz = 0.0_sp
        do kx = 0, 3
            do je = 0, 3
                w = wx(kx) * we(je)
                sx = sx + w * (wr0*cx32(ir-1, ie-1+je, ix-1+kx) + wr1*cx32(ir, ie-1+je, ix-1+kx) &
                             + wr2*cx32(ir+1, ie-1+je, ix-1+kx) + wr3*cx32(ir+2, ie-1+je, ix-1+kx))
                sy = sy + w * (wr0*cy32(ir-1, ie-1+je, ix-1+kx) + wr1*cy32(ir, ie-1+je, ix-1+kx) &
                             + wr2*cy32(ir+1, ie-1+je, ix-1+kx) + wr3*cy32(ir+2, ie-1+je, ix-1+kx))
                sz = sz + w * (wr0*cz32(ir-1, ie-1+je, ix-1+kx) + wr1*cz32(ir, ie-1+je, ix-1+kx) &
                             + wr2*cz32(ir+1, ie-1+je, ix-1+kx) + wr3*cz32(ir+2, ie-1+je, ix-1+kx))
            end do
        end do
        inv_sc = -1.0_dp / (rc3 + r2 * rval)
        vx = x * dble(sx) * inv_sc; vy = y * dble(sy) * inv_sc; vz = z * dble(sz) * inv_sc
    end subroutine eval_f32_3spl

    pure subroutine eval_f64_1phi(x, y, z, vx, vy, vz)
        real(dp), intent(in) :: x, y, z
        real(dp), intent(out) :: vx, vy, vz
        real(dp) :: r2, rval, rho, ax, ay, az, eta, xi, u_r, u_e, u_x
        real(dp) :: rf, ef, xf, omr, ome, omx
        real(dp) :: wr0, wr1, wr2, wr3, dwr0, dwr1, dwr2, dwr3
        real(dp) :: we(0:3), dwe(0:3), wx(0:3), dwx(0:3)
        real(dp) :: sr, se, sx, val, dval, dr, de, dx
        real(dp) :: inv_azr, inv_axy, inv_r2, inv_rho, dphi_dr, dphi_de, dphi_dx
        integer :: ir, ie, ix, je, kx
        r2 = x*x + y*y + z*z; ax = abs(x); ay = abs(y); az = abs(z)
        rho = sqrt(x*x + y*y); rval = sqrt(r2)
        inv_azr = 1.0_dp / (az + rho)
        inv_axy = 1.0_dp / (ax + ay + 1.0e-300_dp)
        eta = az * inv_azr; xi = ay * inv_axy
        u_r = (0.5_dp * log(r2) - lnrminp) * inv_lnrstep
        u_e = eta * inv_etastep; u_x = xi * inv_xistep
        ir = min(max(int(u_r) + 1, 1), NR - 1)
        ie = min(max(int(u_e) + 1, 1), NE - 1)
        ix = min(max(int(u_x) + 1, 1), NX - 1)
        rf = u_r - dble(ir - 1); omr = 1.0_dp - rf
        ef = u_e - dble(ie - 1); ome = 1.0_dp - ef
        xf = u_x - dble(ix - 1); omx = 1.0_dp - xf
        wr0 = (omr*omr*omr)*(1.0_dp/6.0_dp); wr1 = ((3.0_dp*rf-6.0_dp)*rf*rf+4.0_dp)*(1.0_dp/6.0_dp)
        wr2 = (((-3.0_dp*rf+3.0_dp)*rf+3.0_dp)*rf+1.0_dp)*(1.0_dp/6.0_dp); wr3 = (rf*rf*rf)*(1.0_dp/6.0_dp)
        dwr0 = -0.5_dp*omr*omr; dwr1 = (1.5_dp*rf - 2.0_dp)*rf; dwr2 = (-1.5_dp*rf + 1.0_dp)*rf + 0.5_dp; dwr3 = 0.5_dp*rf*rf
        we(0) = (ome*ome*ome)*(1.0_dp/6.0_dp); we(1) = ((3.0_dp*ef-6.0_dp)*ef*ef+4.0_dp)*(1.0_dp/6.0_dp)
        we(2) = (((-3.0_dp*ef+3.0_dp)*ef+3.0_dp)*ef+1.0_dp)*(1.0_dp/6.0_dp); we(3) = (ef*ef*ef)*(1.0_dp/6.0_dp)
        dwe(0) = -0.5_dp*ome*ome; dwe(1) = (1.5_dp*ef - 2.0_dp)*ef; dwe(2) = (-1.5_dp*ef + 1.0_dp)*ef + 0.5_dp; dwe(3) = 0.5_dp*ef*ef
        wx(0) = (omx*omx*omx)*(1.0_dp/6.0_dp); wx(1) = ((3.0_dp*xf-6.0_dp)*xf*xf+4.0_dp)*(1.0_dp/6.0_dp)
        wx(2) = (((-3.0_dp*xf+3.0_dp)*xf+3.0_dp)*xf+1.0_dp)*(1.0_dp/6.0_dp); wx(3) = (xf*xf*xf)*(1.0_dp/6.0_dp)
        dwx(0) = -0.5_dp*omx*omx; dwx(1) = (1.5_dp*xf - 2.0_dp)*xf; dwx(2) = (-1.5_dp*xf + 1.0_dp)*xf + 0.5_dp; dwx(3) = 0.5_dp*xf*xf

        dr = 0.0_dp; de = 0.0_dp; dx = 0.0_dp
        do kx = 0, 3
            sr = 0.0_dp; se = 0.0_dp; sx = 0.0_dp
            do je = 0, 3
                val = wr0*cphi(ir-1, ie-1+je, ix-1+kx) + wr1*cphi(ir, ie-1+je, ix-1+kx) &
                    + wr2*cphi(ir+1, ie-1+je, ix-1+kx) + wr3*cphi(ir+2, ie-1+je, ix-1+kx)
                dval = dwr0*cphi(ir-1, ie-1+je, ix-1+kx) + dwr1*cphi(ir, ie-1+je, ix-1+kx) &
                     + dwr2*cphi(ir+1, ie-1+je, ix-1+kx) + dwr3*cphi(ir+2, ie-1+je, ix-1+kx)
                sr = sr + we(je) * dval
                se = se + dwe(je) * val
                sx = sx + we(je) * val
            end do
            dr = dr + wx(kx) * sr
            de = de + wx(kx) * se
            dx = dx + dwx(kx) * sx
        end do
        dphi_dr = dr * inv_lnrstep / r2
        dphi_de = de * inv_etastep * inv_azr * inv_azr
        dphi_dx = dx * inv_xistep  * inv_axy * inv_axy
        inv_rho = 1.0_dp / (rho + 1.0e-300_dp)
        vx = -(dphi_dr * x - dphi_de * az * x * inv_rho - dphi_dx * ay * sign(1.0_dp, x))
        vy = -(dphi_dr * y - dphi_de * az * y * inv_rho + dphi_dx * ax * sign(1.0_dp, y))
        vz = -(dphi_dr * z + dphi_de * rho * sign(1.0_dp, z))
    end subroutine eval_f64_1phi

    pure subroutine eval_f32_1phi(x, y, z, vx, vy, vz)
        real(dp), intent(in) :: x, y, z
        real(dp), intent(out) :: vx, vy, vz
        real(dp) :: r2, rval, rho, ax, ay, az, eta, xi, u_r, u_e, u_x
        real(sp) :: rf, ef, xf, omr, ome, omx
        real(sp) :: wr0, wr1, wr2, wr3, dwr0, dwr1, dwr2, dwr3
        real(sp) :: we(0:3), dwe(0:3), wx(0:3), dwx(0:3)
        real(sp) :: sr, se, sx, val, dval, dr, de, dx
        real(dp) :: inv_azr, inv_axy, inv_rho, dphi_dr, dphi_de, dphi_dx
        integer :: ir, ie, ix, je, kx
        r2 = x*x + y*y + z*z; ax = abs(x); ay = abs(y); az = abs(z)
        rho = sqrt(x*x + y*y); rval = sqrt(r2)
        inv_azr = 1.0_dp / (az + rho)
        inv_axy = 1.0_dp / (ax + ay + 1.0e-300_dp)
        eta = az * inv_azr; xi = ay * inv_axy
        u_r = (0.5_dp * log(r2) - lnrminp) * inv_lnrstep
        u_e = eta * inv_etastep; u_x = xi * inv_xistep
        ir = min(max(int(u_r) + 1, 1), NR - 1)
        ie = min(max(int(u_e) + 1, 1), NE - 1)
        ix = min(max(int(u_x) + 1, 1), NX - 1)
        rf = real(u_r - dble(ir - 1), sp); omr = 1.0_sp - rf
        ef = real(u_e - dble(ie - 1), sp); ome = 1.0_sp - ef
        xf = real(u_x - dble(ix - 1), sp); omx = 1.0_sp - xf
        wr0 = (omr*omr*omr)*(1.0_sp/6.0_sp); wr1 = ((3.0_sp*rf-6.0_sp)*rf*rf+4.0_sp)*(1.0_sp/6.0_sp)
        wr2 = (((-3.0_sp*rf+3.0_sp)*rf+3.0_sp)*rf+1.0_sp)*(1.0_sp/6.0_sp); wr3 = (rf*rf*rf)*(1.0_sp/6.0_sp)
        dwr0 = -0.5_sp*omr*omr; dwr1 = (1.5_sp*rf - 2.0_sp)*rf; dwr2 = (-1.5_sp*rf + 1.0_sp)*rf + 0.5_sp; dwr3 = 0.5_sp*rf*rf
        we(0) = (ome*ome*ome)*(1.0_sp/6.0_sp); we(1) = ((3.0_sp*ef-6.0_sp)*ef*ef+4.0_sp)*(1.0_sp/6.0_sp)
        we(2) = (((-3.0_sp*ef+3.0_sp)*ef+3.0_sp)*ef+1.0_sp)*(1.0_sp/6.0_sp); we(3) = (ef*ef*ef)*(1.0_sp/6.0_sp)
        dwe(0) = -0.5_sp*ome*ome; dwe(1) = (1.5_sp*ef - 2.0_sp)*ef; dwe(2) = (-1.5_sp*ef + 1.0_sp)*ef + 0.5_sp; dwe(3) = 0.5_sp*ef*ef
        wx(0) = (omx*omx*omx)*(1.0_sp/6.0_sp); wx(1) = ((3.0_sp*xf-6.0_sp)*xf*xf+4.0_sp)*(1.0_sp/6.0_sp)
        wx(2) = (((-3.0_sp*xf+3.0_sp)*xf+3.0_sp)*xf+1.0_sp)*(1.0_sp/6.0_sp); wx(3) = (xf*xf*xf)*(1.0_sp/6.0_sp)
        dwx(0) = -0.5_sp*omx*omx; dwx(1) = (1.5_sp*xf - 2.0_sp)*xf; dwx(2) = (-1.5_sp*xf + 1.0_sp)*xf + 0.5_sp; dwx(3) = 0.5_sp*xf*xf

        dr = 0.0_sp; de = 0.0_sp; dx = 0.0_sp
        do kx = 0, 3
            sr = 0.0_sp; se = 0.0_sp; sx = 0.0_sp
            do je = 0, 3
                val = wr0*cphi32(ir-1, ie-1+je, ix-1+kx) + wr1*cphi32(ir, ie-1+je, ix-1+kx) &
                    + wr2*cphi32(ir+1, ie-1+je, ix-1+kx) + wr3*cphi32(ir+2, ie-1+je, ix-1+kx)
                dval = dwr0*cphi32(ir-1, ie-1+je, ix-1+kx) + dwr1*cphi32(ir, ie-1+je, ix-1+kx) &
                     + dwr2*cphi32(ir+1, ie-1+je, ix-1+kx) + dwr3*cphi32(ir+2, ie-1+je, ix-1+kx)
                sr = sr + we(je) * dval
                se = se + dwe(je) * val
                sx = sx + we(je) * val
            end do
            dr = dr + wx(kx) * sr
            de = de + wx(kx) * se
            dx = dx + dwx(kx) * sx
        end do
        dphi_dr = dble(dr) * inv_lnrstep / r2
        dphi_de = dble(de) * inv_etastep * inv_azr * inv_azr
        dphi_dx = dble(dx) * inv_xistep  * inv_axy * inv_axy
        inv_rho = 1.0_dp / (rho + 1.0e-300_dp)
        vx = -(dphi_dr * x - dphi_de * az * x * inv_rho - dphi_dx * ay * sign(1.0_dp, x))
        vy = -(dphi_dr * y - dphi_de * az * y * inv_rho + dphi_dx * ax * sign(1.0_dp, y))
        vz = -(dphi_dr * z + dphi_de * rho * sign(1.0_dp, z))
    end subroutine eval_f32_1phi

end program bench_tier1b_l1hot
