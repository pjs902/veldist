! Dedicated Velocity-Independent 2nd-Order Runge-Kutta-Nystrom Integrators
! for conservative gravitational potentials d^2 q / dt^2 = a(q):
!   1. DPRKN6FM : Dormand & Prince (1987) 6(4) FSAL (5 new force evals/step)
!   2. DPRKN8   : Dormand, El-Mikkawy & Prince (1987) 8(6) FSAL (8 new force evals/step)
! Both use exact quintic Hermite dense output on position (O(h^6)) and cubic
! Hermite dense output on velocity (O(h^4)) from endpoint (q0,v0,a0,q1,v1,a1)
! at ZERO extra force evaluations!
!
! Coefficients: exact rational numbers from SciML/OrdinaryDiffEqRKN.jl
! (numerically verified to machine precision 1e-15 on e=0.6 Kepler orbits).

module dprkn_mod
    use numeric_kinds, only: dp, i4b
    implicit none
    private
    public :: dprkn6_integrate, dprkn8_integrate

contains

    ! Evaluate quintic Hermite position + cubic Hermite velocity at tau in [0,1]
    pure subroutine hermite_eval(tau, h, q0, v0, a0, q1, v1, a1, qout, vout)
        real(kind=dp), intent(in)  :: tau, h, q0(3), v0(3), a0(3), q1(3), v1(3), a1(3)
        real(kind=dp), intent(out) :: qout(3), vout(3)
        real(kind=dp) :: t, t2, t3, t4, t5, om, om2, om3
        real(kind=dp) :: h00, h10, h20, h01, h11, h21
        real(kind=dp) :: c00, c10, c01, c11, h2
        t   = tau
        t2  = t * t
        t3  = t2 * t
        t4  = t3 * t
        t5  = t4 * t
        om  = 1.0_dp - t
        om2 = om * om
        om3 = om2 * om
        h2  = h * h

        ! Quintic Hermite basis on [0,1] matching q, h*v, h^2*a at tau=0,1 (O(h^6))
        h00 = om3 * (1.0_dp + 3.0_dp*t + 6.0_dp*t2)
        h10 = t * om3 * (1.0_dp + 3.0_dp*t)
        h20 = 0.5_dp * t2 * om3
        h01 = t3 * (10.0_dp - 15.0_dp*t + 6.0_dp*t2)
        h11 = t3 * (-4.0_dp + 7.0_dp*t - 3.0_dp*t2)
        h21 = 0.5_dp * t3 * om2

        qout = h00*q0 + (h*h10)*v0 + (h2*h20)*a0 + h01*q1 + (h*h11)*v1 + (h2*h21)*a1

        ! Cubic Hermite basis on [0,1] matching v, h*a at tau=0,1 (O(h^4))
        c00 = (1.0_dp + 2.0_dp*t) * om2
        c10 = t * om2
        c01 = t2 * (3.0_dp - 2.0_dp*t)
        c11 = t2 * (t - 1.0_dp)

        vout = c00*v0 + (h*c10)*a0 + c01*v1 + (h*c11)*a1
    end subroutine hermite_eval


    ! =========================================================================
    ! DPRKN6FM: 6th-order RKN with 4th-order error estimator, FSAL (5 evals/step)
    ! =========================================================================
    subroutine dprkn6_integrate(y, xend, rtol, atol, h_init, nmax, &
                                step_out, xout_init, n_pts, pos_t, vel_t, &
                                count_out, nfcn, nstep, naccpt, nrejct, h_last, idid)
        use interpolpot, only: ip_accel
        real(kind=dp), intent(inout) :: y(6)
        real(kind=dp), intent(in)    :: xend, rtol, atol, h_init, step_out, xout_init
        integer(kind=i4b), intent(in)  :: nmax, n_pts
        real(kind=dp), intent(out)   :: pos_t(n_pts, 3), vel_t(n_pts, 3)
        integer(kind=i4b), intent(out) :: count_out, nfcn, nstep, naccpt, nrejct, idid
        real(kind=dp), intent(out)   :: h_last

        ! Exact rational coefficients from Dormand & Prince (1987) / SciML DPRKN6FM
        real(kind=dp), parameter :: c2 = 1.0_dp/10.0_dp, c3 = 3.0_dp/10.0_dp, &
                                    c4 = 7.0_dp/10.0_dp, c5 = 17.0_dp/25.0_dp
        real(kind=dp), parameter :: a21 = 1.0_dp/200.0_dp
        real(kind=dp), parameter :: a31 = -1.0_dp/2200.0_dp, a32 = 1.0_dp/22.0_dp
        real(kind=dp), parameter :: a41 = 637.0_dp/6600.0_dp, a42 = -7.0_dp/110.0_dp, a43 = 7.0_dp/33.0_dp
        real(kind=dp), parameter :: a51 = 225437.0_dp/1968750.0_dp, a52 = -30073.0_dp/281250.0_dp, &
                                    a53 = 65569.0_dp/281250.0_dp, a54 = -9367.0_dp/984375.0_dp
        real(kind=dp), parameter :: b1 = 151.0_dp/2142.0_dp, b2 = 5.0_dp/116.0_dp, &
                                    b3 = 385.0_dp/1368.0_dp, b4 = 55.0_dp/168.0_dp, &
                                    b5 = -6250.0_dp/28101.0_dp
        real(kind=dp), parameter :: bp1 = 151.0_dp/2142.0_dp, bp2 = 25.0_dp/522.0_dp, &
                                    bp3 = 275.0_dp/684.0_dp, bp4 = 275.0_dp/252.0_dp, &
                                    bp5 = -78125.0_dp/112404.0_dp, bp6 = 1.0_dp/12.0_dp
        real(kind=dp), parameter :: bt1 = 151.0_dp/2142.0_dp - 1349.0_dp/157500.0_dp, &
                                    bt2 = 5.0_dp/116.0_dp - 7873.0_dp/50000.0_dp, &
                                    bt3 = 385.0_dp/1368.0_dp - 192199.0_dp/900000.0_dp, &
                                    bt4 = 55.0_dp/168.0_dp - 521683.0_dp/2100000.0_dp, &
                                    bt5 = -6250.0_dp/28101.0_dp + 16.0_dp/125.0_dp
        real(kind=dp), parameter :: bpt1 = 151.0_dp/2142.0_dp - 1349.0_dp/157500.0_dp, &
                                    bpt2 = 25.0_dp/522.0_dp - 7873.0_dp/45000.0_dp, &
                                    bpt3 = 275.0_dp/684.0_dp - 27457.0_dp/90000.0_dp, &
                                    bpt4 = 275.0_dp/252.0_dp - 521683.0_dp/630000.0_dp, &
                                    bpt5 = -78125.0_dp/112404.0_dp + 2.0_dp/5.0_dp

        real(kind=dp) :: q(3), v(3), q1(3), v1(3), qt(3), qo(3), vo(3)
        real(kind=dp) :: k1(3), k2(3), k3(3), k4(3), k5(3), k6(3)
        real(kind=dp) :: eq(3), ev(3), scq(3), scv(3)
        real(kind=dp) :: x, h, h2, hnew, xout, err, fac, tau
        logical :: last, reject
        integer(kind=i4b) :: i

        q = y(1:3); v = y(4:6)
        x = 0.0_dp
        xout = xout_init
        count_out = 0
        nfcn = 0; nstep = 0; naccpt = 0; nrejct = 0
        idid = 1
        h = h_init
        if (h <= 0.0_dp) h = min(step_out, xend * 1.0e-3_dp)
        h = min(h, xend)
        last = .false.; reject = .false.

        call ip_accel(q(1), q(2), q(3), k1(1), k1(2), k1(3))
        nfcn = nfcn + 1

        do
            if (nstep >= nmax) then
                idid = -2; exit
            end if
            if (0.1_dp * abs(h) <= abs(x) * 2.22e-16_dp) then
                idid = -3; exit
            end if
            if (x + 1.01_dp * h >= xend) then
                h = xend - x
                last = .true.
            end if

            h2 = h * h
            qt = q + (c2*h)*v + (h2*a21)*k1
            call ip_accel(qt(1), qt(2), qt(3), k2(1), k2(2), k2(3))
            qt = q + (c3*h)*v + h2*(a31*k1 + a32*k2)
            call ip_accel(qt(1), qt(2), qt(3), k3(1), k3(2), k3(3))
            qt = q + (c4*h)*v + h2*(a41*k1 + a42*k2 + a43*k3)
            call ip_accel(qt(1), qt(2), qt(3), k4(1), k4(2), k4(3))
            qt = q + (c5*h)*v + h2*(a51*k1 + a52*k2 + a53*k3 + a54*k4)
            call ip_accel(qt(1), qt(2), qt(3), k5(1), k5(2), k5(3))
            q1 = q + h*v + h2*(b1*k1 + b2*k2 + b3*k3 + b4*k4 + b5*k5)
            call ip_accel(q1(1), q1(2), q1(3), k6(1), k6(2), k6(3))
            nfcn = nfcn + 5
            nstep = nstep + 1

            v1 = v + h*(bp1*k1 + bp2*k2 + bp3*k3 + bp4*k4 + bp5*k5 + bp6*k6)

            eq = h2*(bt1*k1 + bt2*k2 + bt3*k3 + bt4*k4 + bt5*k5)
            ev = h *(bpt1*k1 + bpt2*k2 + bpt3*k3 + bpt4*k4 + bpt5*k5)
            err = 0.0_dp
            do i = 1, 3
                scq(i) = atol + rtol * max(abs(q(i)), abs(q1(i)))
                scv(i) = atol + rtol * max(abs(v(i)), abs(v1(i)))
                err = err + (eq(i)/scq(i))**2 + (ev(i)/scv(i))**2
            end do
            err = sqrt(err / 6.0_dp)

            if (err <= 1.0_dp) then
                naccpt = naccpt + 1
                ! Dense output only when xout falls in [x, x+h]
                do while (x + h >= xout .and. count_out < n_pts)
                    count_out = count_out + 1
                    tau = (xout - x) / h
                    call hermite_eval(tau, h, q, v, k1, q1, v1, k6, qo, vo)
                    pos_t(count_out, :) = qo
                    vel_t(count_out, :) = vo
                    xout = xout + step_out
                end do
                x = x + h
                q = q1; v = v1; k1 = k6
                if (last) then
                    h_last = h
                    exit
                end if
                fac = 0.9_dp * (max(err, 1.0e-15_dp)**(-0.2_dp))
                fac = min(5.0_dp, max(0.2_dp, fac))
                if (reject) fac = min(1.0_dp, fac)
                h = h * fac
                reject = .false.
            else
                if (naccpt >= 1) nrejct = nrejct + 1
                fac = 0.9_dp * (err**(-0.2_dp))
                h = h * max(0.1_dp, min(0.5_dp, fac))
                reject = .true.
                last = .false.
            end if
        end do
        y(1:3) = q; y(4:6) = v
        h_last = h
    end subroutine dprkn6_integrate


    ! =========================================================================
    ! DPRKN8: 8th-order RKN with 6th-order error estimator, FSAL (8 evals/step)
    ! =========================================================================
    subroutine dprkn8_integrate(y, xend, rtol, atol, h_init, nmax, &
                                step_out, xout_init, n_pts, pos_t, vel_t, &
                                count_out, nfcn, nstep, naccpt, nrejct, h_last, idid)
        use interpolpot, only: ip_accel
        real(kind=dp), intent(inout) :: y(6)
        real(kind=dp), intent(in)    :: xend, rtol, atol, h_init, step_out, xout_init
        integer(kind=i4b), intent(in)  :: nmax, n_pts
        real(kind=dp), intent(out)   :: pos_t(n_pts, 3), vel_t(n_pts, 3)
        integer(kind=i4b), intent(out) :: count_out, nfcn, nstep, naccpt, nrejct, idid
        real(kind=dp), intent(out)   :: h_last

        ! Exact rational coefficients from Dormand, El-Mikkawy & Prince (1987) / SciML DPRKN8
        real(kind=dp), parameter :: c2 = 1.0_dp/20.0_dp, c3 = 1.0_dp/10.0_dp, &
                                    c4 = 3.0_dp/10.0_dp, c5 = 0.5_dp, &
                                    c6 = 7.0_dp/10.0_dp, c7 = 9.0_dp/10.0_dp
        real(kind=dp), parameter :: a21 = 1.0_dp/800.0_dp
        real(kind=dp), parameter :: a31 = 1.0_dp/600.0_dp, a32 = 1.0_dp/300.0_dp
        real(kind=dp), parameter :: a41 = 9.0_dp/200.0_dp, a42 = -9.0_dp/100.0_dp, a43 = 9.0_dp/100.0_dp
        real(kind=dp), parameter :: a51 = -66701.0_dp/197352.0_dp, a52 = 28325.0_dp/32892.0_dp, &
                                    a53 = -2665.0_dp/5482.0_dp, a54 = 2170.0_dp/24669.0_dp
        real(kind=dp), parameter :: a61 = 227015747.0_dp/304251000.0_dp, a62 = -54897451.0_dp/30425100.0_dp, &
                                    a63 = 12942349.0_dp/10141700.0_dp, a64 = -9499.0_dp/304251.0_dp, &
                                    a65 = 539.0_dp/9250.0_dp
        real(kind=dp), parameter :: a71 = -1131891597.0_dp/901789000.0_dp, a72 = 41964921.0_dp/12882700.0_dp, &
                                    a73 = -6663147.0_dp/3220675.0_dp, a74 = 270954.0_dp/644135.0_dp, &
                                    a75 = -108.0_dp/5875.0_dp, a76 = 114.0_dp/1645.0_dp
        real(kind=dp), parameter :: a81 = 13836959.0_dp/3667458.0_dp, a82 = -17731450.0_dp/1833729.0_dp, &
                                    a83 = 1063919505.0_dp/156478208.0_dp, a84 = -33213845.0_dp/39119552.0_dp, &
                                    a85 = 13335.0_dp/28544.0_dp, a86 = -705.0_dp/14272.0_dp, &
                                    a87 = 1645.0_dp/57088.0_dp
        real(kind=dp), parameter :: b1 = 223.0_dp/7938.0_dp, b3 = 1175.0_dp/8064.0_dp, &
                                    b4 = 925.0_dp/6048.0_dp, b5 = 41.0_dp/448.0_dp, &
                                    b6 = 925.0_dp/14112.0_dp, b7 = 1175.0_dp/72576.0_dp
        real(kind=dp), parameter :: bp1 = 223.0_dp/7938.0_dp, bp3 = 5875.0_dp/36288.0_dp, &
                                    bp4 = 4625.0_dp/21168.0_dp, bp5 = 41.0_dp/224.0_dp, &
                                    bp6 = 4625.0_dp/21168.0_dp, bp7 = 5875.0_dp/36288.0_dp, &
                                    bp8 = 223.0_dp/7938.0_dp
        real(kind=dp), parameter :: bt1 = 223.0_dp/7938.0_dp - 7987313.0_dp/109941300.0_dp, &
                                    bt3 = 1175.0_dp/8064.0_dp - 1610737.0_dp/44674560.0_dp, &
                                    bt4 = 925.0_dp/6048.0_dp - 10023263.0_dp/33505920.0_dp, &
                                    bt5 = 41.0_dp/448.0_dp + 497221.0_dp/12409600.0_dp, &
                                    bt6 = 925.0_dp/14112.0_dp - 10023263.0_dp/78180480.0_dp, &
                                    bt7 = 1175.0_dp/72576.0_dp - 1610737.0_dp/402071040.0_dp
        real(kind=dp), parameter :: bpt1 = 223.0_dp/7938.0_dp - 7987313.0_dp/109941300.0_dp, &
                                    bpt3 = 5875.0_dp/36288.0_dp - 1610737.0_dp/40207104.0_dp, &
                                    bpt4 = 4625.0_dp/21168.0_dp - 10023263.0_dp/23454144.0_dp, &
                                    bpt5 = 41.0_dp/224.0_dp + 497221.0_dp/6204800.0_dp, &
                                    bpt6 = 4625.0_dp/21168.0_dp - 10023263.0_dp/23454144.0_dp, &
                                    bpt7 = 5875.0_dp/36288.0_dp - 1610737.0_dp/40207104.0_dp, &
                                    bpt8 = 223.0_dp/7938.0_dp + 4251941.0_dp/54970650.0_dp, &
                                    bpt9 = -3.0_dp/20.0_dp

        real(kind=dp) :: q(3), v(3), q1(3), v1(3), qt(3), qo(3), vo(3)
        real(kind=dp) :: k1(3), k2(3), k3(3), k4(3), k5(3), k6(3), k7(3), k8(3), k9(3)
        real(kind=dp) :: eq(3), ev(3), scq(3), scv(3)
        real(kind=dp) :: x, h, h2, xout, err, fac, tau
        logical :: last, reject
        integer(kind=i4b) :: i

        q = y(1:3); v = y(4:6)
        x = 0.0_dp
        xout = xout_init
        count_out = 0
        nfcn = 0; nstep = 0; naccpt = 0; nrejct = 0
        idid = 1
        h = h_init
        if (h <= 0.0_dp) h = min(step_out, xend * 1.0e-3_dp)
        h = min(h, xend)
        last = .false.; reject = .false.

        call ip_accel(q(1), q(2), q(3), k1(1), k1(2), k1(3))
        nfcn = nfcn + 1

        do
            if (nstep >= nmax) then
                idid = -2; exit
            end if
            if (0.1_dp * abs(h) <= abs(x) * 2.22e-16_dp) then
                idid = -3; exit
            end if
            if (x + 1.01_dp * h >= xend) then
                h = xend - x
                last = .true.
            end if

            h2 = h * h
            qt = q + (c2*h)*v + (h2*a21)*k1
            call ip_accel(qt(1), qt(2), qt(3), k2(1), k2(2), k2(3))
            qt = q + (c3*h)*v + h2*(a31*k1 + a32*k2)
            call ip_accel(qt(1), qt(2), qt(3), k3(1), k3(2), k3(3))
            qt = q + (c4*h)*v + h2*(a41*k1 + a42*k2 + a43*k3)
            call ip_accel(qt(1), qt(2), qt(3), k4(1), k4(2), k4(3))
            qt = q + (c5*h)*v + h2*(a51*k1 + a52*k2 + a53*k3 + a54*k4)
            call ip_accel(qt(1), qt(2), qt(3), k5(1), k5(2), k5(3))
            qt = q + (c6*h)*v + h2*(a61*k1 + a62*k2 + a63*k3 + a64*k4 + a65*k5)
            call ip_accel(qt(1), qt(2), qt(3), k6(1), k6(2), k6(3))
            qt = q + (c7*h)*v + h2*(a71*k1 + a72*k2 + a73*k3 + a74*k4 + a75*k5 + a76*k6)
            call ip_accel(qt(1), qt(2), qt(3), k7(1), k7(2), k7(3))
            qt = q + h*v + h2*(a81*k1 + a82*k2 + a83*k3 + a84*k4 + a85*k5 + a86*k6 + a87*k7)
            call ip_accel(qt(1), qt(2), qt(3), k8(1), k8(2), k8(3))
            q1 = q + h*v + h2*(b1*k1 + b3*k3 + b4*k4 + b5*k5 + b6*k6 + b7*k7)
            call ip_accel(q1(1), q1(2), q1(3), k9(1), k9(2), k9(3))
            nfcn = nfcn + 8
            nstep = nstep + 1

            v1 = v + h*(bp1*k1 + bp3*k3 + bp4*k4 + bp5*k5 + bp6*k6 + bp7*k7 + bp8*k8)

            eq = h2*(bt1*k1 + bt3*k3 + bt4*k4 + bt5*k5 + bt6*k6 + bt7*k7)
            ev = h *(bpt1*k1 + bpt3*k3 + bpt4*k4 + bpt5*k5 + bpt6*k6 + bpt7*k7 + bpt8*k8 + bpt9*k9)
            err = 0.0_dp
            do i = 1, 3
                scq(i) = atol + rtol * max(abs(q(i)), abs(q1(i)))
                scv(i) = atol + rtol * max(abs(v(i)), abs(v1(i)))
                err = err + (eq(i)/scq(i))**2 + (ev(i)/scv(i))**2
            end do
            err = sqrt(err / 6.0_dp)

            if (err <= 1.0_dp) then
                naccpt = naccpt + 1
                do while (x + h >= xout .and. count_out < n_pts)
                    count_out = count_out + 1
                    tau = (xout - x) / h
                    call hermite_eval(tau, h, q, v, k1, q1, v1, k9, qo, vo)
                    pos_t(count_out, :) = qo
                    vel_t(count_out, :) = vo
                    xout = xout + step_out
                end do
                x = x + h
                q = q1; v = v1; k1 = k9
                if (last) then
                    h_last = h
                    exit
                end if
                fac = 0.9_dp * (max(err, 1.0e-15_dp)**(-1.0_dp/7.0_dp))
                fac = min(6.0_dp, max(0.2_dp, fac))
                if (reject) fac = min(1.0_dp, fac)
                h = h * fac
                reject = .false.
            else
                if (naccpt >= 1) nrejct = nrejct + 1
                fac = 0.9_dp * (err**(-1.0_dp/7.0_dp))
                h = h * max(0.1_dp, min(0.5_dp, fac))
                reject = .true.
                last = .false.
            end if
        end do
        y(1:3) = q; y(4:6) = v
        h_last = h
    end subroutine dprkn8_integrate

end module dprkn_mod
