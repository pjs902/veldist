! Dedicated Velocity-Independent 2nd-Order Runge-Kutta-Nystrom Integrators (v2)
! Optimizations over v1:
!   1. Hoisted monomial quintic/cubic Hermite dense output:
!      - Polynomial coefficients cq0..cq5(3) and cv0..cv3(3) computed ONCE per
!        accepted step that contains >=1 output sample.
!      - Zero divisions inside the sample loop (tau += dtau, Horner eval).
!   2. Hairer/Gustafsson PI step-size controller (beta=0.04, expo1=1/7-0.75*beta)
!      to damp step-size oscillation and cut step rejections on C^2 B-spline
!      potentials.
!
! Coefficients: exact rational numbers from Dormand, El-Mikkawy & Prince (1987)
! / SciML OrdinaryDiffEqRKN.jl.

module dprkn_mod
    use numeric_kinds, only: dp, i4b
    implicit none
    private
    public :: dprkn8_integrate, dprkn8_integrate_i

contains

    ! =========================================================================
    ! DPRKN8 with hoisted monomial Hermite + Hairer/Gustafsson PI controller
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

        call dprkn8_core(y, xend, rtol, atol, h_init, nmax, &
                         step_out, xout_init, n_pts, pos_t, vel_t, &
                         count_out, nfcn, nstep, naccpt, nrejct, h_last, idid, .true.)
    end subroutine dprkn8_integrate

    ! Same hoisted Hermite, pure I-controller (for clean ablation of Hermite vs PI)
    subroutine dprkn8_integrate_i(y, xend, rtol, atol, h_init, nmax, &
                                  step_out, xout_init, n_pts, pos_t, vel_t, &
                                  count_out, nfcn, nstep, naccpt, nrejct, h_last, idid)
        use interpolpot, only: ip_accel
        real(kind=dp), intent(inout) :: y(6)
        real(kind=dp), intent(in)    :: xend, rtol, atol, h_init, step_out, xout_init
        integer(kind=i4b), intent(in)  :: nmax, n_pts
        real(kind=dp), intent(out)   :: pos_t(n_pts, 3), vel_t(n_pts, 3)
        integer(kind=i4b), intent(out) :: count_out, nfcn, nstep, naccpt, nrejct, idid
        real(kind=dp), intent(out)   :: h_last

        call dprkn8_core(y, xend, rtol, atol, h_init, nmax, &
                         step_out, xout_init, n_pts, pos_t, vel_t, &
                         count_out, nfcn, nstep, naccpt, nrejct, h_last, idid, .false.)
    end subroutine dprkn8_integrate_i


    subroutine dprkn8_core(y, xend, rtol, atol, h_init, nmax, &
                           step_out, xout_init, n_pts, pos_t, vel_t, &
                           count_out, nfcn, nstep, naccpt, nrejct, h_last, idid, use_pi)
        use interpolpot, only: ip_accel
        real(kind=dp), intent(inout) :: y(6)
        real(kind=dp), intent(in)    :: xend, rtol, atol, h_init, step_out, xout_init
        integer(kind=i4b), intent(in)  :: nmax, n_pts
        real(kind=dp), intent(out)   :: pos_t(n_pts, 3), vel_t(n_pts, 3)
        integer(kind=i4b), intent(out) :: count_out, nfcn, nstep, naccpt, nrejct, idid
        real(kind=dp), intent(out)   :: h_last
        logical, intent(in)          :: use_pi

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

        ! PI controller parameters (Hairer / Gustafsson)
        real(kind=dp), parameter :: beta_pi = 0.04_dp
        real(kind=dp), parameter :: expo_pi = 1.0_dp/7.0_dp - 0.75_dp * beta_pi
        real(kind=dp), parameter :: expo_i  = 1.0_dp/7.0_dp

        real(kind=dp) :: q(3), v(3), q1(3), v1(3), qt(3)
        real(kind=dp) :: k1(3), k2(3), k3(3), k4(3), k5(3), k6(3), k7(3), k8(3), k9(3)
        real(kind=dp) :: eq(3), ev(3), scq(3), scv(3)
        ! Hoisted monomial Hermite coefficients
        real(kind=dp) :: hv0(3), hv1(3), h2a0(3), h2a1(3), ha0(3), ha1(3)
        real(kind=dp) :: A_c(3), B_c(3), C_c(3), D_c(3), E_c(3)
        real(kind=dp) :: cq2(3), cq3(3), cq4(3), cq5(3)
        real(kind=dp) :: cv2(3), cv3(3)
        real(kind=dp) :: x, xph, h, h2, inv_h, xout, err, fac, facold, tau, dtau
        logical :: last, reject
        integer(kind=i4b) :: i

        q = y(1:3); v = y(4:6)
        x = 0.0_dp
        xout = xout_init
        count_out = 0
        nfcn = 0; nstep = 0; naccpt = 0; nrejct = 0
        idid = 1
        facold = 1.0e-4_dp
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
                xph = x + h
                if (xph >= xout .and. count_out < n_pts) then
                    ! Hoist monomial coefficients ONCE per accepted step
                    inv_h = 1.0_dp / h
                    hv0 = h * v
                    hv1 = h * v1
                    ha0 = h * k1
                    ha1 = h * k9
                    h2a0 = h2 * k1
                    h2a1 = h2 * k9

                    cq2 = 0.5_dp * h2a0
                    A_c = (q1 - q) - hv0 - cq2
                    B_c = (hv1 - hv0) - h2a0
                    C_c = h2a1 - h2a0
                    cq5 =  6.0_dp * A_c - 3.0_dp * B_c + 0.5_dp * C_c
                    cq4 = -15.0_dp * A_c + 7.0_dp * B_c - C_c
                    cq3 =  10.0_dp * A_c - 4.0_dp * B_c + 0.5_dp * C_c

                    D_c = (v1 - v) - ha0
                    E_c = ha1 - ha0
                    cv3 = E_c - 2.0_dp * D_c
                    cv2 = 3.0_dp * D_c - E_c

                    tau  = (xout - x) * inv_h
                    dtau = step_out * inv_h
                    do while (xph >= xout .and. count_out < n_pts)
                        count_out = count_out + 1
                        ! Pure Horner evaluation: 0 divisions, 27 FMAs
                        pos_t(count_out, 1) = q(1) + tau*(hv0(1) + tau*(cq2(1) + tau*(cq3(1) + tau*(cq4(1) + tau*cq5(1)))))
                        pos_t(count_out, 2) = q(2) + tau*(hv0(2) + tau*(cq2(2) + tau*(cq3(2) + tau*(cq4(2) + tau*cq5(2)))))
                        pos_t(count_out, 3) = q(3) + tau*(hv0(3) + tau*(cq2(3) + tau*(cq3(3) + tau*(cq4(3) + tau*cq5(3)))))
                        vel_t(count_out, 1) = v(1) + tau*(ha0(1) + tau*(cv2(1) + tau*cv3(1)))
                        vel_t(count_out, 2) = v(2) + tau*(ha0(2) + tau*(cv2(2) + tau*cv3(2)))
                        vel_t(count_out, 3) = v(3) + tau*(ha0(3) + tau*(cv2(3) + tau*cv3(3)))
                        xout = xout + step_out
                        tau  = tau  + dtau
                    end do
                end if

                x = xph
                q = q1; v = v1; k1 = k9
                if (last) then
                    h_last = h
                    exit
                end if
                if (use_pi) then
                    fac = 0.9_dp * (max(err, 1.0e-15_dp)**(-expo_pi)) * (facold**beta_pi)
                    fac = min(5.0_dp, max(0.2_dp, fac))
                    facold = max(err, 1.0e-4_dp)
                else
                    fac = 0.9_dp * (max(err, 1.0e-15_dp)**(-expo_i))
                    fac = min(6.0_dp, max(0.2_dp, fac))
                end if
                if (reject) fac = min(1.0_dp, fac)
                h = h * fac
                reject = .false.
            else
                if (naccpt >= 1) nrejct = nrejct + 1
                fac = 0.9_dp * (err**(-expo_i))
                h = h * max(0.1_dp, min(0.5_dp, fac))
                reject = .true.
                last = .false.
            end if
        end do
        y(1:3) = q; y(4:6) = v
        h_last = h
    end subroutine dprkn8_core

end module dprkn_mod
