! Standalone real-potential trajectory & conservation probe (Requirement 2b).
! Links against DYNAMITE's iniparam_f, triaxpotent, dmpotent, interpolpotent,
! dop853, and dprkn_integrators on real omega Cen model orblib_012_002.
!
! For 6 representative orbits (IMBH-skimming inner box, inner tube, mid chaotic
! box, mid regular tube, outer box, outer tube), integrates 200 orbital periods
! with 7 arms:
!   1: dop853_ref     (DOP853, tol=1e-12)
!   2: dprkn8_ref     (DPRKN8 Dense76, tol=1e-12)
!   3: dop853_1e5     (DOP853, tol=1e-5)
!   4: dop853_098     (DOP853, tol=0.98e-5, trajectory-noise baseline)
!   5: dprkn8_broken  (Gemini git a62 typo + quintic/cubic Hermite, tol=1e-5)
!   6: dprkn8_hermite (fixed a62 + quintic/cubic Hermite, tol=1e-5)
!   7: dprkn8_1e5     (production DPRKN8 Dense76, tol=1e-5)
!
! Writes:
!   out_dir/traj_summary.csv
!   out_dir/traj_<name>_<arm>.csv  (2000 high-res pts over first 4 periods + 2000 pts over 200 periods)

module traj_probe_state
    use numeric_kinds, only: dp, i4b
    implicit none
    integer(i4b), save :: s_npts = 0, s_cnt = 0
    real(dp), save :: s_step = 0.0_dp, s_xout = 0.0_dp
    real(dp), allocatable, save :: s_pos(:,:), s_vel(:,:)
end module traj_probe_state

subroutine derivs_probe(n, xin, yin, dydx, rpar, ipar)
    use numeric_kinds, only: dp, i4b
    use interpolpot, only: ip_accel
    integer(i4b), intent(in) :: n, ipar(*)
    real(dp), intent(in) :: xin, yin(n), rpar(*)
    real(dp), intent(out) :: dydx(n)
    dydx(1:3) = yin(4:6)
    call ip_accel(yin(1), yin(2), yin(3), dydx(4), dydx(5), dydx(6))
end subroutine derivs_probe

subroutine solout_probe(nr, xold, x, y, n, con, icomp, nd, rpar, ipar, irtrn)
    use numeric_kinds, only: dp, i4b
    use traj_probe_state
    integer(i4b), intent(in) :: nr, n, nd, icomp(nd), ipar(*)
    integer(i4b), intent(inout) :: irtrn
    real(dp), intent(in) :: xold, x, y(n), con(8*nd), rpar(*)
    real(dp) :: y6(6)
    if (nr == 1) then
        s_cnt = 0
        s_xout = s_step
    else
        do while (x >= s_xout .and. s_cnt < s_npts)
            s_cnt = s_cnt + 1
            call contd8_all6(s_xout, con, y6)
            s_pos(s_cnt, :) = y6(1:3)
            s_vel(s_cnt, :) = y6(4:6)
            s_xout = s_xout + s_step
        end do
    end if
end subroutine solout_probe

module dprkn8_legacy_proto
    use numeric_kinds, only: dp, i4b
    implicit none
contains
    ! Copy of Gemini's prototype (broken_a62=.true. reproduces git typo; .false. isolates Hermite dense output)
    subroutine dprkn8_proto_integrate(y, xend, rtol, atol, h_init, nmax, &
                                      step_out, xout_init, n_pts, pos_t, vel_t, &
                                      count_out, nfcn, nstep, naccpt, nrejct, h_last, idid, broken_a62)
        use interpolpot, only: ip_accel
        real(dp), intent(inout) :: y(6)
        real(dp), intent(in)    :: xend, rtol, atol, h_init, step_out, xout_init
        integer(i4b), intent(in) :: nmax, n_pts
        real(dp), intent(out)   :: pos_t(n_pts, 3), vel_t(n_pts, 3)
        integer(i4b), intent(out) :: count_out, nfcn, nstep, naccpt, nrejct, idid
        real(dp), intent(out)   :: h_last
        logical, intent(in)     :: broken_a62

        real(dp), parameter :: c2 = 1.0_dp/20.0_dp, c3 = 1.0_dp/10.0_dp, &
                               c4 = 3.0_dp/10.0_dp, c5 = 0.5_dp, &
                               c6 = 7.0_dp/10.0_dp, c7 = 9.0_dp/10.0_dp
        real(dp), parameter :: a21 = 1.0_dp/800.0_dp
        real(dp), parameter :: a31 = 1.0_dp/600.0_dp, a32 = 1.0_dp/300.0_dp
        real(dp), parameter :: a41 = 9.0_dp/200.0_dp, a42 = -9.0_dp/100.0_dp, a43 = 9.0_dp/100.0_dp
        real(dp), parameter :: a51 = -66701.0_dp/197352.0_dp, a52 = 28325.0_dp/32892.0_dp, &
                               a53 = -2665.0_dp/5482.0_dp, a54 = 2170.0_dp/24669.0_dp
        real(dp), parameter :: a61 = 227015747.0_dp/304251000.0_dp, &
                               a62_ok = -54897451.0_dp/30425100.0_dp, &
                               a62_bad = -54897451.0_dp/304251000.0_dp, &
                               a63 = 12942349.0_dp/10141700.0_dp, a64 = -9499.0_dp/304251.0_dp, &
                               a65 = 539.0_dp/9250.0_dp
        real(dp), parameter :: a71 = -1131891597.0_dp/901789000.0_dp, a72 = 41964921.0_dp/12882700.0_dp, &
                               a73 = -6663147.0_dp/3220675.0_dp, a74 = 270954.0_dp/644135.0_dp, &
                               a75 = -108.0_dp/5875.0_dp, a76 = 114.0_dp/1645.0_dp
        real(dp), parameter :: a81 = 13836959.0_dp/3667458.0_dp, a82 = -17731450.0_dp/1833729.0_dp, &
                               a83 = 1063919505.0_dp/156478208.0_dp, a84 = -33213845.0_dp/39119552.0_dp, &
                               a85 = 13335.0_dp/28544.0_dp, a86 = -705.0_dp/14272.0_dp, &
                               a87 = 1645.0_dp/57088.0_dp
        real(dp), parameter :: b1 = 223.0_dp/7938.0_dp, b3 = 1175.0_dp/8064.0_dp, &
                               b4 = 925.0_dp/6048.0_dp, b5 = 41.0_dp/448.0_dp, &
                               b6 = 925.0_dp/14112.0_dp, b7 = 1175.0_dp/72576.0_dp
        real(dp), parameter :: bp1 = 223.0_dp/7938.0_dp, bp3 = 5875.0_dp/36288.0_dp, &
                               bp4 = 4625.0_dp/21168.0_dp, bp5 = 41.0_dp/224.0_dp, &
                               bp6 = 4625.0_dp/21168.0_dp, bp7 = 5875.0_dp/36288.0_dp, &
                               bp8 = 223.0_dp/7938.0_dp
        real(dp), parameter :: bt1 = 223.0_dp/7938.0_dp - 7987313.0_dp/109941300.0_dp, &
                               bt3 = 1175.0_dp/8064.0_dp - 1610737.0_dp/44674560.0_dp, &
                               bt4 = 925.0_dp/6048.0_dp - 10023263.0_dp/33505920.0_dp, &
                               bt5 = 41.0_dp/448.0_dp + 497221.0_dp/12409600.0_dp, &
                               bt6 = 925.0_dp/14112.0_dp - 10023263.0_dp/78180480.0_dp, &
                               bt7 = 1175.0_dp/72576.0_dp - 1610737.0_dp/402071040.0_dp
        real(dp), parameter :: bpt1 = 223.0_dp/7938.0_dp - 7987313.0_dp/109941300.0_dp, &
                               bpt3 = 5875.0_dp/36288.0_dp - 1610737.0_dp/40207104.0_dp, &
                               bpt4 = 4625.0_dp/21168.0_dp - 10023263.0_dp/23454144.0_dp, &
                               bpt5 = 41.0_dp/224.0_dp + 497221.0_dp/6204800.0_dp, &
                               bpt6 = 4625.0_dp/21168.0_dp - 10023263.0_dp/23454144.0_dp, &
                               bpt7 = 5875.0_dp/36288.0_dp - 1610737.0_dp/40207104.0_dp, &
                               bpt8 = 223.0_dp/7938.0_dp + 4251941.0_dp/54970650.0_dp, &
                               bpt9 = -3.0_dp/20.0_dp
        real(dp), parameter :: beta_pi = 0.04_dp, expo_pi = 1.0_dp/7.0_dp - 0.75_dp*beta_pi, expo_i = 1.0_dp/7.0_dp

        real(dp) :: q(3), v(3), q1(3), v1(3), qt(3), a62
        real(dp) :: k1(3), k2(3), k3(3), k4(3), k5(3), k6(3), k7(3), k8(3), k9(3)
        real(dp) :: eq(3), ev(3), scq(3), scv(3), hv0(3), hv1(3), h2a0(3), h2a1(3), ha0(3), ha1(3)
        real(dp) :: A_c(3), B_c(3), C_c(3), D_c(3), E_c(3), cq2(3), cq3(3), cq4(3), cq5(3), cv2(3), cv3(3)
        real(dp) :: x, xph, h, h2, inv_h, xout, err, fac, facold, tau
        logical :: last, reject
        integer(i4b) :: i

        a62 = merge(a62_bad, a62_ok, broken_a62)
        q = y(1:3); v = y(4:6); x = 0.0_dp; xout = xout_init
        count_out = 0; nfcn = 0; nstep = 0; naccpt = 0; nrejct = 0; idid = 1
        facold = 1.0e-4_dp
        h = h_init; if (h <= 0.0_dp) h = min(step_out, xend*1.0e-3_dp)
        h = min(h, xend); last = .false.; reject = .false.
        call ip_accel(q(1), q(2), q(3), k1(1), k1(2), k1(3)); nfcn = 1
        do
            if (nstep >= nmax) then; idid = -2; exit; end if
            if (0.1_dp*abs(h) <= abs(x)*2.22e-16_dp) then; idid = -3; exit; end if
            if (x + 1.01_dp*h >= xend) then; h = xend - x; last = .true.; end if
            h2 = h*h
            qt = q + (c2*h)*v + (h2*a21)*k1; call ip_accel(qt(1), qt(2), qt(3), k2(1), k2(2), k2(3))
            qt = q + (c3*h)*v + h2*(a31*k1 + a32*k2); call ip_accel(qt(1), qt(2), qt(3), k3(1), k3(2), k3(3))
            qt = q + (c4*h)*v + h2*(a41*k1 + a42*k2 + a43*k3); call ip_accel(qt(1), qt(2), qt(3), k4(1), k4(2), k4(3))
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
            nfcn = nfcn + 8; nstep = nstep + 1
            v1 = v + h*(bp1*k1 + bp3*k3 + bp4*k4 + bp5*k5 + bp6*k6 + bp7*k7 + bp8*k8)
            eq = h2*(bt1*k1 + bt3*k3 + bt4*k4 + bt5*k5 + bt6*k6 + bt7*k7)
            ev = h *(bpt1*k1 + bpt3*k3 + bpt4*k4 + bpt5*k5 + bpt6*k6 + bpt7*k7 + bpt8*k8 + bpt9*k9)
            err = 0.0_dp
            do i = 1, 3
                scq(i) = atol + rtol*max(abs(q(i)), abs(q1(i)))
                scv(i) = atol + rtol*max(abs(v(i)), abs(v1(i)))
                err = err + (eq(i)/scq(i))**2 + (ev(i)/scv(i))**2
            end do
            err = sqrt(err / 6.0_dp)
            if (err <= 1.0_dp) then
                naccpt = naccpt + 1; xph = x + h
                if (xph >= xout .and. count_out < n_pts) then
                    inv_h = 1.0_dp / h
                    hv0 = h*v; hv1 = h*v1; ha0 = h*k1; ha1 = h*k9; h2a0 = h2*k1; h2a1 = h2*k9
                    cq2 = 0.5_dp*h2a0
                    A_c = (q1 - q) - hv0 - cq2; B_c = (hv1 - hv0) - h2a0; C_c = h2a1 - h2a0
                    cq5 = 6.0_dp*A_c - 3.0_dp*B_c + 0.5_dp*C_c
                    cq4 = -15.0_dp*A_c + 7.0_dp*B_c - C_c
                    cq3 = 10.0_dp*A_c - 4.0_dp*B_c + 0.5_dp*C_c
                    D_c = (v1 - v) - ha0; E_c = ha1 - ha0
                    cv3 = E_c - 2.0_dp*D_c; cv2 = 3.0_dp*D_c - E_c
                    do while (xph >= xout .and. count_out < n_pts)
                        count_out = count_out + 1; tau = (xout - x)*inv_h
                        pos_t(count_out, :) = q + tau*(hv0 + tau*(cq2 + tau*(cq3 + tau*(cq4 + tau*cq5))))
                        vel_t(count_out, :) = v + tau*(ha0 + tau*(cv2 + tau*cv3))
                        xout = xout + step_out
                    end do
                end if
                x = xph; q = q1; v = v1; k1 = k9
                if (last) then; h_last = h; exit; end if
                fac = 0.9_dp*(max(err, 1.0e-15_dp)**(-expo_pi))*(facold**beta_pi)
                fac = min(5.0_dp, max(0.2_dp, fac)); facold = max(err, 1.0e-4_dp)
                if (reject) fac = min(1.0_dp, fac)
                h = h*fac; reject = .false.
            else
                if (naccpt >= 1) nrejct = nrejct + 1
                fac = 0.9_dp*(err**(-expo_i))
                h = h*max(0.1_dp, min(0.5_dp, fac))
                reject = .true.; last = .false.
            end if
        end do
        y(1:3) = q; y(4:6) = v; h_last = h
    end subroutine dprkn8_proto_integrate
end module dprkn8_legacy_proto

program traj_probe
    use numeric_kinds, only: dp, i4b
    use initial_parameters, only: iniparam, conversion_factor
    use interpolpot, only: ip_setup, ip_potent, ip_stop
    use dprkn_mod, only: dprkn8_integrate
    use dprkn8_legacy_proto, only: dprkn8_proto_integrate
    use traj_probe_state
    implicit none
    external :: derivs_probe, solout_probe

    integer(i4b), parameter :: N = 6, NRD = 6, LWORK = 11*N + 8*NRD + 21, LIWORK = NRD + 21
    integer(i4b), parameter :: npts_long = 4000, npts_short = 2000
    real(dp) :: work(LWORK), rpar(2)
    integer(i4b) :: iwork(LIWORK), ipar(1)

    integer(i4b) :: nE, nI2, nI3, ntot_t, ntot_b, i, iorb, iarm, idid, cnt, nf, ns, na, nr, rmin_hits
    integer(i4b), allocatable :: gE_t(:), g2_t(:), g3_t(:), reg_t(:), gE_b(:), g2_b(:), g3_b(:), reg_b(:)
    real(dp), allocatable :: ic_t(:,:), ic_b(:,:), tc_t(:), tc_b(:), rc_t(:), rc_b(:), vc_t(:), vc_b(:)
    real(dp) :: y0(6), y(6), x, xend, tol, step_out, h_last, e0, e1, ep, dE_end, max_dE, min_r, r_arc, lz0, lz1, dLz
    real(dp) :: t0, t1, cpu_s, best_rmin
    integer(i4b) :: best_imbh_idx, sel_idx(6), sel_fam(6), sel_shell(6), iscan
    character(len=20) :: sel_name(6)
    character(len=20) :: arm_name(7) = [ &
        'dop853_ref          ', 'dprkn8_ref          ', 'dop853_1e5          ', &
        'dop853_098          ', 'dprkn8_broken       ', 'dprkn8_hermite      ', &
        'dprkn8_1e5          ']
    character(len=256) :: out_dir, fname
    real(dp), allocatable :: pos_out(:,:), vel_out(:,:)
    real(dp) :: seed_dummy, ran1
    integer(i4b) :: iseed

    if (command_argument_count() >= 1) then
        call get_command_argument(1, out_dir)
    else
        out_dir = "traj_out"
    end if

    iseed = -4242
    seed_dummy = ran1(iseed)
    call iniparam()
    call ip_setup()

    ! Load tube begin.dat
    open(unit=31, file='datfil/begin.dat', status='old', action='read')
    read(31, *) nE, nI2, nI3
    ntot_t = nE * nI2 * nI3
    allocate(gE_t(ntot_t), g2_t(ntot_t), g3_t(ntot_t), reg_t(ntot_t))
    allocate(ic_t(6, ntot_t), rc_t(ntot_t), tc_t(ntot_t), vc_t(ntot_t))
    read(31, "(3I5,9ES30.10,I4)") (gE_t(i), g2_t(i), g3_t(i), ic_t(1,i), ic_t(2,i), ic_t(3,i), &
        ic_t(4,i), ic_t(5,i), ic_t(6,i), rc_t(i), tc_t(i), vc_t(i), reg_t(i), i=1, ntot_t)
    close(31)

    ! Load box beginbox.dat
    open(unit=31, file='datfil/beginbox.dat', status='old', action='read')
    read(31, *) nE, nI2, nI3
    ntot_b = nE * nI2 * nI3
    allocate(gE_b(ntot_b), g2_b(ntot_b), g3_b(ntot_b), reg_b(ntot_b))
    allocate(ic_b(6, ntot_b), rc_b(ntot_b), tc_b(ntot_b), vc_b(ntot_b))
    read(31, "(3I5,9ES30.10,I4)") (gE_b(i), g2_b(i), g3_b(i), ic_b(1,i), ic_b(2,i), ic_b(3,i), &
        ic_b(4,i), ic_b(5,i), ic_b(6,i), rc_b(i), tc_b(i), vc_b(i), reg_b(i), i=1, ntot_b)
    close(31)

    ! Scan inner box orbits (shells E1..E3) over 20 periods to pick a strong IMBH close-passage box orbit
    allocate(pos_out(npts_long, 3), vel_out(npts_long, 3))
    allocate(s_pos(npts_long, 3), s_vel(npts_long, 3))
    best_rmin = 1.0e30_dp
    best_imbh_idx = 1
    do iscan = 1, min(6000, ntot_b), 27
        if (gE_b(iscan) > 9) exit
        y = ic_b(:, iscan)
        xend = 20.0_dp * tc_b(iscan)
        step_out = xend / real(500 + 4, dp)
        call dprkn8_integrate(y, xend, 1.0e-5_dp, 1.0e-5_dp, step_out, 500000, &
                              step_out, step_out, 500, pos_out(1:500,:), vel_out(1:500,:), &
                              cnt, nf, ns, na, nr, h_last, idid)
        if (idid == 1 .and. cnt == 500) then
            min_r = minval(sqrt(sum(pos_out(1:500,:)**2, dim=2))) / conversion_factor
            if (min_r < best_rmin) then
                best_rmin = min_r
                best_imbh_idx = iscan
            end if
        end if
    end do
    print '(A,I7,A,I3,A,ES11.3)', 'Selected IMBH-skimming inner box idx=', best_imbh_idx, &
        ' gE=', gE_b(best_imbh_idx), ' min_r_arcsec=', best_rmin

    ! 6 representative orbits (fam: 1=tube, 2=box)
    sel_name(1) = 'imbh_box';    sel_fam(1) = 2; sel_idx(1) = best_imbh_idx; sel_shell(1) = (gE_b(best_imbh_idx)-1)/3 + 1
    sel_name(2) = 'inner_tube';  sel_fam(2) = 1; sel_idx(2) = 1*13500 + 6000; sel_shell(2) = 2
    sel_name(3) = 'mid_box';     sel_fam(3) = 2; sel_idx(3) = 14*13500 + 6500; sel_shell(3) = 15
    sel_name(4) = 'mid_tube';    sel_fam(4) = 1; sel_idx(4) = 14*13500 + 6500; sel_shell(4) = 15
    sel_name(5) = 'outer_box';   sel_fam(5) = 2; sel_idx(5) = 24*13500 + 6500; sel_shell(5) = 25
    sel_name(6) = 'outer_tube';  sel_fam(6) = 1; sel_idx(6) = 24*13500 + 6500; sel_shell(6) = 25

    open(unit=20, file=trim(out_dir)//'/traj_summary.csv', status='replace')
    write(20, '(A)') 'orbit_name,family,shell,orbit_idx,arm,tol,nfcn,nstep,' // &
        'naccpt,nrejct,cpu_s,min_r_arcsec,rmin_hits,err_E_end,max_err_E_dense,err_Lz_end,idid'

    do iorb = 1, 6
        if (sel_fam(iorb) == 1) then
            y0 = ic_t(:, sel_idx(iorb)); xend = 200.0_dp * tc_t(sel_idx(iorb))
        else
            y0 = ic_b(:, sel_idx(iorb)); xend = 200.0_dp * tc_b(sel_idx(iorb))
        end if
        call ip_potent(y0(1), y0(2), y0(3), ep)
        e0 = ep - 0.5_dp * sum(y0(4:6)**2)
        lz0 = y0(1)*y0(5) - y0(2)*y0(4)

        ! Run 200-period pass (4000 dense points) for all 7 arms
        do iarm = 1, 7
            select case (iarm)
            case (1, 2); tol = 1.0e-12_dp
            case (4);    tol = 0.98e-5_dp
            case default; tol = 1.0e-5_dp
            end select

            y = y0
            step_out = xend / real(npts_long + 4, dp)
            call cpu_time(t0)
            if (iarm == 1 .or. iarm == 3 .or. iarm == 4) then
                x = 0.0_dp; work = 0.0_dp; iwork = 0
                iwork(1) = 50000000; iwork(5) = NRD; iwork(4) = -1
                work(7) = step_out
                s_npts = npts_long; s_step = step_out
                call dop853(N, derivs_probe, x, y, xend, tol, tol, 0, solout_probe, 2, &
                            work, LWORK, iwork, LIWORK, rpar, ipar, idid)
                nf = iwork(17); ns = iwork(18); na = iwork(19); nr = iwork(20)
                pos_out = s_pos; vel_out = s_vel; cnt = s_cnt
            else if (iarm == 2 .or. iarm == 7) then
                call dprkn8_integrate(y, xend, tol, tol, step_out, 50000000, &
                                      step_out, step_out, npts_long, pos_out, vel_out, &
                                      cnt, nf, ns, na, nr, h_last, idid)
            else if (iarm == 5) then
                call dprkn8_proto_integrate(y, xend, tol, tol, step_out, 50000000, &
                                            step_out, step_out, npts_long, pos_out, vel_out, &
                                            cnt, nf, ns, na, nr, h_last, idid, .true.)
            else if (iarm == 6) then
                call dprkn8_proto_integrate(y, xend, tol, tol, step_out, 50000000, &
                                            step_out, step_out, npts_long, pos_out, vel_out, &
                                            cnt, nf, ns, na, nr, h_last, idid, .false.)
            end if
            call cpu_time(t1)
            cpu_s = t1 - t0

            call ip_potent(y(1), y(2), y(3), ep)
            e1 = ep - 0.5_dp * sum(y(4:6)**2)
            dE_end = (e0 - e1) / e0
            lz1 = y(1)*y(5) - y(2)*y(4)
            dLz = abs(lz1 - lz0) / max(abs(lz0), 1.0_dp)

            max_dE = 0.0_dp; min_r = 1.0e30_dp; rmin_hits = 0
            write(fname, '(A,"/traj_200p_",A,"_",A,".csv")') trim(out_dir), trim(sel_name(iorb)), trim(arm_name(iarm))
            open(unit=21, file=trim(fname), status='replace')
            write(21, '(A)') 't_T,x,y,z,vx,vy,vz,dE_rel,Lz'
            do i = 1, cnt
                call ip_potent(pos_out(i,1), pos_out(i,2), pos_out(i,3), ep)
                e1 = ep - 0.5_dp * sum(vel_out(i,:)**2)
                r_arc = sqrt(sum(pos_out(i,:)**2)) / conversion_factor
                if (r_arc < min_r) min_r = r_arc
                if (r_arc < 3.1623e-3_dp) rmin_hits = rmin_hits + 1
                if (abs((e0 - e1)/e0) > max_dE) max_dE = abs((e0 - e1)/e0)
                lz1 = pos_out(i,1)*vel_out(i,2) - pos_out(i,2)*vel_out(i,1)
                write(21, '(F9.4,8(",",ES15.7))') real(i, dp)*step_out/(xend/200.0_dp), &
                    pos_out(i,1)/conversion_factor, pos_out(i,2)/conversion_factor, pos_out(i,3)/conversion_factor, &
                    vel_out(i,1), vel_out(i,2), vel_out(i,3), (e0 - e1)/e0, lz1/conversion_factor
            end do
            close(21)

            write(20, '(A,",",I1,",",I2,",",I7,",",A,",",ES9.2,",",I10,",",I9,",",I9,",",I9,' // &
                '",",ES13.5,",",ES13.5,",",I9,3(",",ES13.5),",",I3)') &
                trim(sel_name(iorb)), sel_fam(iorb), sel_shell(iorb), sel_idx(iorb), trim(arm_name(iarm)), &
                tol, nf, ns, na, nr, cpu_s, min_r, rmin_hits, dE_end, max_dE, dLz, idid
            print '(A12,1X,A15," nfcn=",I9," rej=",I7," dE_end=",ES10.2," max_dE=",ES10.2," min_r=",ES9.2)', &
                trim(sel_name(iorb)), trim(arm_name(iarm)), nf, nr, dE_end, max_dE, min_r
        end do

        ! High-res first 5 periods (2000 pts) for crisp overlays (ref, dop853_1e5, dprkn8_broken, dprkn8_1e5)
        xend = 5.0_dp * merge(tc_t(sel_idx(iorb)), tc_b(sel_idx(iorb)), sel_fam(iorb) == 1)
        do iarm = 1, 7
            if (iarm /= 1 .and. iarm /= 3 .and. iarm /= 5 .and. iarm /= 7) cycle
            tol = merge(1.0e-12_dp, 1.0e-5_dp, iarm == 1)
            y = y0
            step_out = xend / real(npts_short + 4, dp)
            if (iarm == 1 .or. iarm == 3) then
                x = 0.0_dp; work = 0.0_dp; iwork = 0
                iwork(1) = 50000000; iwork(5) = NRD; iwork(4) = -1; work(7) = step_out
                s_npts = npts_short; s_step = step_out
                call dop853(N, derivs_probe, x, y, xend, tol, tol, 0, solout_probe, 2, &
                            work, LWORK, iwork, LIWORK, rpar, ipar, idid)
                pos_out(1:npts_short,:) = s_pos(1:npts_short,:)
                vel_out(1:npts_short,:) = s_vel(1:npts_short,:)
                cnt = s_cnt
            else if (iarm == 7) then
                call dprkn8_integrate(y, xend, tol, tol, step_out, 50000000, &
                                      step_out, step_out, npts_short, pos_out(1:npts_short,:), vel_out(1:npts_short,:), &
                                      cnt, nf, ns, na, nr, h_last, idid)
            else
                call dprkn8_proto_integrate(y, xend, tol, tol, step_out, 50000000, &
                    step_out, step_out, npts_short, pos_out(1:npts_short,:), &
                    vel_out(1:npts_short,:), cnt, nf, ns, na, nr, h_last, idid, .true.)
            end if
            write(fname, '(A,"/traj_5p_",A,"_",A,".csv")') trim(out_dir), trim(sel_name(iorb)), trim(arm_name(iarm))
            open(unit=22, file=trim(fname), status='replace')
            write(22, '(A)') 't_T,x,y,z,vx,vy,vz'
            do i = 1, cnt
                write(22, '(F9.5,6(",",ES15.7))') real(i, dp)*step_out/(xend/5.0_dp), &
                    pos_out(i,1)/conversion_factor, pos_out(i,2)/conversion_factor, pos_out(i,3)/conversion_factor, &
                    vel_out(i,1), vel_out(i,2), vel_out(i,3)
            end do
            close(22)
        end do
    end do

    close(20)
    call ip_stop()
    print *, 'TRAJ_PROBE_DONE'
end program traj_probe
