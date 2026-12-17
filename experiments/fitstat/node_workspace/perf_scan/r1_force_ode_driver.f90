! Round 1A Benchmark & Verification Driver:
!   - ABAB-interleaved force benchmarks: Fortran ip_accel vs C++20 AVX2/AVX-512
!     Layouts A/B/C (scalar & 8-lane SIMT), NFW on/off, max rel force parity.
!   - ABAB-interleaved real-orbit ODE benchmarks on 012_002 E05/E15/E25 (tube & box):
!     Fortran DOP853 vs Fortran DPRKN8 vs C++20 scalar DPRKN8 vs C++20 8-lane SIMT
!     DPRKN8 (Dense76 & zero-extra-stage FREE76), with endpoint + dense |dE/E| checks.

module tp_trampoline_mod
    use iso_c_binding, only: c_double
    use triaxpotent, only: tp_accel
    implicit none
contains
    subroutine tp_accel_c_tramp(x, y, z, vx, vy, vz) bind(C, name="tp_accel_c_tramp")
        real(c_double), intent(in)  :: x, y, z
        real(c_double), intent(out) :: vx, vy, vz
        call tp_accel(x, y, z, vx, vy, vz)
    end subroutine tp_accel_c_tramp
end module tp_trampoline_mod

program r1_force_ode_driver
    use iso_c_binding
    use numeric_kinds, only: dp, i4b, pi_d
    use initial_parameters, only: iniparam, dm_profile_type, grav_const_km, xmbh, softl_km, Omega
    use interpolpot, only: ip_setup, ip_accel, ip_potent, ip_export_c
    use dmpotent, only: dm_export_nfw_c
    use dprkn_mod, only: dprkn8_integrate
    use tp_trampoline_mod, only: tp_accel_c_tramp
    implicit none

    interface
        subroutine fast_pot_init_c(cx, cy, cz, inv_lnrstep, lnrminp, inv_etastep, inv_xistep, &
                                   rmin2, rmax2, rc3, core_ax, core_ay, core_az, use_hcore, &
                                   gm_bh, soft2, dm_type, nfw_pref, inv_rc, tp_cb) bind(C, name="fast_pot_init_c")
            import :: c_double, c_int, c_ptr, c_funptr
            type(c_ptr), value :: cx, cy, cz
            real(c_double), value :: inv_lnrstep, lnrminp, inv_etastep, inv_xistep
            real(c_double), value :: rmin2, rmax2, rc3, core_ax, core_ay, core_az
            integer(c_int), value :: use_hcore
            real(c_double), value :: gm_bh, soft2
            integer(c_int), value :: dm_type
            real(c_double), value :: nfw_pref, inv_rc
            type(c_funptr), value :: tp_cb
        end subroutine fast_pot_init_c

        subroutine fast_bench_force_c(layout, with_nfw, vec8, n_pts, n_rep, &
                                      xs, ys, zs, out_ax, out_ay, out_az, sink_out) bind(C, name="fast_bench_force_c")
            import :: c_double, c_int
            integer(c_int), value :: layout, with_nfw, vec8, n_pts, n_rep
            real(c_double), intent(in)  :: xs(*), ys(*), zs(*)
            real(c_double), intent(out) :: out_ax(*), out_ay(*), out_az(*), sink_out
        end subroutine fast_bench_force_c

        subroutine fast_dprkn8_run_c(simt8, layout, with_nfw, dense_mode, &
                                     n_dith, y0_in, xend_in, rtol, atol, nmax, &
                                     step_out_in, xout_init_in, n_pts, &
                                     yend_out, pos_out, vel_out, count_out_arr, idid_out, &
                                     tot_nfcn, tot_nstep, tot_naccpt, tot_nrejct) bind(C, name="fast_dprkn8_run_c")
            import :: c_double, c_int, c_int64_t
            integer(c_int), value :: simt8, layout, with_nfw, dense_mode, n_dith, nmax, n_pts
            real(c_double), value :: rtol, atol
            real(c_double), intent(in)  :: y0_in(*), xend_in(*), step_out_in(*), xout_init_in(*)
            real(c_double), intent(out) :: yend_out(*), pos_out(*), vel_out(*)
            integer(c_int), intent(out) :: count_out_arr(*), idid_out(*)
            integer(c_int64_t), intent(out) :: tot_nfcn, tot_nstep, tot_naccpt, tot_nrejct
        end subroutine fast_dprkn8_run_c
    end interface

    integer(kind=8) :: c0, c1, rate
    real(kind=dp) :: inv_r
    type(c_ptr) :: pcx, pcy, pcz
    real(c_double) :: inv_lnrstep, lnrminp, inv_etastep, inv_xistep
    real(c_double) :: rmin2, rmax2, rc3, core_ax, core_ay, core_az
    integer(c_int) :: use_hcore
    real(c_double) :: rhoc_v, rc_v, nfw_pref, inv_rc

    ! Force benchmark buffers
    integer(c_int), parameter :: NF_PTS = 4096, NF_REP = 250
    real(c_double), allocatable :: fxs(:), fys(:), fzs(:)
    real(c_double), allocatable :: ref1_ax(:), ref1_ay(:), ref1_az(:)
    real(c_double), allocatable :: ref0_ax(:), ref0_ay(:), ref0_az(:)
    real(c_double), allocatable :: test_ax(:), test_ay(:), test_az(:)
    real(c_double) :: sink, r, th, ph, rel_err, max_err1, max_err0, dn, d0
    integer(kind=i4b) :: i, rep, irnd, ivar, iseed
    real(kind=dp) :: f_times(8, 3), ax_t, ay_t, az_t

    ! Orbit benchmark buffers
    character(len=128) :: begin_file
    integer(kind=i4b) :: nEner, nI2, nI3, n_tot_ic, g1, g2, g3, reg
    real(kind=dp), allocatable :: xini(:), yini(:), zini(:), vxini(:), vyini(:), vzini(:)
    real(kind=dp), allocatable :: rcirc(:), tcirc(:), vcirc(:)
    integer(kind=i4b) :: n_dith, n_pts, d, k, start_bundle, n_bundles, orb_idx, ith, d1, d2, d3, do1, do2, do3, i2, i3, e1
    real(c_double), allocatable :: y0_b(:), xend_b(:), step_b(:), xout_b(:), yend_b(:)
    real(c_double), allocatable :: pos_b(:), vel_b(:), pos_f(:,:), vel_f(:,:)
    integer(c_int), allocatable :: cnt_b(:), idid_b(:)
    real(kind=dp) :: y6(6), h_last, e_beg, e_end, de_rel, max_de_end, med_de_end, max_de_dense
    real(kind=dp), allocatable :: de_arr(:)
    integer(kind=i4b) :: cnt_f, nf_f, ns_f, na_f, nr_f, idid_f
    integer(c_int64_t) :: t_nf, t_ns, t_na, t_nr
    real(kind=dp) :: ran1, rnd, dt_s
    character(len=32) :: mode_str, shell_tag
    integer(kind=i4b) :: shell_e

    call system_clock(count_rate=rate)
    inv_r = 1.0_dp / real(rate, dp)

    call iniparam()
    call ip_setup()
    call ip_export_c(pcx, pcy, pcz, inv_lnrstep, lnrminp, inv_etastep, inv_xistep, &
                     rmin2, rmax2, rc3, core_ax, core_ay, core_az, use_hcore)
    call dm_export_nfw_c(rhoc_v, rc_v)
    if (rc_v > 0.0_dp) then
        nfw_pref = -4.0_dp * pi_d * grav_const_km * rhoc_v * (rc_v**3)
        inv_rc = 1.0_dp / rc_v
    else
        nfw_pref = 0.0_dp; inv_rc = 0.0_dp
    end if

    call fast_pot_init_c(pcx, pcy, pcz, inv_lnrstep, lnrminp, inv_etastep, inv_xistep, &
                         rmin2, rmax2, rc3, core_ax, core_ay, core_az, use_hcore, &
                         grav_const_km * xmbh, softl_km * softl_km, dm_profile_type, nfw_pref, inv_rc, &
                         c_funloc(tp_accel_c_tramp))

    ! =========================================================================
    ! PART 1: ABAB-interleaved Force Kernel Benchmark (3 rounds x 2.048M calls)
    ! =========================================================================
    allocate(fxs(NF_PTS), fys(NF_PTS), fzs(NF_PTS))
    allocate(ref1_ax(NF_PTS), ref1_ay(NF_PTS), ref1_az(NF_PTS))
    allocate(ref0_ax(NF_PTS), ref0_ay(NF_PTS), ref0_az(NF_PTS))
    allocate(test_ax(NF_PTS), test_ay(NF_PTS), test_az(NF_PTS))

    do i = 1, NF_PTS
        r = 10.0_dp**(11.8_dp + 3.2_dp * real(mod(i*997, NF_PTS), dp) / real(NF_PTS, dp))
        th = 1.56_dp * (real(mod(i*613, NF_PTS), dp) + 0.5_dp) / real(NF_PTS, dp)
        ph = 1.56_dp * (real(mod(i*389, NF_PTS), dp) + 0.5_dp) / real(NF_PTS, dp)
        fxs(i) = r * sin(th) * cos(ph) * merge(1.0_dp, -1.0_dp, mod(i, 2) == 0)
        fys(i) = r * sin(th) * sin(ph) * merge(1.0_dp, -1.0_dp, mod(i, 3) == 0)
        fzs(i) = r * cos(th)           * merge(1.0_dp, -1.0_dp, mod(i, 5) == 0)
    end do

    ! Reference forces: Fortran dm=1 and dm=0
    dm_profile_type = 1
    do i = 1, NF_PTS
        call ip_accel(fxs(i), fys(i), fzs(i), ref1_ax(i), ref1_ay(i), ref1_az(i))
    end do
    dm_profile_type = 0
    do i = 1, NF_PTS
        call ip_accel(fxs(i), fys(i), fzs(i), ref0_ax(i), ref0_ay(i), ref0_az(i))
    end do
    ! Measure NFW ghost halo relative force difference
    max_err1 = 0.0_dp
    do i = 1, NF_PTS
        d0 = sqrt(ref1_ax(i)**2 + ref1_ay(i)**2 + ref1_az(i)**2)
        dn = sqrt((ref1_ax(i)-ref0_ax(i))**2 + (ref1_ay(i)-ref0_ay(i))**2 + (ref1_az(i)-ref0_az(i))**2)
        if (d0 > 0.0_dp) max_err1 = max(max_err1, dn / d0)
    end do
    print '(A,ES11.3)', 'FORCE_NFW1_VS_NFW0_MAX_REL: ', max_err1

    do irnd = 1, 3
        ! 1. Fortran dm=1
        dm_profile_type = 1; sink = 0.0_dp
        call system_clock(c0)
        do rep = 1, NF_REP
            do i = 1, NF_PTS
                call ip_accel(fxs(i), fys(i), fzs(i), ax_t, ay_t, az_t)
                sink = sink + ax_t + ay_t + az_t
            end do
        end do
        call system_clock(c1)
        f_times(1, irnd) = 1.0e9_dp * real(c1 - c0, dp) * inv_r / (real(NF_PTS, dp) * real(NF_REP, dp))

        ! 2. Fortran dm=0
        dm_profile_type = 0; sink = 0.0_dp
        call system_clock(c0)
        do rep = 1, NF_REP
            do i = 1, NF_PTS
                call ip_accel(fxs(i), fys(i), fzs(i), ax_t, ay_t, az_t)
                sink = sink + ax_t + ay_t + az_t
            end do
        end do
        call system_clock(c1)
        f_times(2, irnd) = 1.0e9_dp * real(c1 - c0, dp) * inv_r / (real(NF_PTS, dp) * real(NF_REP, dp))

        ! 3..8: C++ variants (layout A/B/C scalar nfw=0, vec8 A/C nfw=0, vec8 C nfw=1)
        do ivar = 3, 8
            call system_clock(c0)
            select case (ivar)
            case (3); call fast_bench_force_c(0, 0, 0, NF_PTS, NF_REP, fxs, fys, fzs, test_ax, test_ay, test_az, sink)
            case (4); call fast_bench_force_c(1, 0, 0, NF_PTS, NF_REP, fxs, fys, fzs, test_ax, test_ay, test_az, sink)
            case (5); call fast_bench_force_c(2, 0, 0, NF_PTS, NF_REP, fxs, fys, fzs, test_ax, test_ay, test_az, sink)
            case (6); call fast_bench_force_c(0, 0, 1, NF_PTS, NF_REP, fxs, fys, fzs, test_ax, test_ay, test_az, sink)
            case (7); call fast_bench_force_c(2, 0, 1, NF_PTS, NF_REP, fxs, fys, fzs, test_ax, test_ay, test_az, sink)
            case (8); call fast_bench_force_c(2, 1, 1, NF_PTS, NF_REP, fxs, fys, fzs, test_ax, test_ay, test_az, sink)
            end select
            call system_clock(c1)
            f_times(ivar, irnd) = 1.0e9_dp * real(c1 - c0, dp) * inv_r / (real(NF_PTS, dp) * real(NF_REP, dp))
            if (irnd == 1) then
                max_err0 = 0.0_dp
                do i = 1, NF_PTS
                    if (ivar == 8) then
                        d0 = sqrt(ref1_ax(i)**2 + ref1_ay(i)**2 + ref1_az(i)**2)
                        dn = sqrt((ref1_ax(i)-test_ax(i))**2 + (ref1_ay(i)-test_ay(i))**2 + (ref1_az(i)-test_az(i))**2)
                    else
                        d0 = sqrt(ref0_ax(i)**2 + ref0_ay(i)**2 + ref0_az(i)**2)
                        dn = sqrt((ref0_ax(i)-test_ax(i))**2 + (ref0_ay(i)-test_ay(i))**2 + (ref0_az(i)-test_az(i))**2)
                    end if
                    if (d0 > 0.0_dp) max_err0 = max(max_err0, dn / d0)
                end do
                print '(A,I1,A,ES11.3)', 'FORCE_PARITY_V', ivar, '_MAX_REL: ', max_err0
            end if
        end do
    end do

    do ivar = 1, 8
        print '(A,I1,A,3F9.2)', 'FORCE_NS_V', ivar, ': ', f_times(ivar, 1), f_times(ivar, 2), f_times(ivar, 3)
    end do
    flush(6)

    ! =========================================================================
    ! PART 2: Real-Orbit ODE Integration Benchmarks (reads commands from stdin)
    ! Format per line: begin_file shell_e start_bundle n_bundles n_pts
    ! =========================================================================
    do
        read (*, *, end=900) begin_file, shell_e, start_bundle, n_bundles, n_pts
        open(unit=31, file=trim(begin_file), status='old', action='read')
        read(31, *) nEner, nI2, nI3
        n_tot_ic = nEner * nI2 * nI3
        if (allocated(xini)) deallocate(xini, yini, zini, vxini, vyini, vzini, rcirc, tcirc, vcirc)
        allocate(xini(n_tot_ic), yini(n_tot_ic), zini(n_tot_ic), &
                 vxini(n_tot_ic), vyini(n_tot_ic), vzini(n_tot_ic), &
                 rcirc(n_tot_ic), tcirc(n_tot_ic), vcirc(n_tot_ic))
        read(31, '(3I5,9ES30.10,I4)') (g1, g2, g3, xini(i), yini(i), zini(i), &
            vxini(i), vyini(i), vzini(i), rcirc(i), tcirc(i), vcirc(i), reg, i=1, n_tot_ic)
        close(31)

        n_dith = n_bundles * 27
        if (allocated(y0_b)) deallocate(y0_b, xend_b, step_b, xout_b, yend_b, pos_b, vel_b, cnt_b, idid_b, pos_f, vel_f, de_arr)
        allocate(y0_b(6*n_dith), xend_b(n_dith), step_b(n_dith), xout_b(n_dith), yend_b(6*n_dith))
        allocate(pos_b(3*n_pts*n_dith), vel_b(3*n_pts*n_dith), cnt_b(n_dith), idid_b(n_dith))
        allocate(pos_f(n_pts, 3), vel_f(n_pts, 3), de_arr(n_dith))

        ! Populate exact dithers using DYNAMITE's integrator_whichorbit mapping (nd=3)
        d = 0
        iseed = -4242
        rnd = ran1(iseed)
        iseed = 1
        do k = 0, n_bundles - 1
            orb_idx = start_bundle + k
            i3 = mod(orb_idx - 1, nI3/3) + 1
            i2 = mod((orb_idx - 1)/(nI3/3), nI2/3) + 1
            e1 = ((orb_idx - 1)/(nI3*nI2/9)) + 1
            do ith = 1, 27
                d3 = mod(ith - 1, 3) + 1
                d2 = mod((ith - 1)/3, 3) + 1
                d1 = ((ith - 1)/9) + 1
                do3 = (i3 - 1)*3 + d3; do2 = (i2 - 1)*3 + d2; do1 = (e1 - 1)*3 + d1
                i = do3 + (do2 - 1)*nI3 + (do1 - 1)*nI3*nI2
                d = d + 1
                y0_b(6*(d-1)+1) = xini(i); y0_b(6*(d-1)+2) = yini(i); y0_b(6*(d-1)+3) = zini(i)
                y0_b(6*(d-1)+4) = vxini(i); y0_b(6*(d-1)+5) = vyini(i); y0_b(6*(d-1)+6) = vzini(i)
                xend_b(d) = 200.0_dp * tcirc(i)
                step_b(d) = xend_b(d) / real(n_pts + 4, dp)
                xout_b(d) = step_b(d) * (1.0_dp + ran1(iseed))
            end do
        end do

        write(shell_tag, '(A,I2.2)') trim(merge('box_E', 'tub_E', index(begin_file, 'box') > 0)), shell_e

        ! Interleaved 2 reps of 5 integrators (dm_profile_type=1 to match 012_002, plus dm=0 check!)
        do irnd = 1, 2
            ! (1) Baseline Fortran DPRKN8 (Dense76, dm=1)
            dm_profile_type = 1
            t_nf = 0; t_ns = 0; t_na = 0; t_nr = 0
            max_de_end = 0.0_dp; max_de_dense = 0.0_dp
            call system_clock(c0)
            do d = 1, n_dith
                y6 = y0_b(6*(d-1)+1 : 6*d)
                call dprkn8_integrate(y6, xend_b(d), 1.0e-5_dp, 1.0e-5_dp, step_b(d), 10000000_i4b, &
                                      step_b(d), xout_b(d), n_pts, pos_f, vel_f, &
                                      cnt_f, nf_f, ns_f, na_f, nr_f, h_last, idid_f)
                t_nf = t_nf + nf_f; t_ns = t_ns + ns_f; t_na = t_na + na_f; t_nr = t_nr + nr_f
                if (irnd == 1) then
                    call comp_energy(y0_b(6*(d-1)+1 : 6*d), e_beg)
                    call comp_energy(y6, e_end)
                    max_de_end = max(max_de_end, abs((e_beg - e_end)/e_beg))
                    do k = 1, cnt_f, 500
                        call comp_energy((/pos_f(k,1), pos_f(k,2), pos_f(k,3), vel_f(k,1), vel_f(k,2), vel_f(k,3)/), e_end)
                        max_de_dense = max(max_de_dense, abs((e_beg - e_end)/e_beg))
                    end do
                end if
            end do
            call system_clock(c1)
            dt_s = real(c1 - c0, dp) * inv_r
            print '(A,A,A,I1,A,F8.3,A,I11,A,I9,A,ES9.2,A,ES9.2)', &
                'ODE ', trim(shell_tag), ' fort_dprkn8_d76 r', irnd, ' s=', dt_s, &
                ' nfcn=', t_nf, ' nstep=', t_ns, ' dE_end=', max_de_end, ' dE_dns=', max_de_dense

            ! (2) C++ Scalar DPRKN8 (Dense76, Layout C, dm=1)
            call system_clock(c0)
            call fast_dprkn8_run_c(0, 2, 1, 0, n_dith, y0_b, xend_b, 1.0e-5_dp, 1.0e-5_dp, 10000000_c_int, &
                                   step_b, xout_b, n_pts, yend_b, pos_b, vel_b, cnt_b, idid_b, t_nf, t_ns, t_na, t_nr)
            call system_clock(c1)
            dt_s = real(c1 - c0, dp) * inv_r
            call check_ode_energy(n_dith, n_pts, y0_b, yend_b, pos_b, vel_b, cnt_b, irnd == 1, max_de_end, max_de_dense)
            print '(A,A,A,I1,A,F8.3,A,I11,A,I9,A,ES9.2,A,ES9.2)', &
                'ODE ', trim(shell_tag), ' cpp_scal_d76_n1 r', irnd, ' s=', dt_s, &
                ' nfcn=', t_nf, ' nstep=', t_ns, ' dE_end=', max_de_end, ' dE_dns=', max_de_dense

            ! (3) C++ 8-Lane AVX-512 SIMT DPRKN8 (Dense76, Layout C, dm=1)
            call system_clock(c0)
            call fast_dprkn8_run_c(1, 2, 1, 0, n_dith, y0_b, xend_b, 1.0e-5_dp, 1.0e-5_dp, 10000000_c_int, &
                                   step_b, xout_b, n_pts, yend_b, pos_b, vel_b, cnt_b, idid_b, t_nf, t_ns, t_na, t_nr)
            call system_clock(c1)
            dt_s = real(c1 - c0, dp) * inv_r
            call check_ode_energy(n_dith, n_pts, y0_b, yend_b, pos_b, vel_b, cnt_b, irnd == 1, max_de_end, max_de_dense)
            print '(A,A,A,I1,A,F8.3,A,I11,A,I9,A,ES9.2,A,ES9.2)', &
                'ODE ', trim(shell_tag), ' cpp_simt8_d76_n1 r', irnd, ' s=', dt_s, &
                ' nfcn=', t_nf, ' nstep=', t_ns, ' dE_end=', max_de_end, ' dE_dns=', max_de_dense

            ! (4) C++ 8-Lane AVX-512 SIMT DPRKN8 (Dense76, Layout C, dm=0 no ghost NFW)
            dm_profile_type = 0
            call system_clock(c0)
            call fast_dprkn8_run_c(1, 2, 0, 0, n_dith, y0_b, xend_b, 1.0e-5_dp, 1.0e-5_dp, 10000000_c_int, &
                                   step_b, xout_b, n_pts, yend_b, pos_b, vel_b, cnt_b, idid_b, t_nf, t_ns, t_na, t_nr)
            call system_clock(c1)
            dt_s = real(c1 - c0, dp) * inv_r
            call check_ode_energy(n_dith, n_pts, y0_b, yend_b, pos_b, vel_b, cnt_b, irnd == 1, max_de_end, max_de_dense)
            print '(A,A,A,I1,A,F8.3,A,I11,A,I9,A,ES9.2,A,ES9.2)', &
                'ODE ', trim(shell_tag), ' cpp_simt8_d76_n0 r', irnd, ' s=', dt_s, &
                ' nfcn=', t_nf, ' nstep=', t_ns, ' dE_end=', max_de_end, ' dE_dns=', max_de_dense

            ! (5) C++ 8-Lane AVX-512 SIMT DPRKN8 (FREE76 zero-extra-stage, Layout C, dm=0)
            call system_clock(c0)
            call fast_dprkn8_run_c(1, 2, 0, 1, n_dith, y0_b, xend_b, 1.0e-5_dp, 1.0e-5_dp, 10000000_c_int, &
                                   step_b, xout_b, n_pts, yend_b, pos_b, vel_b, cnt_b, idid_b, t_nf, t_ns, t_na, t_nr)
            call system_clock(c1)
            dt_s = real(c1 - c0, dp) * inv_r
            call check_ode_energy(n_dith, n_pts, y0_b, yend_b, pos_b, vel_b, cnt_b, irnd == 1, max_de_end, max_de_dense)
            print '(A,A,A,I1,A,F8.3,A,I11,A,I9,A,ES9.2,A,ES9.2)', &
                'ODE ', trim(shell_tag), ' cpp_simt8_f76_n0 r', irnd, ' s=', dt_s, &
                ' nfcn=', t_nf, ' nstep=', t_ns, ' dE_end=', max_de_end, ' dE_dns=', max_de_dense
            flush(6)
        end do
    end do
900 continue
    print *, 'R1A_DRIVER_DONE'

contains
    subroutine comp_energy(y, e)
        real(kind=dp), intent(in) :: y(6)
        real(kind=dp), intent(out) :: e
        real(kind=dp) :: ep
        call ip_potent(y(1), y(2), y(3), ep)
        e = ep - 0.5_dp * (y(4)**2 + y(5)**2 + y(6)**2)
    end subroutine comp_energy

    subroutine check_ode_energy(nd, np, y0, ye, pos, vel, cnt, do_chk, m_end, m_dns)
        integer(c_int), intent(in) :: nd, np, cnt(nd)
        real(c_double), intent(in) :: y0(*), ye(*), pos(*), vel(*)
        logical, intent(in) :: do_chk
        real(kind=dp), intent(out) :: m_end, m_dns
        integer(kind=i4b) :: dd, kk
        integer(kind=8) :: base
        real(kind=dp) :: eb, ee, yt(6)
        m_end = 0.0_dp; m_dns = 0.0_dp
        if (.not. do_chk) return
        do dd = 1, nd
            call comp_energy(y0(6*(dd-1)+1 : 6*dd), eb)
            call comp_energy(ye(6*(dd-1)+1 : 6*dd), ee)
            m_end = max(m_end, abs((eb - ee)/eb))
            base = int(dd - 1, 8) * int(np, 8) * 3_8
            do kk = 1, cnt(dd), 500
                yt(1) = pos(base + kk)
                yt(2) = pos(base + np + kk)
                yt(3) = pos(base + 2*np + kk)
                yt(4) = vel(base + kk)
                yt(5) = vel(base + np + kk)
                yt(6) = vel(base + 2*np + kk)
                call comp_energy(yt, ee)
                m_dns = max(m_dns, abs((eb - ee)/eb))
            end do
        end do
    end subroutine check_ode_energy
end program r1_force_ode_driver
