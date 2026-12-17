! Round 2 Hill-Climb Driver:
!   Part 1: Force kernel shootout — Layout C vs AoSoA Layout D (32 AVX-512 FMAs,
!           dual accumulators) vs Layout D_pf (+prefetch) vs Layout D_r (ir-inner)
!           with <1e-15 parity vs Fortran ip_accel.
!   Part 2: RKN Integrator & Layout Work-Precision Shootout on real 012_002
!           E05/E15/E25 tube & box (10 bundles = 270 dithers x 50,000 samples):
!           - SIMT8 DPRKN8 FREE76 (Layout C vs D vs D_pf vs D_r) at tol=1e-5
!           - SIMT8 DPRKN6 FREE   (5 evals/step!) at tol=1e-5 AND tol=2e-6
!           - SIMT8 DPRKN12 HERM5 (17 evals/step!) at tol=1e-5
!           with endpoint & dense max |dE/E| conservation checks!

module tp_tramp_r2
    use iso_c_binding, only: c_double
    use triaxpotent, only: tp_accel
    implicit none
contains
    subroutine tp_accel_r2(x, y, z, vx, vy, vz) bind(C, name="tp_accel_r2")
        real(c_double), intent(in)  :: x, y, z
        real(c_double), intent(out) :: vx, vy, vz
        call tp_accel(x, y, z, vx, vy, vz)
    end subroutine tp_accel_r2
end module tp_tramp_r2

program r2_hillclimb_driver
    use iso_c_binding
    use numeric_kinds, only: dp, i4b
    use initial_parameters, only: iniparam, dm_profile_type, grav_const_km, xmbh, softl_km
    use interpolpot, only: ip_setup, ip_accel, ip_potent, ip_export_c
    use tp_tramp_r2, only: tp_accel_r2
    implicit none

    interface
        subroutine r2_pot_init_c(cx, cy, cz, inv_lnrstep, lnrminp, inv_etastep, inv_xistep, &
                                 rmin2, rmax2, rc3, core_ax, core_ay, core_az, use_hcore, &
                                 gm_bh, soft2, tp_cb) bind(C, name="r2_pot_init_c")
            import :: c_double, c_int, c_ptr, c_funptr
            type(c_ptr), value :: cx, cy, cz
            real(c_double), value :: inv_lnrstep, lnrminp, inv_etastep, inv_xistep
            real(c_double), value :: rmin2, rmax2, rc3, core_ax, core_ay, core_az
            integer(c_int), value :: use_hcore
            real(c_double), value :: gm_bh, soft2
            type(c_funptr), value :: tp_cb
        end subroutine r2_pot_init_c

        subroutine r2_bench_force_c(layout, n_pts, n_rep, xs, ys, zs, &
                                    out_ax, out_ay, out_az, sink_out) bind(C, name="r2_bench_force_c")
            import :: c_double, c_int
            integer(c_int), value :: layout, n_pts, n_rep
            real(c_double), intent(in)  :: xs(*), ys(*), zs(*)
            real(c_double), intent(out) :: out_ax(*), out_ay(*), out_az(*), sink_out
        end subroutine r2_bench_force_c

        subroutine r2_run_ode_c(method, layout, n_dith, y0_in, xend_in, rtol, atol, nmax, &
                                step_out_in, xout_init_in, n_pts, yend_out, pos_out, vel_out, &
                                cnt_out, idid_out, tot_nfcn, tot_nstep, tot_naccpt, tot_nrejct) &
                                bind(C, name="r2_run_ode_c")
            import :: c_double, c_int, c_int64_t
            integer(c_int), value :: method, layout, n_dith, nmax, n_pts
            real(c_double), value :: rtol, atol
            real(c_double), intent(in)  :: y0_in(*), xend_in(*), step_out_in(*), xout_init_in(*)
            real(c_double), intent(out) :: yend_out(*), pos_out(*), vel_out(*)
            integer(c_int), intent(out) :: cnt_out(*), idid_out(*)
            integer(c_int64_t), intent(out) :: tot_nfcn, tot_nstep, tot_naccpt, tot_nrejct
        end subroutine r2_run_ode_c
    end interface

    integer(kind=8) :: c0, c1, rate
    real(kind=dp) :: inv_r
    type(c_ptr) :: pcx, pcy, pcz
    real(c_double) :: inv_lnrstep, lnrminp, inv_etastep, inv_xistep
    real(c_double) :: rmin2, rmax2, rc3, core_ax, core_ay, core_az
    integer(c_int) :: use_hcore

    integer(c_int), parameter :: NF_PTS = 4096, NF_REP = 250
    real(c_double), allocatable :: fxs(:), fys(:), fzs(:)
    real(c_double), allocatable :: ref_ax(:), ref_ay(:), ref_az(:), tst_ax(:), tst_ay(:), tst_az(:)
    real(c_double) :: sink, r, th, ph, max_err, dn, d0
    real(kind=dp) :: f_ns(0:3, 3)
    integer(kind=i4b) :: i, irnd, lay, iseed

    character(len=128) :: begin_file
    character(len=32) :: shell_tag
    integer(kind=i4b) :: shell_e, start_bundle, n_bundles, n_pts, nEner, nI2, nI3, n_tot_ic, g1, g2, g3, reg
    real(kind=dp), allocatable :: xini(:), yini(:), zini(:), vxini(:), vyini(:), vzini(:), rcirc(:), tcirc(:), vcirc(:)
    integer(kind=i4b) :: n_dith, d, k, orb_idx, ith, d1, d2, d3, do1, do2, do3, i2, i3, e1
    real(c_double), allocatable :: y0_b(:), xend_b(:), step_b(:), xout_b(:), yend_b(:), pos_b(:), vel_b(:)
    integer(c_int), allocatable :: cnt_b(:), idid_b(:)
    integer(c_int64_t) :: t_nf, t_ns, t_na, t_nr
    real(kind=dp) :: ran1, rnd, dt_s, max_de_end, max_de_dns

    call system_clock(count_rate=rate)
    inv_r = 1.0_dp / real(rate, dp)

    call iniparam()
    dm_profile_type = 0
    call ip_setup()
    call ip_export_c(pcx, pcy, pcz, inv_lnrstep, lnrminp, inv_etastep, inv_xistep, &
                     rmin2, rmax2, rc3, core_ax, core_ay, core_az, use_hcore)
    call r2_pot_init_c(pcx, pcy, pcz, inv_lnrstep, lnrminp, inv_etastep, inv_xistep, &
                       rmin2, rmax2, rc3, core_ax, core_ay, core_az, use_hcore, &
                       grav_const_km * xmbh, softl_km * softl_km, c_funloc(tp_accel_r2))

    ! Part 1: Force kernel layout shootout (3 ABAB rounds)
    allocate(fxs(NF_PTS), fys(NF_PTS), fzs(NF_PTS))
    allocate(ref_ax(NF_PTS), ref_ay(NF_PTS), ref_az(NF_PTS), tst_ax(NF_PTS), tst_ay(NF_PTS), tst_az(NF_PTS))
    do i = 1, NF_PTS
        r = 10.0_dp**(11.8_dp + 3.2_dp * real(mod(i*997, NF_PTS), dp) / real(NF_PTS, dp))
        th = 1.56_dp * (real(mod(i*613, NF_PTS), dp) + 0.5_dp) / real(NF_PTS, dp)
        ph = 1.56_dp * (real(mod(i*389, NF_PTS), dp) + 0.5_dp) / real(NF_PTS, dp)
        fxs(i) = r * sin(th) * cos(ph) * merge(1.0_dp, -1.0_dp, mod(i, 2) == 0)
        fys(i) = r * sin(th) * sin(ph) * merge(1.0_dp, -1.0_dp, mod(i, 3) == 0)
        fzs(i) = r * cos(th)           * merge(1.0_dp, -1.0_dp, mod(i, 5) == 0)
        call ip_accel(fxs(i), fys(i), fzs(i), ref_ax(i), ref_ay(i), ref_az(i))
    end do

    do irnd = 1, 3
        do lay = 0, 3
            call system_clock(c0)
            call r2_bench_force_c(lay, NF_PTS, NF_REP, fxs, fys, fzs, tst_ax, tst_ay, tst_az, sink)
            call system_clock(c1)
            f_ns(lay, irnd) = 1.0e9_dp * real(c1 - c0, dp) * inv_r / (real(NF_PTS, dp) * real(NF_REP, dp))
            if (irnd == 1) then
                max_err = 0.0_dp
                do i = 1, NF_PTS
                    d0 = sqrt(ref_ax(i)**2 + ref_ay(i)**2 + ref_az(i)**2)
                    dn = sqrt((ref_ax(i)-tst_ax(i))**2 + (ref_ay(i)-tst_ay(i))**2 + (ref_az(i)-tst_az(i))**2)
                    if (d0 > 0.0_dp) max_err = max(max_err, dn / d0)
                end do
                print '(A,I1,A,ES11.3)', 'R2_FORCE_PARITY_L', lay, ': ', max_err
            end if
        end do
    end do
    do lay = 0, 3
        print '(A,I1,A,3F9.2)', 'R2_FORCE_NS_L', lay, ': ', f_ns(lay, 1), f_ns(lay, 2), f_ns(lay, 3)
    end do
    flush(6)

    ! Part 2: Real-orbit ODE layout & RKN order shootout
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
        if (allocated(y0_b)) deallocate(y0_b, xend_b, step_b, xout_b, yend_b, pos_b, vel_b, cnt_b, idid_b)
        allocate(y0_b(6*n_dith), xend_b(n_dith), step_b(n_dith), xout_b(n_dith), yend_b(6*n_dith))
        allocate(pos_b(3*n_pts*n_dith), vel_b(3*n_pts*n_dith), cnt_b(n_dith), idid_b(n_dith))

        d = 0
        iseed = -4242; rnd = ran1(iseed); iseed = 1
        do k = 0, n_bundles - 1
            orb_idx = start_bundle + k
            i3 = mod(orb_idx - 1, nI3/3) + 1
            i2 = mod((orb_idx - 1)/(nI3/3), nI2/3) + 1
            e1 = ((orb_idx - 1)/(nI3*nI2/9)) + 1
            do ith = 1, 27
                d3 = mod(ith - 1, 3) + 1; d2 = mod((ith - 1)/3, 3) + 1; d1 = ((ith - 1)/9) + 1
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

        do irnd = 1, 2
            call run_one('rkn8_C_1e5',     0, 0, 1.0e-5_dp)
            call run_one('rkn8_D_1e5',     0, 1, 1.0e-5_dp)
            call run_one('rkn8_Dpf_1e5',   0, 2, 1.0e-5_dp)
            call run_one('rkn8_Dr_1e5',    0, 3, 1.0e-5_dp)
            call run_one('rkn6_Dpf_1e5',   1, 2, 1.0e-5_dp)
            call run_one('rkn6_Dpf_1e6',   1, 2, 1.0e-6_dp)
            call run_one('rkn12_Dpf_1e5',  2, 2, 1.0e-5_dp)
            flush(6)
        end do
    end do
900 continue
    print *, 'R2_DRIVER_DONE'

contains
    subroutine run_one(vname, meth, lay_i, tol)
        character(len=*), intent(in) :: vname
        integer(c_int), intent(in) :: meth, lay_i
        real(kind=dp), intent(in) :: tol
        call system_clock(c0)
        call r2_run_ode_c(meth, lay_i, n_dith, y0_b, xend_b, tol, tol, 10000000_c_int, &
                          step_b, xout_b, n_pts, yend_b, pos_b, vel_b, cnt_b, idid_b, &
                          t_nf, t_ns, t_na, t_nr)
        call system_clock(c1)
        dt_s = real(c1 - c0, dp) * inv_r
        call check_energy(n_dith, n_pts, y0_b, yend_b, pos_b, vel_b, cnt_b, irnd == 1, max_de_end, max_de_dns)
        print '(A,A,A,A16,A,I1,A,F8.3,A,I11,A,I9,A,I8,A,ES9.2,A,ES9.2)', &
            'R2_ODE ', trim(shell_tag), ' ', vname, ' r', irnd, ' s=', dt_s, &
            ' nfcn=', t_nf, ' nstep=', t_ns, ' nrej=', t_nr, ' dE_end=', max_de_end, ' dE_dns=', max_de_dns
    end subroutine run_one

    subroutine comp_energy(y, e)
        real(kind=dp), intent(in) :: y(6)
        real(kind=dp), intent(out) :: e
        real(kind=dp) :: ep
        call ip_potent(y(1), y(2), y(3), ep)
        e = ep - 0.5_dp * (y(4)**2 + y(5)**2 + y(6)**2)
    end subroutine comp_energy

    subroutine check_energy(nd, np, y0, ye, pos, vel, cnt, do_chk, m_end, m_dns)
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
                yt(1) = pos(base + kk); yt(2) = pos(base + np + kk); yt(3) = pos(base + 2*np + kk)
                yt(4) = vel(base + kk); yt(5) = vel(base + np + kk); yt(6) = vel(base + 2*np + kk)
                call comp_energy(yt, ee)
                m_dns = max(m_dns, abs((eb - ee)/eb))
            end do
        end do
    end subroutine check_energy
end program r2_hillclimb_driver
