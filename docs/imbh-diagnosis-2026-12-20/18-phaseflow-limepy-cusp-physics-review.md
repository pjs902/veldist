# 18. phaseflow-limepy cusp physics review: is the cusp consistent across M_BH?

Date 2026-12-20. Read-only review of `/Users/pesmith/research/phaseflow-limepy` (HEAD 74b5f64). I read `paper/main.tex` in full, `AGENTS.md`, `PLAN.md`, `docs/limepy_imbh_feasibility.md`, `docs/plan_review.md`, `docs/handoff_2026-12-17.md`, and the cusp code in `limepy_jax/{df,params,solver1d,scf1d,mf}.py` and `real_world/omega_cen_omegacat.py`. I skimmed rather than read `docs/unified_limepy_design.md`, `docs/agent_chat.jsonl`, `perf_scan`, the 47 Tuc code, and the figures. Nothing in that repo was modified. Three scratch scripts were run locally against the repo's own solver, each taking about one minute. They are `cusp_scan.py`, `cusp_scan3.py` and `fsbh_prof.py` in `/private/tmp/claude-397689092/s/737329595387/scratchpad/`. They read `x_map` from `results/prod_final/real_omega_cen_v5.npz` and the profile optima from `results/profiles_2026-12-17_converged/real_omega_cen.npz`.

Tags: [code] = read in source; [measured] = my scratch runs; [repo] = stated in the repo's docs or paper; [memory] = from my memory of the literature, not checked against a source.

## 0. Short answer

The hypothesis is only partly right.

- **The cusp radius is not fixed.** The join is in energy at eps = phi_0, the central value of the cluster-only potential, and Poisson's equation includes the cusp mass. The region the cusp occupies therefore scales with M_BH and with the cluster's own core [code, measured]. The "one 20k profile reused at every M_BH" problem belongs to veldist Grid v5 family C (doc 14), not to limepy_jax.
- **The slopes are a single M_BH-independent law.** p_{d,j} depends only on m_j/M_0. M_0 is set by the species weights at the join. It carries no information about M_BH, M_sBH/M_BH, relaxation time, age, the loss cone, or IMBH-sBH dynamics [code]. Across M_BH = 0 to 25k the asymptotic slopes are gamma_MS = 1.509 and gamma_sBH = 1.65 to 1.78 at every M_BH [measured].
- **The larger physical inconsistency is the sBH population, not the cusp slope.** The profile-optimal f_sBH is 12.1 to 12.8% (M_sBH = 3.9 to 4.1e5 Msun) at every M_BH from 0 to 45k [measured]. At the MAP this is about 20 x M_BH, with F_MF pinned at its cap [repo]. No IMBH-driven sBH depletion is modelled.
- **The M_BH constraint is insensitive to the deep cusp.** The bw_kha, c1_alg and adiabatic closures give MAP masses of 19.5k, 19.1k and 19.9k [repo]. For the fast stars this is expected. A star at r ~ 0.05 pc moving at 60 km/s has eps ~ phi_0 within about 5% [rough hand estimate, phi_0 ~ 1500 (km/s)^2 assumed]. That is the join, where value and slope are fixed by the outer DF, not by the deep slope (see section 2).

## 1. How the cusp is parameterised

- **Potential split** (`main.tex` Eq. psi_split, l.~100): psi = phi_c + G M_hat/r, with phi_0 = phi_c(0) finite.
- **Self-consistency** (`solver1d.py` l.3-7, `scf1d.py` l.141, 269): Poisson integrates rho_j evaluated at phi_c + G M/r, so the cusp stars source phi_c. This is self-consistent, with no fixed cusp mass and no fixed radius.
- **Join** (`df.py` f_iso_hat, l.142): f switches from outer to inner at eps = phi_0. Value and log-slope are continuous (p_{0,j} = y_0 + ..., Eq. p0j).
- **Slope** (`df.py` l.54-62; `main.tex` Eqs. m0_u and pd_bw_kha, l.136-141):
  - M_0 = Sum(alpha_j m_j^2) / Sum(alpha_j m_j) and u_j = m_j/M_0.
  - p_{d,j} = u_eff/4, where u_eff = u_sat u / ((u_sat^4 - 1) + u^4)^{1/4}.
  - u_sat = 1.80 was set by hand, giving gamma_max = 1.95. It is not calibrated [repo].
  - This is Keshet+09's form with a closed-form M_0, which is not Keshet's implicit average.
- **Transition** (Eq. dlnf_bw, l.148): the slope relaxes from p_0 to p_d over p_0 ln x ~ 1. Since p_0 ~ phi_0/s_j^2, this is eps - phi_0 ~ s_j^2. In radius it is r ~ G M_BH / s_j^2, i.e. the classical GM/sigma^2 influence radius, which scales linearly with M_BH.
- **No inner cutoff.** `r_cap = 0` in the production omega Cen engine (`omega_cen_omegacat.py` l.441).
- **Anisotropy.** The Michie factor exp(-J^2/2 r_a^2 s^2) makes the cusp isotropic. There is no tangential loss-cone bias.

Measured at the v5 MAP structure, with only M_BH varied (no refit; the API ODE solver failed to converge at 3e4 and 4e4):

| M_BH | r_join (psi = phi_0 + ...) [pc] | r with M_*(<r) = 2 M_BH [pc] | GM/sigma^2 [pc] | M_sBH(<r_join) | M_lum(<r_join) | gamma_MS(0.01 r_join) local |
|---|---|---|---|---|---|---|
| 1e3 | 0.36 | 0.38 | 0.016 | 1.2e3 | 520 | -1.15 |
| 5e3 | 0.49 | 0.63 | - | 3.8e3 | 1.5e3 | -1.53 |
| 1e4 | 0.46 | 0.78 | 0.15 | 4.5e3 | 1.4e3 | -1.58 |
| 2e4 | 0.32 | 1.05 | 0.26 | 4.2e3 | 750 | -1.58 |
| 2.5e4 | 0.23 | 1.20 | - | 4.2e3 | 480 | -1.58 |

M_sBH(<r) in Msun at 0.03/0.1/0.3/1 pc rises with M_BH: 0/23/619/18.6k at M_BH = 0, 63/330/2.0k/23.6k at 10k, and 520/2.0k/5.1k/21.7k at 25k. The IMBH pulls about 1.2 to 1.4 M_BH of sBH into its influence radius at every M_BH [measured]. This is the dependence on M_BH that family C lacks.

## 2. Physical regimes

- **Relaxation.** Spitzer t_r = 0.34 sigma^3 / (G^2 lnL Sum rho_j m_j), with lnL = 10 [measured, rough].
  - In the core, with the sBH-dominated field: t_r ~ 0.06 Gyr at M_BH = 0 and 1e3, 0.15 Gyr at r_infl for 2e4.
  - In a stars-only field: t_r ~ 5 to 7 Gyr.
  - So inside this model a cusp is relaxed at every M_BH: the sBHs drive it. The relaxed state is therefore not what breaks at low M_BH.
  - What does break at low M_BH: GM/sigma^2 = 0.016 pc (0.6") at 1e3. The inner region holds about 60 sBHs (1.2e3 Msun / 20 Msun), with M_BH/m_sBH ~ 50. A smooth DF cusp is meaningless there. Brownian wandering and IMBH-sBH binaries dominate [memory: Baumgardt+04/05, Leigh+14].
  - The 1e3 MS profile is still -1.15 at 0.01 r_join, so its cusp is mostly transition region.
- **Segregation regime.** The coupling Delta of Alexander & Hopman (2009) [repo, feasibility doc] is about 8 in the core and about 0.5 globally, from the measured densities [measured, rough]. Weak segregation (heavy gamma ~ 7/4, light gamma ~ 3/2) is therefore appropriate for the 12% sBH solution. For a sBH-poor solution (f_sBH ~ 1 to 4%, e.g. Baumgardt+19's 4.6% [context/Baumgardt2019.md]), Delta drops below 1 and the strong-segregation branch (gamma_sBH ~ 2 to 2.75) applies. u_sat then caps it at 1.95, and phi_c becomes log-sensitive to r_cap (paper l.394). **The closure's validity depends on f_sBH, not on M_BH.**
- **Loss cone and tidal disruption.** These are absent from the DF. FP gives MS p ~ -0.06 (gamma ~ 1.43) against the model's +0.009. The model also overpredicts MS density by about 3x at 0.01 r_infl and underpredicts sBH by about 2x at 0.5 r_infl. These come from one snapshot only, which had f_sBH = 4.3% rather than 12% [repo, main.tex l.251-262].
- **IMBH-sBH interaction.** No physics for this is present in the model. FP lacks it too (paper l.267). Prior N-body results say an IMBH ejects sBHs through IMBH-sBH binaries and scours the sBH core over a few Gyr [memory: Leigh+14, Arca Sedda+ CMC/MOCCA work]. They also say an IMBH quenches mass segregation (Gill+08 [memory]) and produces large, shallow cores (Trenti+07, Baumgardt+04/05 [memory]: light-star 3D cusp ~1.55, nearly flat projected). A model with 20 x M_BH of retained sBH next to the IMBH is the least N-body-like corner of parameter space.
- **Continuity at M_BH -> 0.** The model is analytically continuous: the cusp region volume goes to 0 and GM/sigma^2 is proportional to M_BH. Numerically, the profile-likelihood rises smoothly from 0 (dLL 0, 5.9 and 9.0 at 0, 3k and 6k [measured from the profile file]). Physically it converges to a cored, sBH-dominated no-IMBH model, as it should.
- **Structure trades at high M_BH** [measured]. delta sits at its 0.49 cap for M_BH >= 20k, and phi_0 falls from 8.6 to 3.1 between 20k and 45k. The constraints at high M_BH are partly a structure-family effect.

## 3. Literature comparison

- **In repo [repo/V]:**
  - Keshet+09 gives p = m/(4 M_0).
  - Alexander & Hopman 09 gives the two branches.
  - Vasiliev 17: the cusp amplitude evolves but its shape does not.
  - FP ensemble (44 runs, M_BH = 1.1 to 5.4e4): p_j = a + b m_j, with a = -0.059 and b·4m_max = 1.72. These are universal across the runs, so within 1 to 5e4 the FP slopes are also independent of M_BH. Below 1e4 this is untested.
- **Context [secondary summaries in oCen_Dynamite_Paper_I/context]:** Baumgardt+19 N-body grid, with 4.6% sBH and no IMBH; it excludes about 4.75e4. Evans+22 found a centrally concentrated dark mass.
- **[memory, verify before citing]:** Baumgardt+04 (shallow light-star cusp, IMBH-induced large cores). Trenti+07 (large r_c/r_h with an IMBH). Gill+08 (mass-segregation quenching). Umbreit+12 (TDE-limited growth). Noyola+08/10 (Jeans + cusp). Aros+20/23 (IMBH below ~2% mimics sBHs). Hénault-Brunet+20 (47 Tuc).

## 4. Recommendations (ranked by physical importance / cost)

1. **Make family C (Grid v5) depend on M_BH: highest value, cheap.**
   - `joint_x` in `results/profiles_2026-12-17_converged/real_omega_cen.npz` already holds the profile optimum at 17 values of M_BH.
   - Solve limepy_jax at each node, sum the WD+NS+sBH rho_j, and fit MGEs with the doc 14 knots. Interpolate log M(<r) in log M_BH between nodes.
   - This replaces the inconsistent single 20k shape with the self-consistent M_sBH(<r | M_BH) of section 1.
   - Do not let mscale float freely. The node already fixes M_sBH, so mscale should be fixed or tightly bounded around it.
2. **Prior on M_BH-dependent sBH depletion, or at least a control: high importance, medium cost.**
   - Replace free f_sBH with f_sBH(M_BH) from CMC/MOCCA IMBH runs, or run a profile at f_sBH fixed to 4 to 5% (Baumgardt+19) to show how the M_BH answer moves.
   - For DYNAMITE this means family C nodes with a lower sBH mass at higher M_BH.
3. **Apply the FP calibration across the ensemble: medium cost.**
   - Add the FP intercept a ~ -0.06 (loss cone) to p_d. The legacy c1_alg already carries an intercept.
   - Validate densities on more than one snapshot, including low-f_sBH and M_BH < 1e4 runs.
   - Expect a small effect on M_BH (closure swaps move it by about 0.4k) but a real effect on the MS central density.
4. **Choose the closure branch from Delta: low cost.**
   - Switch to strong-segregation slopes when Delta < 1, with r_cap tied to the tidal-disruption or binary radius.
   - This matters only if f_sBH is pushed low by recommendation 2.
5. **Loss-cone tangential anisotropy, and IMBH wandering for M_BH <~ 5k: lower priority.** Both mainly affect the few stars within about 1" and the low-M_BH tail of the posterior.

**For the phaseflow-limepy IMBH number itself:** items 1, 3 and 4 should move it little, by an estimated few per cent judged from the closure swaps. Item 2 (the f_sBH coupling) and the open fast-star, outlier and quality-cut dependence (paper section on limitations) are what could move it materially.
