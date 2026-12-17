# Pickup for Gemini (written 2026-12-17 ~12:00 UTC)

Claude audited Gemini's 2026-12-02..16 work and ran overnight jobs. This page is the entry point to resume.
Everything referred to here is committed and pushed. Read this page, then `07-priorities.md` and the tail of `12-launch-plan.md` (the running results log, newest last).

## 1. Rules the user confirmed on 2026-12-16 (they override older notes)
- **A1 Production code.** Production DYNAMITE is `pjs902/dynamite` feature/turbo-round, plus the fixes listed in section 3. It runs with the node `dr4std/grid` config and Active-GP BAPE. The gprun/prod line is superseded.
- **A2 Paper 1 inference.** Veldist histograms, then the DYNAMITE χ², then a grid, then a GP surrogate. There is no Laplace or exact statistic in paper 1; those are parked for paper 2.
- **A3 Option-B M/L.** Mass-segregation M/L (`MassSegregationMGE`, α_seg) is allowed if it is physically motivated. Constant M/L is the nested case α = 0.
- **A4 Grid v2/v3.** A new grid is sanctioned, but each change has to justify itself by A/B test.
- **A5 Dataset weights.** No ad hoc dataset weights. A 1/N_corr weighting is allowed only if it is derived and tested.
- **A6 Model and paper constraints.**
  - No dark matter halo.
  - PSF = 0 for HST and LVM.
  - Never call the code "turbo" in the paper.
- **A7 Git.** The fast-star RVs are published, so everything goes into git and is pushed. Nothing may live only on the nodes, in /tmp or in worktrees.
- **Writing.** Simplicity of method and presentation comes above everything except completeness and truth.
- **Scope.** limepy_DF, rotating_limepy and phaseflow-limepy belong to another agent. Do not review them or touch their node jobs: they are the JAX processes on nodes 11 and 12.
- **Node rules.**
  - Launch with `$W/launch.sh` only.
  - Run the precheck before every launch.
  - Never touch tmux session 0.
  - No unbracketed `pkill`.
  - Write only inside `W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat`.
  - The 16-core cap is soft; memory (≥300 GB left free) is hard.
- Commit with `git commit -F file`, because a hook trips on some message text. veldist and the dynamite fork are public repos.
- The user's local time is about UTC−4.

## 2. What the audit established (evidence in docs 08–17 and 12-launch-plan)

**The turbo code is correct and more accurate than the legacy code (doc 10, three files).**
- The force error is about 1e-7, against 1e-4 for legacy.
- The trajectory difference between the two codes is 1.3× the trajectory noise, and it comes entirely from the potential table.
- The NNLS reproduces the legacy weights to 1e-14.
- Initial conditions, streaming readers and light-only density are bit-identical.

**One real bug was fixed:** the PSF random-number stream was not invariant to chunking (turbo-fixes 2ea7bb6). At PSF 0 the fixed output is byte-identical.

**Reproducibility:** rerun_top reproduces the grid kinchi2 553,257.75 exactly.

**Seed noise:** σ_mc at the optimum is about 200–300. The top-5 ranking (2.1k spread) is therefore meaningful, and 08-grid-integrity's "best only 18%" conclusion is superseded.

**κ:** about 6.0 overall (HST 4.8, MUSE 6.4), from the exact per-star −2lnL against the diagonal χ². For Gaia PM the diagonal χ² differences (12.6k) are not supported by the exact likelihood (529, opposite sign). This is open (section 6).

**Low M_BH (lowmbh A/B):**
- At the two best geometries the kinematics prefer M_BH ≤ 6k: 551,740 at 6.3k, and 550,606 at 3.2k, which is the prior floor.
- Away from those geometries all models are worse.
- The fast stars exclude M_BH < 10k.
- The tension is with the sBH prior, which is too narrow.

**First κ posterior (`dr4std/inference/posterior_kappa.py`):** M_BH q16/50/84 = 3.7k / 6.8k / 59k. It is surrogate-limited and **not quotable**.

**Regulariser.** The user adopted quadratic KL (Pearson) toward the luminous M_rad prior, conditional on audit_reg and a replica re-solve.
- λ is fixed by rule: the smallest λ that converges with penalty below the realisation noise, with Δχ²_IMBH flat over a factor 10 in λ.
- On the real library at λ = 10, ADMM converges with the active-set finish: 860 iterations at ρ = 0.3, certified, penalty 154, so λ = 10 passes the rule.
- KL gives kinchi2 603,043 against 610,357 for the production ridge.
- **Code:** feature/production-v3-kl. Config keys:

  ```
  ridge_mode: pearson_kl_mrad
  ridge_kl_lambda
  ridge_kl_prior
  ridge_kl_prior_floor
  admm_rho: 0.3
  admm_polish_gap: 1e-6
  ```

**production-v3 speed-ups give identical outputs and are 15–35% faster.** The Gram build (about 1,100 s) now dominates the solve.

**Option-B (doc 17):**
- Bound α_seg to [0, 1.5].
- The template is LIMEPY δ = 0.17 with no BH, and its provenance is split. **Regenerate the template from one script before any use.**
- **The escape term omits the Option-B mass.** That must be fixed before any run with α_seg > 0.

## 3. Code state (pjs902/dynamite, public fork; upstream master untouched)

| branch | content |
|---|---|
| feature/turbo-round (e7596e8) | production base |
| feature/turbo-fixes | per-orbit RNG reseed (chunk invariance), directory-reuse guards, ADMM status in meta, hardening |
| feature/production-v3 | speed-ups (direct finish, strided PM pack, single PM read), Option-B `MassSegregationMGE`, quadratic-KL ridge mode; unknown weight_solver keys raise |
| feature/production-v3-kl (0de7c1c) | **candidate production**: direct finish = primal-dual active-set loop with KKT certificate. Not yet merged into the production line (task 8) |
| feature/turbo-round-lint | lint gate, bit-identical |
| feature/grid-v2-fixes, escape-feasibility, fast-star-hist | older lines; chi2_ext `+=` fix is on escape-feasibility and grid-v2-fixes |

Other repos:
- **veldist** (feature/fit-statistic): docs, the node workspace mirror `experiments/fitstat/node_workspace/`, and figures.
- **dynamite_analysis** (feature/elliptical-maps, merged; 410 tests): exact PM-histogram projection, isophote and tensor maps, and log-r occupancy.
- **Paper** (oCen_Dynamite_Paper_I, private, main): sample701.tex has false claims removed and stale figures marked `\ps`; the results are still NNN.

## 4. Node jobs at handover (check with `tail $W/logs/NAME.log; cat $W/logs/NAME.exit`)

**audreg_cf01 (node 11) and audreg_701 (node 12)**
- Script: `$W/audit_reg/audit_reg.py`. It runs 10 regulariser and mass-row variants per model, using dynamite-v2's plain ADMM (no direct finish).
- After 12.7 h, 3 of 10 variants are done in each: prod_col003, fix1b_col003, fix1b_flat1.
- The weights so far are in `$W/audit_reg/out/{cf01,m701}_weights.npz` and `*_solve_meta.json`.
- The scorecard (per-dataset χ²) is written only at the end. On the current path that is about 2 more days.
- Proposed to the user, not yet approved:
  1. Score the saved weights now with `ab.score_weight_vectors` in a separate job. This gives the reproduction gate: prod_col003's 5-dataset kinchi2 must match 554,663.0 (007_001) / 549,182.6 (cf01) to within about 100.
  2. Split the remaining variants (rad1/rad10/rad100 first) across more jobs. Each job needs a distinct `--tag`, otherwise it overwrites the npz.
  3. If the rad variants hit the 20k-iteration cap, re-solve them with production-v3-kl's solver. Traps:
     - v3kl's weight_solvers imports `dynamite._array_types`, which v2 lacks;
     - ab_gram_study forces dynamite-v2 onto sys.path;
     - the ridge sits in raw G, so `ridge_shift` = add_j/cn_j² per orbit and `chi2_scale` = b_max².

  Validate any new solver path by re-solving the 3 finished variants to the same χ².
- Then summarise:

  ```
  python $W/audit_reg/summarise.py out/cf01_scorecard.json out/m701_scorecard.json
  ```

**t3_best_leg4242 (node 12)**
- The old-code (legacy) re-solve of the best geometry, to measure the offset of the 52 legacy models in the grid.
- It is in a single-threaded Python legacy Gram build (PID 3031157, about 12.7 h) with no ETA.
- Compare its result against the turbo control at 553,257.75.
- It does not block Grid v3.

**Finished overnight:** rerun_top, ps_replicas, lowmbh A and B, kappa_prod5, v3_cells and v3kl_cells. Results are in 12-launch-plan.md.
- 4 of the 9 ps_replicas did not print DONE. Check their logs.

## 5. Next steps (user's queue, in order)
1. Get the audit_reg verdict.
   - Mass rows: production 1% per cell vs 40 shell rows (fix1b).
   - KL must not bias Δχ²_IMBH.
   - Then re-solve the rerun_top seed replicas with KL (does it cut seed noise?).
   - Record the result in 12-launch-plan.md.
2. Read t3_best_leg4242 and decide whether the 52 legacy models must be re-integrated.
3. Finish the Grid v3 config.
   - Files: `$W/dr4std/grid_v3/config_draft.yaml`, built by `stage_grid_v3.py` (mirrored in veldist).
   - The launch is gated by a grep for TODO. Fill:
     - α_seg [0, 1.5];
     - sBH prior widened to log10 mscale [−0.3, 1.0] and log10 rscale [−0.3, 0.5];
     - M_BH prior floor lowered below 3.2k;
     - KL with λ = 10, `admm_rho: 0.3`, `admm_polish_gap: 1e-6`;
     - code path production-v3-kl;
     - `intrinsic_mass_mode` from audit_reg.
   - Already set: ml lower bound 2.1, n_max_mods 120, LVM PSF 0.
4. Make the escape term include all dark mass, including the Option-B mass.
5. Regenerate the Option-B template from one script.
6. Data prep (doc 16):
   - perspective correction for RVS and MUSE;
   - LVM errors too small;
   - one pack builder plus a checker;
   - the LVM notebook still writes PSF 1.0;
   - the elliptical Gaia-DR4 add-back (doc 14).
7. **User decisions pending:**
   - LVM: drop it, keep only the 36 bins, or add a noise term;
   - distance: 5.494 vs 5.43 kpc;
   - blending cut;
   - Gaia inner cut at 300″;
   - systemic velocity per dataset.
8. Merge production-v3-kl into the production line, then launch Grid v3. Goal: launched within about 2 days and finished in about 2 days.
9. Paper 1:
   - fill the results;
   - regenerate every figure from the final grid;
   - state the prior table;
   - say "fixed model budget".

## 6. Open minor items
- The occupancy plot x-axis should be log.
- The Option-B full-file check script calls `LegacyWeightSolver` from the wrong module.
- Remove the `*.dens.npz` caches in the production model dirs.
- Investigate the Gaia diagonal-vs-exact χ² anomaly.
- The GP/BAPE/pocoMC audit (doc 15) has to be closed before any posterior is quoted.

## 7. Do not
- Do not quote any M_BH posterior yet: it is surrogate-limited.
- Do not add dataset weights, a dark matter halo or a PSF > 0.
- Do not launch Grid v3 with TODOs in the config or with α_seg > 0 before the escape-term fix.
- Do not mix code versions inside one grid.
- Do not commit unpublished collaborator material. Some local paper context files are deliberately kept out of git; the user will share what is needed.
- Do not rsync Gaia DR4 raw data to the laptop.
