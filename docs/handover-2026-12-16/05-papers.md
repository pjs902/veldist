# 05 — Papers: oCen_Dynamite_Paper_I (sample701.tex), paper-2 archive, other paper repos

Auditor: read-only inventory, 2026-12-16. Nothing compiled or edited. Line numbers are the **current working-tree** \`sample701.tex\` unless marked HEAD (= \`b8d1ed6\`, 2026-11-23, the last commit).
Unpublished-data rule: fast-star / Goold2026 velocity values are cited by line only, not copied here.

## 1. Summary

- **The whole paper diff is uncommitted, from the Gemini window.** The rewrite is 549 insertions and 677 deletions in \`sample701.tex\` (mtime Dec 15 12:27). The three tables were rewritten, \`paper2_laplace_archive.tex\` was added, and \`research.bib\` grew by 1837 lines (Dec 16 11:50). The PDF and log were recompiled Dec 15 12:30. Paper-1 HEAD is still 2026-11-23.
- **Direction of the change matches the Dec-9 decision.** The per-star Laplace likelihood, sharpening and its tests were removed. The fit is now the standard DYNAMITE histogram chi2 on veldist histograms (\`:514-535\`). Data moved DR3 to DR4 PM plus DR4 RVS, and the outer HST/JWST fields became external checks. An independent library is integrated per Upsilon (\`:385-388\`), which agrees with paper1-ml-rescaling. **KEEP that skeleton.**
- **The paper now violates the simplicity principle badly.** The abstract, intro, conclusions and three appendices lead with engineering: the C2 tricubic B-spline, energy-graded chunking, float64 streaming Gram/ADMM, and a 4-phase active GP with BAPE, Kriging-Believer, BoTorch priors and pocoMC. They also lead with a new "central-IMBH chaotic scattering of box orbits" thesis. Little of this is needed to state the omega Cen result. **SIMPLIFY hard.**
- **The headline new physics claim is not established.** "Global triaxial chi2_kin is biased against an IMBH" (abstract \`:74-77\`, \`:825-839\`, \`:946-969\`, conclusion 5) rests on one fixed-geometry sweep.
  - The sweep arithmetic is VERIFIED.
  - The free-parameter kin-only posterior (N=184) still has median M_IMBH ≈ 16k Msun.
  - The sweep's no-IMBH point (100 Msun) lies outside the prior (10^3.5-10^5).
  - Gemini's own fix1a+1b test makes the two models tie (Δ = -72) rather than favour the IMBH.
  - The mechanism numbers (129x retries, angular-momentum jumps) have no local source. **NEEDS-TEST; remove from the abstract.**
- **There are CONTRADICTED statements.**
  - (a) "10x Gaia weighting ... leaving HST intact" (\`:700-703\`): HST chi2 rises 488,927 to 557,712 (+14%).
  - (b) sigma_MC ≈ 592 (\`:660-661\`, \`:975\`, \`:1271\`): the adopted audited GP gives 370; other estimates are 322, 250 (at floor), 82 and 880. No 592 exists.
  - (c) The chi2 shares 88.1/10.7/1.3% are called "best-fit" (\`:681-687\`, \`:972\`). They are from model 007_001, the counterfactual baseline. The N=184 best (012_002) gives 89.1/9.6/1.4%.
  - (d) The 38x retry reduction is credited to the B-spline and analytic BH. Gemini's own TASKS.md:14 says it is "driven primarily by dither_rtol inheritance (~16.5x)".
- **The M/L(r) explanation is asserted, but the only tests so far point the other way.** See \`:980-991\` and conclusion 6. The Kamann logistic run kam01 is +13,217 worse in chi2_kin. Grid-v2 bench_02 (alpha-seg=1) is +6.6k worse than bench_01 (unweighted). The "exact spherical Jeans ... virial wall" (\`:704-705\`) has no local source.
- **All 20 included figures predate the window and are stale.** mtimes are Nov 16-23: DR3 data, prod1/Laplace-era models, 74-model GP. Captions were rewritten to describe DR4, RVS, N=184 and 10x Gaia content the PDFs cannot show. Scripts r10_aniso.py (Dec 8), d2_maps.py and r_fits.py (Dec 3) were edited but never re-rendered.
- **No adopted result numbers are in the paper (all NNN), although posteriors exist.**
  - \`dr4grid_final_N184/audited_linlog/final_audited_summary.json\` gives M_IMBH by scenario. With fast stars, it moves by about 50% between the NW-offset and AvdM10 centres (medians ~31k vs ~46k), which is more than 1 sigma.
  - The kin-only and T-sensitivity results also exist.
  - Which GP (log1p / linlog / "linear-basin") is adopted is ambiguous.
  - Grid v2 was staged Dec 16 but not launched. It is 8-D (adds alpha-seg, rscale-sbh >= 0.85) and uses "Pareto" dataset weights (veldist 8, LVM 8, Gaia 4, RVS 8). If adopted, it would invalidate the 7-parameter, uniform-weight description.
- **Blocker before any commit or push:** \`Goold2026\` (arXiv 2612.17784) was added to research.bib in this window. It is not at HEAD. TASKS.md:1672 says Goold's final RVs were still pending ~Dec 1. Per-star fast-star values from it sit at \`:100-105\`, \`:577-602\` and \`:706-711\`. Confirm it is public before anything is pushed (paper-commit-main pushes to main).
- **Other paper repos touched in the window:**
  - \`rotating_limepy/paper/main.tex\` (Dec 16) and \`phaseflow-limepy/paper/main.tex\` (Dec 16; repo created Dec 15, main.tex dirty). Both are new omega Cen / IMBH papers.
  - rotating_limepy quotes f_BH = (7.77 ± 0.60)% for omega Cen, in tension with paper 1's sBH scale. With f_M ~1.3 x 4.68e4 Msun, that is ~1.6% of 3.8e6 Msun; this is my own arithmetic, so check it.
  - phaseflow-limepy cites Goold2026 and uses d = 5.43 kpc where paper 1 uses 5.494.
  - Also touched: \`bar_df\` and \`ngc1916_roman\`, both unrelated. No veldist methods paper was found.

## 2. Inventory

| Item | Path(s) | What it is / does | Date (mtime) | Evidence / status |
|---|---|---|---|---|
| Manuscript rewrite | \`oCen_Dynamite_Paper_I/sample701.tex\` | DR4 rewrite. Laplace removed. Histogram chi2. Engineering + chaos + active-GP content added. All results NNN. | Dec 15 12:27 | \`git diff --numstat\`: +549/-677. Uncommitted. |
| Datasets table | \`tables/datasets.tex\` | DR3 Gaia and 3 outer-field rows replaced by DR4 PM (30,035 stars / 69 bins / 27^2 x 4.1) and DR4 RVS (1,554 / 18 / 26 x 4.8) | Dec 15 12:25 | DR4 PM and HST counts VERIFIED vs \`inference/grid_v2_figs/ncorr_summary.json\`: nstar 30035, n_ap 69, med 483; HST 610,822 / 1406 / 432. Gaia DR4 citation missing ("\gaia\ DR4" bare). |
| Fit-statistics table | \`tables/fitstats.tex\` | Q (Laplace) → chi2 budget. Row counts filled, chi2 all NNN. | Dec 15 12:25 | Row counts VERIFIED: 1406x529 = 743,774; 69x729 = 50,301; 166x21 = 3,486; 18x26 = 468; 107x2 = 214; total 798,243. |
| Parameters table | \`tables/parameters.tex\` | q range 0.40-0.83 → 0.20-0.75; Upsilon 2.5-3.5 → 2.4-3.4; CMC sBH normalisation stated | Dec 15 10:42 | q' = 0.766 is **exactly cos 40° = 0.766044**, the DR4-MGE fit floor (\`grid_v2_figs/mge.ecsv\` row sigma = 192.1"; TASKS 12-04: "the fit hits the q >= cos 40 deg floor ... Decision needed"). The table and \`:357-358\` present this as a measured flattest component. |
| Paper-2 archive | \`paper2_laplace_archive.tex\` | 1.1 kB comment stub with \`git show HEAD:sample701.tex\` line ranges and 2 summary bullets | Dec 15 10:42 | Pointers VERIFIED at HEAD: L473 "The Per-Star Likelihood", L1020 "Why Not a chi2", L1186 "Tests of the Per-Star Likelihood". Header says "Preserved verbatim"; that is FALSE, it is a pointer. Pointers say "HEAD", which moves on the next commit: pin to \`b8d1ed6\`. Not \\input anywhere, so it does not compile into paper 1. |
| Bibliography | \`research.bib\` | +1837/-88 lines; ~80 new 2026 keys (DR4 papers, Goold2026, Miyazaki, ...) | Dec 16 11:50 | Looks like a reference-manager export; editor UNVERIFIED. 6 cited keys undefined both at HEAD and now (pre-existing): Anderson2010b, Noyola2010, Husser2013, EvansStrigariZivick2022, SmithXI, 2026ApJ..1006L...1W. |
| Build outputs | \`sample701.pdf/.bbl/.log/.aux\` | Recompiled (latexmk-style outputs) | Dec 15 12:30 | Log: undefined citations as above. Compiled 3 min after the last tex save. |
| AGENTS.md | \`AGENTS.md\` (untracked) | Copy of CLAUDE.md for Codex; says "all figures commented out", which is stale | Aug 31 | Pre-window. Not Gemini. |
| Untracked PNGs | \`figures/d2_los_data.png, d2_pm_data.png, d3_dispersion_profiles.png, m1/m2/m3 *.png, m6_sharpening_data.npz, r2_mass_decomposition.png, r3_escape_velocity.png, r4_counterrotating_fraction.png, r5_beta_r.png\` | Old previews | Nov 16-17 | Pre-window. None are \\included. |
| Included figures (20) | \`figures/{d1_coverage,d4_rotation_tie,d2_maps,d3_profiles,m5_ic_coverage,m1_veldist_demo,m4_rotation,r10_aniso,r1_residuals,r11_maps_{veldist,hst_pm,gaia_pm,lvm},r_fits,r6_imbh_profile,r2_mass_escape,r4_orbits,r7_core_rotation,r12_holdout,r9_search}.pdf\` | Results/data figures from \`veldist/experiments/fitstat/paper_figs/*.py\` | Nov 16 - Nov 23 | **All STALE** w.r.t. DR4 / N=184 / histogram chi2. See section 3.4. |
| Source: counterfactual sweep | \`veldist/experiments/fitstat/inference/counterfactual_summary.json\`, \`diff_cf01_vs_701.json\`, \`run_counterfactual_batch.py\` | 6 fixed-geometry models (cf01-06) around 007_001 | Dec 14-15 | Numbers in \`:826-836\` and tab:counterfactuals VERIFIED (section 3). |
| Source: N=184 posterior | \`inference/dr4grid_final_N184/{inference_summary,verification_report,loo_diagnostics_final,best_012_002_fitstats}.json\`, \`audited_linlog/final_audited_summary.json\` + scenario npz | Final GP/pocoMC posteriors, 8 scenarios, OOS verification | Dec 15 13:41-15:53 | Exists; paper uses none of its numbers (NNN). |
| Source: Gaia weighting test | \`inference/gaia_aniso_results.json\`, \`gaia_anisotropy_feasibility.py\` | 007_001 at w_Gaia = 1/10/50 and Gaia-only | Dec 15 | Supports the 96% / -23,402 figures. Contradicts "HST intact". |
| Source: M/L(r) prototype | \`inference/grid_v2_figs/kamann_proto_results.json\`, \`kamann_ml/\` | 1 logistic M/L(r) model (kam01_mild) | Dec 16 05:08 | Δkin +13,217 vs 007_001 (worse). Job \`kamann_proto_n11\` still running per handover index. |
| Source: grid v2 | \`inference/stage_grid_v2.py\`, \`test_v2_fix1ab_proof.py\`, \`grid_v2_figs/{v2_fix1ab_proof,benchmark_v2_audit,d5250_cf07_audit,stage0_baseline}.json\` | Staged 8-D grid with new intrinsic-mass rows (Fix 1B), uniform-w ridge (Fix 1A) and Pareto weights; d = 5.25 kpc probe | Dec 16 | Not launched ("NEVER launches"). Not in the paper, but the paper's discussion (\`:967-969\`) argues for its Fix 1B. |
| Other paper: rotating_limepy | \`/Users/pesmith/research/rotating_limepy/paper/main.tex\` | New rotating multi-mass LIMEPY paper; omega Cen + 47 Tuc fits | repo commits Dec 15-16 (5 commits, TZ -0400/-0500/+0100) | Content not audited. Quotes omega Cen f_BH. |
| Other paper: phaseflow-limepy | \`/Users/pesmith/research/phaseflow-limepy/paper/main.tex\` | New cusp-matched LIMEPY + IMBH paper (omega Cen, 47 Tuc); abstract result \\TBD | initial commit Dec 15; main.tex modified Dec 16 10:50 (dirty) | Content not audited. Cites Goold2026 (4x). Uses d = 5.43 kpc. |
| Other: bar_df, ngc1916_roman | \`.../bar_df/paper/main.tex\` (Dec 16), \`.../ngc1916_roman/paper/main.tex\` (Dec 14) | Unrelated projects | — | Out of scope; listed only. |

## 3. Claims audit

### 3.1 Numbers that trace to a source

| Claim (line) | Status | Evidence |
|---|---|---|
| Counterfactual sweep: cf01-cf06 Δchi2_kin and chi2_mass (\`:826-836\`, \`:1174-1205\`) | VERIFIED | \`counterfactual_summary.json\`: -5480.4, -4056.7, -2900.6, +10352.8, +6678.2, +19545.3; mass 26311.4 ... 38788.6; base kin 554,663.0. +12,477 and +15,833 follow. |
| Inner HST +3,171; outer HST -5,775; Gaia -2,261; intrinsic -9,182; per-bin +97/+48/+22/+3 (\`:829-834\`) | VERIFIED | \`diff_cf01_vs_701.json\` ring sums: inner 121,862 vs 118,692; outer 356,382 vs 362,158; set3 57,094 vs 59,355; intrinsic 25,398 vs 34,580. |
| 10x Gaia recovers 96% of the Gaia-only gain; ΔchiGaia = -23,402 (\`:700-701\`) | VERIFIED | \`gaia_aniso_results.json\`: set3 59,355 → 35,954 (w10) vs 34,904 (Gaia-only); 23,401/24,451 = 95.7%. |
| "... while leaving HST intact" (\`:702-703\`) | **CONTRADICTED** | Same file: set1 (HST) 488,927 → 557,712 at w_Gaia = 10. |
| HST 88.1%, Gaia 10.7%, LOS 1.3% of chi2_kin for "the best-fit model" (\`:684-687\`, \`:972-974\`, \`:532\`) | **CONTRADICTED (wrong model)** | These are 007_001 (\`diff_cf01_vs_701.json\`): 488,927 / 59,355 / 7,366 of 554,663 = 88.15/10.70/1.33%. The N=184 best 012_002 (\`best_012_002_fitstats.json\`, y_min 553,257.75) gives 89.1/9.6/1.4%. Set mapping set0 = MUSE, 1 = HST, 2 = LVM, 3 = Gaia, 4 = RVS is inferred from chi2 magnitudes and the per_ds_kin labels in benchmark_v2_audit.json. |
| sigma_MC ≈ 592 "inferred by our linear-basin GP" (\`:660-662\`, \`:975\`, \`:1271\`) | **CONTRADICTED** | \`final_audited_summary.json\`: inferred_sigma_basin 369.98 (linlog). \`loo_comparison.json\`: linear_basin 321.7, log1p 250.0 (= floor), linlog 370.0. \`inference_summary.json\`: 81.7. TASKS.md:23: 880 (41 models). Replicas TASKS: ~175/pair. No 592 found. |
| sigma_MC "600-1300 ... confirmed by random-seed and integration-replica tests" (\`:660-662\`) | UNVERIFIED / partly contradicted | TASKS.md:19: seed-only Δchi2 +2,890, replica -3,315, -1,229; replicas (TASKS 2026-12-07) ~175 per pair. These are different quantities; the range is not stated in any source found. |
| T = 2000, "~1.6x the sqrt(2 N_obs) = 1,263 heuristic"; sensitivity over T ∈ {600, ..., 4000} (\`:663-669\`) | VERIFIED that the runs exist; justification UNVERIFIED | \`final_audited_summary.json\` has temp_reweight T600-T4000. T600 ESS = 214 of ~4.4k, so the low-T end is weakly sampled. sqrt(2 x 798,243) = 1,263.5 ✓. T = 2000 is a choice, not derived. |
| GP "audited linear-basin Matérn-5/2 with standard BoTorch priors" (\`:643-647\`, \`:1264-1271\`) | UNVERIFIED / naming inconsistent | inference_summary says gp_warp "log1p"; the adopted audited summary says "linlog"; the paper says "linear-basin" and "unwarped". Which surrogate produced the posteriors to be quoted is unclear. |
| "preserving calibrated uncertainties" (\`:1043\`) | **CONTRADICTED** | \`verification_report.json\`: OOS z_g std = 0.59 (z_dy std 0.54), i.e. GP errors ~2x too wide (conservative, not calibrated). IS ESS 11.4/24. |
| 24 OOS verification draws, N = 184 models (\`:674-676\`, \`:648-651\`) | VERIFIED | \`verification_report.json\` n_valid 24; \`inference_summary.json\` n_models_total 184. |
| Weight-solver parity Δchi2 = -1.6e-6, KKT <= 5.7e-8, 8.9 / 15.3 min (\`:622-625\`, \`:1167-1171\`) | UNVERIFIED here (see 03-node-dynamite) | Consistent with TASKS.md:9 and :17 (8.92 min, 15.34 min, gap 1.6e-10-5.7e-8). The specific -1.61e-6 is not in TASKS. |
| B-spline force error 3.0-4.4e-7 vs 1.7-3.6e-4, 565-896x (\`:397-399\`) | Consistent with TASKS | TASKS.md:8 gives 3.01e-7 / 3.97e-7 (paper says up to 4.4e-7) vs 1.70e-4 / 3.56e-4. Raw files \`speed/validation_data/force_err_*.txt\` exist; not re-read. |
| 38x fewer retries **because of** B-spline + analytic BH (abstract \`:64-66\`, \`:400\`, \`:1036\`) | **CONTRADICTED (attribution)** | TASKS.md:14: "37.9x fewer DOP853 retries ... driven primarily by \`dither_rtol\` inheritance [~16.5x on m06 ablation] + analytic BH + C2 force". |
| Turbo equivalence Δchi2_kin = -112 ± 638, Δmass -95 ± 627, Spearman 1.000000 (\`:1162-1165\`) | Consistent | TASKS.md:16 gives ±610.9 / ±600.5 (ddof 0); x sqrt(12/11) = 638 / 627 ✓. "p = 0.18" UNVERIFIED. |
| 12-model batch 36.9 h / 13.7 h → 2.41 h (\`:404\`, \`:1219-1221\`) | Consistent | TASKS.md:13. Not independently checked. |
| Chaos mechanism: retries rise 129x, angular momentum 3.5-4.8x, angular contrast -30-70%, 6,800 inner cells hold 0.022% of light yet give 47% of the mass drop, box weights suppressed 10x, "-8,036" outer tension (\`:958-966\`) | UNVERIFIED | No local source found (grep of \`plot_counterfactual_chaos.py\`, \`test_v2_eim_and_weights.py\`, \`plot_counterfactual_slices.py\`, audit_iter6). "6,800 cells" matches the Fix-1B docstring (shells 0-16). May be on the node (03-node-dynamite). |
| "This isolates central-IMBH chaotic scattering ... as a systematic bias" / "proving" (\`:837-839\`, \`:1182-1183\`, conclusion 5) | **NOT ESTABLISHED (NEEDS-TEST)** | (i) One geometry, one sBH setting. (ii) cf01 M = 100 Msun is outside the prior (10^3.5). (iii) Kin-only free-parameter posterior: M_IMBH q16/50/84 = 6.6k / 16.4k / 36.5k (\`final_audited_summary.json\` kin_only_T2000), not a strong push to zero. (iv) \`v2_fix1ab_proof.json\`: Fix 1A alone keeps Δkin(cf01 - 007) = 545,975 - 550,277 = -4,302 (78% of the effect); Fix 1A+1B gives -72 (a tie, not an IMBH preference). Its mass1pct metric jumps to 10^7-10^8, which may only reflect rows removed by Fix 1B; definition not checked. |
| sBH +4.9e4 Msun leaves chi2_mass flat within <500 (\`:834-837\`) | VERIFIED | cf05/cf06 mass 35,096.5 / 35,186.6 vs baseline 35,564.9 (baseline mass from paper table; summary json has no base mass). |
| Outer σR overshoot 10-15% "even fitting Gaia alone"; "exact spherical Jeans modeling confirms ... virial equilibrium wall" (\`:703-705\`) | UNVERIFIED | Gaia-only run exists. No Jeans code or output found locally (\`rg -i jeans\` in inference/ and kamann_ml/: none). |
| Intermediate-radius overshoot: MUSE +7-10%, LVM +6.7%, RVS +8.1%, Gaia +8-13% at Upsilon ≈ 2.91 (\`:692-696\`) | UNVERIFIED | Not traced. Ring moments in \`best_012_002_fitstats.json\` etc. could check this. |
| Equipartition shifts 4-6% between 0.55 and 0.80 Msun tracers (\`:985-988\`) | UNVERIFIED | No computation found. |
| Radial M/L(r) as a contributor (\`:982-985\`, conclusion 6) | **Not supported by tests run** | kam01_mild Δkin +13,217 (worse). benchmark_v2: bench_02 (alpha-seg = 1, ml 2.68) unweighted kin 541,187 vs bench_01 (const) 534,604 (+6.6k worse). |
| Outer σT/σR: "1.05 ± 0.03 beyond 1200"" (\`:319-320\`) vs "1.12-1.16" (\`:699-700\`, \`:990\`, \`:1033\`) | **Internally inconsistent** | Data rings in \`benchmark_v2_audit.json\` (PA-corrected): 1.083 (1100-1500"), 1.072 (1500-2100"). Neither statement matches. |
| Data/model escape speeds: stars-only 65.8 → 62.4 km/s with tidal truncation, sqrt(2Φ(r_t)) = 20.96 (\`:595-597\`, \`:815-819\`) | UNVERIFIED | Not traced (likely \`plot_goold26_synthesis.py\` / \`plot_enclosed_mass_and_fixed_sbh.py\`). |
| Gaia DR4 2.7x more sources, 2.9-4.9x smaller errors; RVS calibration (1,379 APOGEE stars, -0.12 ± 0.05, 1.009, 216 binaries) (\`:192-205\`) | UNVERIFIED | Belongs to omegaCen/gaia_dr4 (04-siblings). |
| Distance 5494 ± 61 pc (\`:222-223\`) | Consistent with standing practice | TASKS.md:325 (D = 5.494 for all DR4 code). Gemini also ran a d = 5.25 kpc probe (\`d5250_cf07_audit.json\`) that is not in the paper; status unclear. |
| MGE: 14 Gaussians, sigma 2.0-1773", flattest q' = 0.766 at 192" (\`:353-358\`) | VERIFIED as numbers; **misleading as stated** | \`grid_v2_figs/mge.ecsv\`: 14 rows, sigma 2.000-1772.8, min q 0.766044 at 192.1". That is the cos 40° floor (TASKS 12-04: DR4 shape-bin decision was pending). I did not check whether production dr4grid used this exact file. |

### 3.2 Things that are true and fine
- Removal of the Laplace per-star material and its tests (HEAD L473-567, L1020-1038, L1186-1313) agrees with the 2026-12-09 decision (paper1-stays-laplace-no-oscillation). VERIFIED by diff and archive pointers.
- The histogram-chi2 description (\`:517-535\`) is the standard veldist + DYNAMITE route. Deferring the per-star likelihood to Paper II is stated (\`:535\`, \`:977-978\`).
- The veldist method section (\`:449-497\`) and Appendix A (\`:1116-1145\`) are essentially HEAD text. Appendix A still cites validation.md numbers and is unchanged.
- Datasets/fitstats row counts: VERIFIED (section 2).

### 3.3 Internal errors and leftovers in the text
- \`:204\` says RVS histograms have "19-cell"; \`:489\` and the datasets table say 26 cells of 4.8 km/s.
- \`:443\` says "163 bins" (h4 test); MUSE has 166 bins everywhere else. Possibly a different sample; unexplained.
- \`:496-497\` says Sheppard correction is applied "in the fit to the orbit model, the model histograms (Section methods:likelihood)". That section no longer mentions any such correction. Whether production DYNAMITE applies it is UNVERIFIED.
- \`:901\` says "As noted above (Figure orbits), the best model has no net rotation inside ~60"". The sentence it refers to was deleted.
- \`:221\` still bins "outer-field stars", which are no longer fitted. \`:243-264\` and fig:rotation_tie (outer-field rotation tie, FPR offset, F1 galaxies) feed nothing in the fit now.
- \`:331-344\` Rotation paragraph: the 1.25 ± 0.06 HST/Gaia step and 4.6 sigma numbers are DR3-era (flagged by its own \ps \`:313-314\`).
- fig:holdout caption (\`:935-939\`) describes "four data sets" without RVS. Results subsection \`:923-930\` is a placeholder.
- fig:orbits caption (\`:886-887\`) still says "Production re-solve of orblib_001_001 (prod1)".
- The \`trackchanges\` class option is on, but no \added/\deleted markup was used: the diff is silent rewriting.
- Undefined citations (pre-existing): Anderson2010b, Noyola2010, Husser2013, EvansStrigariZivick2022, SmithXI, 2026ApJ..1006L...1W. Missing references flagged in \ps: Gaia DR4, Libralato 2018, Vasiliev 2019, Boyd 2011, Magorrian 2006, Merritt & Fridman 1996, Valluri & Merritt 1998 (plain-text cites at \`:956-957\`), Roman.
- History and forensic language, against paper-commit-main: "Our forensic audits and counterfactual experiments" (\`:949\`), "Auditing the surrogate confirms" (\`:1042\`), "proving" (\`:1182\`), "Removing the unregularized log(1+Δchi2/2000) warp eliminates noise-floor collapse" (\`:1269-1271\`, which is the history of the GP choice).

### 3.4 Figure → source → currency

| Figure (label) | Script (veldist/experiments/fitstat/paper_figs/) | PDF mtime | Current? |
|---|---|---|---|
| d1_coverage (fig:coverage) | d1_coverage.py | Nov 17 | STALE: DR3 Gaia + outer fields; no RVS. |
| d4_rotation_tie | d4_rotation_tie.py | Nov 17 | STALE / DROP candidate (outer fields not fitted). |
| d2_maps (fig:kinematic_maps) | d2_maps.py (edited Dec 3) | Nov 16 | STALE: not re-rendered; DR3. |
| d3_profiles (fig:sigma_los_sigma_t) | d3_profiles.py | Nov 17 | STALE: DR3; no RVS LOS profile, although text \`:307-311\` claims RVS shows it. |
| m5_ic_coverage | m5_ic_coverage.py | Nov 16 | Method figure; data-independent. OK if the AGAMA ICs are still used in production (UNVERIFIED). |
| m1_veldist_demo | m1_veldist_demo.py | Nov 16 | OK (MUSE + HST bins unchanged). |
| m4_rotation (fig:rotation_hst) | m4_rotation.py | Nov 16 | Pre-DR4, diagonal chi2, i = 44° library; caption says so. Supports the addback choice; acceptable as a method figure but old library. |
| r10_aniso (fig:aniso) | r10_aniso.py (edited Dec 8) | Nov 18 | STALE (own \ps says regenerate). |
| r1_residuals (fig:best_fit_maps) | r1_residuals.py / r1_from_hists.py | Nov 18 | STALE (prod1 model, DR3). |
| r11_maps_* (4) | r11_dataset_maps.py | Nov 18 | STALE (prod1, DR3; no RVS panel). |
| r_fits (fig:fits) | r_fits.py (edited Dec 3) | Nov 18 | STALE (own \ps). |
| r6_imbh_profile (fig:imbh_rescore) | r6_regrid_profile.py | Nov 21 | STALE: 74-model GP profile. The caption now describes multi-scenario posteriors that this PDF does not show. Candidate replacement: \`audited_linlog/audited_N184_posterior_4panel.png\` (not reviewed). |
| r2_mass_escape (fig:mass_decomposition) | r2_mass_escape.py | Nov 18 | STALE (prod1 potential, pre-Goold stars). |
| r4_orbits | r4_orbits.py | Nov 18 | STALE (prod1). |
| r7_core_rotation | r7_core_rotation.py | Nov 16 | OK (data-only MUSE). |
| r12_holdout | r12_holdout.py | Nov 19 | STALE (DR3, per-star-likelihood hold-out; text says archived). |
| r9_search (fig:search) | r9_search.py | Nov 23 | STALE (BO search on 74/98 models, not the 4-phase N=184 run). |

## 4. Conflicts with standing decisions and with simplicity

**Standing decisions**
- Paper 1 = histograms + DYNAMITE chi2, no Laplace/exact/reuse: **respected** (good).
- Intrinsic rows stay penalties: the paper keeps penalties, but \`:967-969\` argues that inner intrinsic cells must be "floored". Grid v2 (Fix 1B) replaces the 6,800 inner cells with 40 shell-sum rows. That is a change to the intrinsic-row treatment that needs a user decision. It is not the "exact equalities" that were dropped, but it is a new constraint scheme.
- DYNAMITE prod config = node gprun/prod: the paper now describes the dynamite-turbo pipeline (B-spline, ADMM, \`config_turbo_v3.yaml\` per inference_summary.json). Whether turbo is the adopted production config is a user decision. Cross-check with 03-node-dynamite.
- HST statistic must be simple: the plain histogram chi2 is simple. The added dataset-leverage, tempering and 10x-Gaia discussion, plus grid v2's "Pareto" per-dataset weights (veldist 8, LVM 8, Gaia 4, RVS 8), add arbitrary weights that would need explaining.
- MUSE no h3/h4: respected (\`:441-447\`).
- paper-commit-main ("present final results, not history"; provisional numbers must not read as settled): see section 3.3. Several unverified numbers are written as settled fact: sigma_MC 592, "calibrated", "proving", "virial wall", "HST intact".
- figure-titles-no-claims: all captions open with bold claim-style lead-ins, e.g. "\textbf{One rotation curve for all proper-motion datasets.}" (\`:260\`). This predates the window but conflicts with the rule's spirit for captions. Low priority.

**Simplicity: more complex than needed**
- Abstract (\`:62-77\`): roughly 60% engineering (B-spline, force-error factors, retries, chunking, Gram/ADMM, active GP, pocoMC, out-of-sample verification). The intro's "five ways" list (\`:133-144\`) and the conclusions list (items 2-3, closing paragraph \`:1061-1065\`) repeat it. A reader needs: data, veldist histograms, DYNAMITE chi2 with one library per Upsilon, the parameter search, how the uncertainties are set, and the results.
- Engineering detail (\`:390-407\`, \`:604-625\`, \`:627-652\`, App C/D/E \`:1147-1285\`, tab:rss, tab:counterfactuals): it can become one short appendix ("numerical implementation; verified equivalent to DYNAMITE to within library noise"). The BAPE, Kriging-Believer, Gamma-prior hyperparameter and warp detail is not needed to trust the result.
- Fast-star constraint: "256-point log-space Gauss-Legendre ... verified against 2e6-sample MC to < 3e-4" (\`:591-593\`) can be "evaluated by quadrature".
- The chaos / dataset-leverage / M/L(r) discussion (\`:946-991\`) is speculative and partly contradicted (section 3). It should become 2-3 sentences of limitations until tested.
- Outer-field rotation-tie machinery (\`:243-264\` + figure) no longer serves the fit.

**Missing (completeness)**
- Any adopted numerical result (all NNN), although posteriors exist.
- The uncertainty method is stated as "tempering with arbitrary T = 2000". The memory acceptance criterion is "calibrated uncertainties". No calibration of T against mocks or replicas is shown.
- The choice of IMBH centre drives M_IMBH by ~50% (scenario medians ~31k NW vs ~46k AvdM10). The paper frames this only as a bracket.
- The DR4 MGE derivation (DECam/JWST/DR4 floor) is not cited or described. Own \ps at \`:365-366\`.

**Untrue or overstated**
- See CONTRADICTED rows in 3.1: HST intact, sigma_MC 592, best-fit shares, calibrated GP, and retry attribution.
- q' = 0.766 presented as a measured flattest isophote when it is a fit floor.

## 5. Verdicts

| Item | Verdict | Why (one line) |
|---|---|---|
| Removal of Laplace / per-star sections | KEEP | Matches the Dec-9 decision. |
| Histogram-chi2 fitting section (\`:514-535\`) | KEEP (fix shares) | Simple, decision-compliant. Shares must come from the adopted best model. |
| DR4 PM + RVS data, outer fields as checks | KEEP | Simpler data set. Verify RVS/DR4 numbers (04-siblings). |
| Outer-field rotation tie + fig:rotation_tie (\`:243-264\`) | DROP (or one sentence) | No longer feeds the fit. |
| Tables (datasets, parameters) | KEEP, fix q' wording | Counts verified. q' is a floor. |
| Table fitstats | KEEP structure | Fill from the adopted best model. |
| Abstract / intro / conclusions engineering lists | SIMPLIFY | Lead with omega Cen science; engineering in one sentence. |
| B-spline / chunking / streaming ADMM text + App C/D, tab:rss | SIMPLIFY | One short appendix. Fix retry attribution (dither_rtol). |
| Active-GP 4-phase description + App E | SIMPLIFY | "GP surrogate + sampler, validated on N held-out models". Settle which GP. |
| Tempering T = 2000 + sigma_MC | NEEDS-TEST | 592 unsourced. T arbitrary. Calibrate or state plainly as a choice. |
| Chaos / anti-IMBH-bias thesis (abstract, \`:825-839\`, \`:946-969\`, concl. 5, tab:counterfactuals) | NEEDS-TEST (drop from abstract now) | One geometry; out-of-prior M; mechanism numbers unsourced; free posterior disagrees. |
| 10x Gaia weighting paragraph (\`:697-705\`) | DROP or rewrite | "HST intact" is false. Introduces ad-hoc weights. |
| M/L(r) / equipartition / tides paragraph (\`:980-991\`) | NEEDS-TEST | The only M/L(r) tests are worse. Others are unquantified. |
| Fast-star constraint section | KEEP, SIMPLIFY | Physically clear. Trim numerics. Gated on Goold2026 being public. |
| All 20 results/data figures | NEEDS re-render | All pre-window. Captions describe content not in the PDFs. |
| \`paper2_laplace_archive.tex\` | KEEP, fix header | Valid pointer stub. Pin to \`b8d1ed6\`, drop the "verbatim" claim. |
| research.bib additions | KEEP (check) | Needed DR4 keys. 6 pre-existing undefined keys still to fix. |
| rotating_limepy / phaseflow-limepy papers | NEEDS user review | New omega Cen IMBH/sBH papers created in the window. f_BH and distance tension with paper 1. |

## 6. Open questions for the user

1. **Is Goold2026 (arXiv 2612.17784) public?** If not, \`:100-105\`, \`:577-602\` and \`:706-711\` carry unpublished fast-star data, and nothing may be committed or pushed.
2. Is dynamite-turbo (B-spline + streaming ADMM, \`config_turbo_v3\`) now the production config for paper 1, replacing gprun/prod? If yes, how much of its engineering belongs in paper 1 at all?
3. Which N=184 surrogate is adopted (log1p, linlog or linear-basin), at which T, and is T = 2000 acceptable as "the uncertainty method"? The OOS z-std of ~0.55 says the GP is conservative.
4. Which IMBH centre is the baseline, NW Goold offset or AvdM10? It moves M_IMBH by ~50%.
5. Grid v2 (8-D with alpha-seg, Fix 1B shell rows, Pareto weights): adopt, or stay with the 7-D uniform-weight grid? Adopting changes the model section, the tables and the statistic.
6. The DR4 MGE flattest component sits on the cos 40° floor, which caps q <= 0.75. Was this the accepted resolution of the 12-04 "DR4 shape bins" decision?
7. Should the chaos/anti-IMBH-bias claim be in paper 1 at all, given the simplicity principle and the evidence above?
8. rotating_limepy and phaseflow-limepy: were these papers requested? Their omega Cen sBH fraction (7.8%) and distance (5.43 kpc) disagree with paper 1.

---
Not checked: node-side sources for the chaos-mechanism numbers, the Jeans "virial wall", the escape-speed numbers and the DR4/RVS data numbers. Also not checked: whether production dr4grid used \`grid_v2_figs/mge.ecsv\`, and the content of the rotating_limepy / phaseflow-limepy papers beyond their abstracts. Nothing was compiled or re-rendered.
