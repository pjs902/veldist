# dr4mge: DR4 Gaia kinematics + DR4 MGE (gold single model), prepared 2026-12-04, NOT launched

Input pack input/NGC5139_perstar_dr4mge_xeast/ = cp -p of dr4prod/input/NGC5139_perstar_dr4_xeast/ with ONLY mge.ecsv replaced
(md5 diff checked): mge.ecsv = numdens/mge/products/mge_direct_refit.ecsv as installed 2026-12-04 (DR4 Refit, md5 274c6797cc85efa6c409338fc055da81;
was a86f1db8ae1923d6099400f0e4d72a24, archived at numdens/mge/data/previous/pre_dr4/). Fit: DR4 Gaia inputs tied to VB21, D53-inflated DR4 shape
errors (x2.518), Geyer+83 fitted, S8 K marginalised, 40 deg floor (docs/DR4_GAIA_INPUTS.md). 14 Gaussians; flattest q_obs 0.766 (was 0.8395).
The sBH MGE (mge_sbh_cmc5e3.ecsv) and the dark-remnant tables are unchanged (they do not depend on the stellar MGE).

config.yaml = dr4prod/config.yaml with io dirs, and q: range 0.20-0.75 (theta 40.8-76.4 deg on this MGE; was 0.40-0.83), value 0.4084044281358937
= the gprun best model's viewing angles (theta 44.58, psi 90.19, phi 72.60 deg; p 0.99665, u 0.99970 unchanged) re-expressed for qobs 0.766
(TriaxialVisibleComponent.triax_pqu2tpp, bisection in q). Other parameters as dr4prod (gprun best: m-bh 1e4, ml 2.9258, sBH mscale/rscale).
Total MGE light +3.7% vs the old Refit (+0.5-1.6% inside 120'', +7.6% at 1000''), so ml should move down by a few per cent.

Launch (main session only, after the precheck): ../jobs/dr4mge_gold.sh (same contract as dr4prod_gold.sh).
