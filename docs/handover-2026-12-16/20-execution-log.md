# 20 — Execution log: tracks 1–4 (started 2026-12-17 ~12:50 UTC)

User approval (2026-12-17 08:49 local): proceed with all tracks as recommended; compare LVM and RVS closely and drop LVM
if RVS is strictly better; principled fixes only; make DPRKN8 work, validate it carefully, show correctness and speed
plots; Grid v3 target ~250 models. Recommended defaults adopted: D = 5.494 kpc, Gaia r > 300″, `blended == 0`, per-dataset
LOS v_sys fit with perspective correction, canonical MGE pinned, Grid v3 7-D unless the Option-B A/B shows a clear win,
log10 M_BH floor 2.0.

## Corrections to the 2026-12-17 scan (found during recon)
- The dynamite branches turbo-round, turbo-fixes, production-v3 and production-v3-kl **are** pushed to pjs902/dynamite
  (`git ls-remote`). The scan's "not tracked on origin" was wrong.
- The `escape_feasibility` block in `grid_v3/config_draft.yaml` does **not** impose a hard cut under production code:
  only `feature/escape-feasibility` (d8cd10d) implements it in `BayesOptGenerator`; production-v3-kl never reads the key.
  It is dead config and will be removed, not "fixed".

## Report files
- 21 — regulariser audit, Gaia diagonal-vs-exact diagnosis, σ_mc under KL
- 22 — production code consolidation (dynamite feature/production, escape term, small fixes, A7 mirror)
- 23 — LVM vs RVS comparison and data pack v2
- 24 — elliptical DR4 HST add-back results
- 25 — DPRKN8 integrator validation (correctness and speed plots)
- 26 — Option-B A/B and Grid v3 design

## Node actions (UTC)
- 12:48 killed `t3_best_leg4242` (node 12, PIDs 3031157/2997560/2997547; exit 143). Reason: Grid v3 is single-code, so the
  52 legacy rows are not reused; legacy→turbo already bounded (−112 ± 638, best legacy rank 70).
- 12:55 six track agents started (regulariser/Gaia/σ_mc; production code; LVM-vs-RVS + pack v2; elliptical add-back;
  DPRKN8; Option-B + Grid v3 design). Agents prepare and read; the main session runs every node launch/kill after the
  astronodes precheck.
- `audreg_cf01` (node 11) and `audreg_701` (node 12) left running as cross-checks until the certified-solver rerun
  reproduces their three finished variants.
