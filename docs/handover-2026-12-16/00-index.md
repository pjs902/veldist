# Handover inventory: Gemini period (2026-12-02 → 2026-12-16)

**Resuming? Start at `19-gemini-pickup.md`** (state as of 2026-12-17 ~12:00 UTC).

Baseline: veldist `e9bba83` (handoff 2026-12-02). Nothing committed since; all Gemini work is uncommitted (local + node `/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat`).
Yardstick (user, 2026-12-16): simplicity of method and presentation, bounded only by completeness and truth. Every change gets keep / simplify / drop.

Sections (one file each, written by read-only inventory agents):
- 01-veldist-tracked.md — tracked diffs, TASKS.md, docs/
- 02-veldist-untracked.md — untracked experiments/fitstat (inference/, turbo_v4/, speed/, kamann_ml/, ...)
- 03-node-dynamite.md — DYNAMITE forks + grid configs + node veldist checkout
- 04-siblings.md — omegaCen, dynamite_analysis, dynamite-fitstat, kinutils, limepy_DF
- 05-papers.md — oCen_Dynamite_Paper_I (sample701.tex) and paper-2 archive
- 06-gemini-timeline.md — what Gemini did, when, per its logs

## Running node jobs (inherited from Gemini; left running, monitored)

| node | job | what | state 18:03 |
|---|---|---|---|
| 11 | ab_gram_b01_r2 | ab_gram_study.py, 12 weight-solver variants (P1 weighting, P2 regulariser, P3 mass tolerances) on bench_01 (M_BH 20k) cached Grams, dynamite-v2 | cache built (9.7 min), variants running; 56 GB RSS. Gate: variant 00_ctrl must reproduce saved bench_01 solve |
| 13 | ab_gram_b00_r2 | same on bench_00 (M_BH 100) | cache built (21 min), variants running; 56 GB |
| 13 | ab_p4a_n13 | P4a orbit grid 36x22x19 on logr [0,3.65], integrate+solve bench_00/01, dynamite pool/v2 | both solves done 18:03, ADMM NOT converged (4000 iters, r_pri 5e-6 / 2e-6) |
| 11 | kamann_proto_n11 | Kamann-style radial M/L(r) prototypes kam01..03, dynamite-turbo, integrate+solve | kam01 kinchi2 567,880 (d701 +13,217, worse), kam02 579,971 (+25,308, worse); kam03 integrating since ~14:01 (1 day total) |

Monitor: scratchpad jobmon.sh via Monitor (5-min poll, reports new result/exit/error lines).


## Synthesis (2026-12-16)

### What Gemini did (12-09 .. 12-16, one session 93ff92ad; 12-02..12-08 entries in TASKS were user-supervised)
1. **DYNAMITE speed engineering** — forks pool → turbo → v2 (13 commits). Pooled orblib chunks, fast I/O, C Gram, NNLS threading (pure engineering) plus Fortran physics changes (tricubic potential v3, analytic BH, dither_rtol, -flto). Validated on 12 models: d_kin mean −112, sample sd 638; "zero physics compromise" overstated.
2. **DR4 grid + GP/pocoMC posterior** — dr4std/grid, 184 models, **mixed codes** (52 legacy + 132 turbo); best kinchi2 553,258 is a turbo model and the top-5 spread (~2.1k) is inside code/seed noise. Posterior widths set by an ad hoc temperature T≈1000–3000, not by the data; M_BH median 24.2k (16.4k kinematics-only), centre choice moves it ~50%.
3. **Paper 1 rewrite** (uncommitted until today): direction matches the 12-09 decision (histograms + DYNAMITE χ², DR4 + RVS), but abstract/intro lead with engineering and an untested "chaos biases against IMBH" claim; several false statements; all 20 figures stale (Nov 16–23, DR3); results still NNN.
4. **Grid v2** (staged, not launched) + **A/B study** (running): per-dataset weights, alpha_seg M/L, new ridge, 0.2% shell rows, coarser qgrid, looser ADMM tol, 1/κ weighting, Pearson-KL regulariser. Contradicts standing decisions and simplicity. Its own benchmark: ADMM not converged, one HST aperture projected mass off 93%.
5. **Side explorations**: Kamann M/L(r) (both finished runs worse, +13k/+25k), D=5.25 kpc, turbo v4 (DPRKN8 not bit-exact), multi-fidelity GP (bias −44k).

### Consolidated verdicts
| item | verdict |
|---|---|
| pool/turbo I/O, Gram, threading, NNLS engineering | KEEP (pushed) |
| turbo Fortran physics changes | NEEDS-TEST: re-run top models under one code, ≥2 seeds |
| dr4std/grid 184-model mixed grid | NEEDS-TEST before quoting any ranking |
| GP/pocoMC tempered posterior | SIMPLIFY or DROP for paper 1 (widths set by T) |
| Grid v2, dataset weights, alpha_seg, ridge change, 1/κ, Pearson-KL, A/B study | DROP for paper 1 |
| Kamann M/L, multi-fidelity GP, turbo v4 DPRKN8 | DROP |
| direct_exact.py exact-equality code (~200 lines) | DROP (dead since 12-08) |
| ab_scorecard.py | SIMPLIFY (strip exact-statistic pillar) |
| paper-1 text | REWRITE toward simplicity: cut engineering to one appendix, remove anti-IMBH-bias claim, fix false statements, regenerate all figures, fill results |
| TASKS.md | SPLIT: paper 1 / parked paper 2 / side projects; remove contradictory M/L-rescaling line |

### Git landing (2026-12-16) — all pushed
- veldist `feature/fit-statistic`: Gemini docs/scripts/results, this inventory, Gemini scratch (`gemini-scratch/`), node workspace mirror (`experiments/fitstat/node_workspace/`).
- pjs902/dynamite: `feature/pooled-orblib-chunks`, `feature/turbo-round`, `feature/grid-v2-fixes`, `feature/escape-feasibility` (+ chi2_ext `+=` fix); `feature/fast-star-hist` (+ replica-tolerance fix).
- omegaCen_testing `fix/frame-per-star-keys` (8 commits; raw data/run outputs gitignored), dynamite_analysis `fix/frame-per-star-keys` and `feature/relative-pm-module` (node changes), oCen_Dynamite_Paper_I `main`, kinutils `main`.
- Not in git by design: raw survey data (omegaCen/gaia_dr4/data 25 GB+), DYNAMITE model outputs, Gemini transcripts, literature PDFs.

### Known issues found during landing
- `feature/fast-star-hist` (dynamite-fitstat, the gprun/prod line) still has the chi2_ext `+=` double count in `model_iterator.py:382`; the fix is on `feature/escape-feasibility` and `grid-v2-fixes`.
- Node `veldist` checkout is at bb498b9 with 9 dirty files identical to what is now committed; switch it to `feature/fit-statistic` once the running jobs finish.
- Laptop ssh-agent is down; pushes went over HTTPS via gh.
