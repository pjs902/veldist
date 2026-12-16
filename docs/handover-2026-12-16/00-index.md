# Handover inventory: Gemini period (2026-12-02 → 2026-12-16)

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

