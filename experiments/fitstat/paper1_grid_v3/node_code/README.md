Mirror of the Grid v4 exact-LL solver code from the node (/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid_v4_exact); the node copy is what runs.

2026-12-20 certification fix: the old `kkt_gap_m2lnL` (Frank-Wolfe box bound) inherited O(10-100) jitter from the stiff total-mass penalty and `converged` ignored it. Now `shell_kkt_gap` is the exact Lagrange dual over all chi2_mass rows (`gap_definition = lagrange_dual_v3`), `converged` means gap <= gap_tol, and `run_one_orblib.py` gains `--max-sqp-iter --gap-tol --warm-from-exact --force-solve`.
