import math
D = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/audit_turbo/orbit_potential"
for code in ("legacy", "turbo"):
    lines = open(f"{D}/t2/{code}/probe.out").read().splitlines()
    rows = [l.split() for l in lines if l.startswith("FORCE")]
    path = [l.split() for l in lines if l.startswith("PATH")]

    def mx(lo, hi, col, cls=None):
        v = [float(r[col]) for r in rows if lo <= float(r[1]) < hi and (cls is None or int(r[2]) == cls)]
        return max(v) if v else math.nan

    print(f"== {code}")
    for lo, hi in ((1e-4, 3.16e-3), (3.16e-3, 0.1), (0.1, 5.0), (5.0, 100.0), (100.0, 1e4)):
        print(f"  r in [{lo:g},{hi:g}) arcsec: max err_tot {mx(lo,hi,4):.2e}  max err_star {mx(lo,hi,6):.2e}"
              f"  mean err_star(generic) {mx(lo,hi,7,0):.2e}  planes err_star z~0 {mx(lo,hi,6,1):.2e} y~0 {mx(lo,hi,6,2):.2e}")
    for lo, hi in ((1e-4, 0.1), (0.1, 5.0), (5.0, 1e4)):
        pi = [float(p[3]) for p in path if lo <= float(p[1]) < hi]
        pe = [float(p[4]) for p in path if lo <= float(p[1]) < hi]
        print(f"  path work error r_lo in [{lo:g},{hi:g}): ip {max(pi):.2e}  exact(quadrature check) {max(pe):.2e}")
