import sys, numpy as np
sys.path.insert(0, "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/inv/mge/numdens_mge/scripts")
import deproj3d as D3
from astropy.table import Table
files = {"Fiducial": "/nope/numdens/mge", }
T = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/inv/mge/numdens_mge"
import os
M = {"DR4 (adopted, unfloored)": D3.Mge3D(T + "/products/mge_direct_refit.ecsv")}
t = Table.read(T + "/products/mge_direct_refit.ecsv", format="ascii.ecsv")
L = 2 * np.pi * t["I"] * t["sigma"] ** 2 * t["q"]; L = np.array(L)
print("light fractions by sigma:")
for s in (1.0, 2.0, 3.0, 5.0, 30.0): print("  sigma<%g: %.3e" % (s, L[np.array(t["sigma"]) < s].sum() / L.sum()))
for j in np.argsort(t["sigma"])[:8]: print("  sigma %.3f I %.3e Lfrac %.3e" % (t["sigma"][j], t["I"][j], L[j] / L.sum()))
for name, m in M.items():
    for r in (0.03, 0.1, 0.3, 1.0):
        e = 1e-3
        a, b = float(m.rho(r * (1 - e), 0)), float(m.rho(r * (1 + e), 0))
        print(name, "r=%.2f pc rho=%.4e slope=%.3f" % (r, float(m.rho(r, 0)), np.log(b / a) / np.log((1 + e) / (1 - e))))
