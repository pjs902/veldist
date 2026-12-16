import sys, numpy as np
sys.path.insert(0, "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/inv/mge/numdens_mge/scripts")
sys.argv = ["x"]
import run_direct as RD, deproj3d as D3
z = np.load("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/inv/mge/numdens_mge/products/dr4_floor2/fit_dr4_floor2.npz"); comp = z["comp"]
RD.export(comp, "dr4_floor2", "mge_dr4_floor2", "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/inv/mge/numdens_mge/products/dr4_floor2/fit_dr4_floor2.npz", "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/inv/mge/numdens_mge/products/dr4_floor2")
m = D3.Mge3D("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/inv/mge/numdens_mge/products/dr4_floor2/mge_dr4_floor2.ecsv"); L = comp[0]
print("min sigma", comp[1].min(), "Lfrac sigma<2.0001:", L[comp[1] < 2.0001].sum()/L.sum())
for r in (0.03, 0.1, 0.3, 1.0):
    e = 1e-3; a, b = float(m.rho(r*(1-e), 0)), float(m.rho(r*(1+e), 0))
    print("r=%.2f pc rho=%.4e slope=%.3f" % (r, float(m.rho(r, 0)), np.log(b/a)/np.log((1+e)/(1-e))))
