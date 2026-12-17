import sys, glob, re, numpy as np
sys.path.insert(0, "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/audit_turbo/orbit_potential"); import analyse_t1 as a
D=a.D
def sgn(run,fam):
    v=[float(l.split()[3]) for l in open(f"{run}/datfil/{fam}.log",errors="replace") if l.startswith(" AUDIT_E")]
    v=np.array(v); return v.mean(), np.median(v), (v>0).mean()
print("tag  legacy(mean,med,frac>0)  turbo(...)  | qgrid mean radial index L-T (mean over bundles, sem)  T0-T1 phase")
for r in sorted(glob.glob(f"{D}/legacy_s0.0_*")):
    tag=r.split("legacy_s0.0_")[1]; fam=tag.split("_E")[0]
    L=a.qgrid_light(f"{r}/datfil/{fam}_qgrid.dat",20); T=a.qgrid_light(f"{D}/turbo_s0.0_{tag}/datfil/{fam}_qgrid.dat",20); T1=a.qgrid_light(f"{D}/turbo_s0.5_{tag}/datfil/{fam}_qgrid.dat",20)
    nr=40; ir=np.arange(L.shape[1])//(L.shape[1]//nr)
    mr=lambda X:(X*ir).sum(1)/X.sum(1)
    d=mr(L)-mr(T); dp=mr(T)-mr(T1)
    ls=sgn(r,fam); ts=sgn(f"{D}/turbo_s0.0_{tag}",fam)
    print(f"{tag:14s} L {ls[0]:+.1e} {ls[1]:+.1e} {ls[2]:.2f}  T {ts[0]:+.1e} {ts[1]:+.1e} {ts[2]:.2f} | dR {d.mean():+.3f}+-{d.std()/np.sqrt(20):.3f}  phase {dp.mean():+.4f}")
