import sys
import numpy as np
from scipy.io import FortranFile
R='/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/stretch/roundoff2/'
def read(p):
    f=FortranFile(p,'r'); f.read_ints(np.int32); gs=f.read_ints(np.int32); [f.read_reals(float) for _ in range(3)]; D=[]; T=[]
    for _ in range(100):  # only 100 orbits integrated
        f.read_ints(np.int32); T.append(f.read_ints(np.int32)); D.append(f.read_reals(float).reshape(gs[::-1])[...,0].ravel())
    return np.array(D), np.array(T)
lib={'s1':'/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/stretch/s1/NGC5139_output/models/orblib_001_001/datfil/','gold':'/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/stretch/gold/NGC5139_output/models/orblib_007_012/datfil/'}
for fam,start in [x for x in (('orblib',7500),('orblibbox',0)) if x[0] in sys.argv[1:]]:
    r={v: read(R+f'{fam}_{v}/datfil/{fam}_qgrid.dat') for v in 'ABCD'}
    for k,p in lib.items():
        z=np.load(p+fam+'_qgrid.dat.bz2.dens.npz'); r[k]=(z['density_3D'].reshape(15000,-1)[start:start+100].astype(float), z['orbtypes'][start:start+100])
    for a,b,lab in (('A','s1','repro'),('C','gold','repro'),('A','B','1e-9 position perturbation'),('A','D','scaled copy k=1+1e-6'),('A','C','scaled copy k=0.931 (gold)')):
        d=np.abs(r[a][0]-r[b][0]).sum(1)/np.maximum(r[b][0].sum(1),1e-30)
        print(f'{fam:9s} {a} vs {b:4s} {lab:28s} L1 median {np.median(d):.5f} p90 {np.quantile(d,.9):.5f} max {d.max():.5f} exact0 {(d==0).sum():3d} types changed {(r[a][1]!=r[b][1]).any(1).sum()}')
