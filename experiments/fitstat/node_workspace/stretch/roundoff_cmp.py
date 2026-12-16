import numpy as np, sys
from scipy.io import FortranFile
R='/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/stretch/roundoff/'
def read(p):
    f=FortranFile(p,'r'); norb,_,_,_,nd=f.read_ints(np.int32); gs=f.read_ints(np.int32)
    [f.read_reals(float) for _ in range(3)]; D=[];T=[]
    for _ in range(100):  # only orbits 7501-7600 were integrated; the header norb is the full library
        f.read_ints(np.int32); T.append(f.read_ints(np.int32)); q=f.read_reals(float).reshape(gs[::-1]); D.append(q[...,0].ravel())
    return np.array(D), np.array(T)
def l1(a,b): return np.abs(a-b).sum(1)/np.maximum(b.sum(1),1e-30)
r={v: read(R+v+'/datfil/orblibbox_qgrid.dat') for v in 'ABC'}
s1=np.load('/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/stretch/s1/NGC5139_output/models/orblib_001_001/datfil/orblibbox_qgrid.dat.bz2.dens.npz'); g=np.load('/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/stretch/gold/NGC5139_output/models/orblib_007_012/datfil/orblibbox_qgrid.dat.bz2.dens.npz')
lib={'s1':(s1['density_3D'].reshape(15000,-1)[7500:7600].astype(float), s1['orbtypes'][7500:7600]), 'gold':(g['density_3D'].reshape(15000,-1)[7500:7600].astype(float), g['orbtypes'][7500:7600])}
n=len(r['A'][0]); print('norb', n)
for name,(x,y) in {'A vs s1lib':(r['A'],lib['s1']),'C vs goldlib':(r['C'],lib['gold']),'A vs C (scaled copy, one binary)':(r['A'],r['C']),'A vs B (1e-9 perturb)':(r['A'],r['B']),'s1lib vs goldlib':(lib['s1'],lib['gold'])}.items():
    d=l1(x[0][:n],y[0][:n]); print(f'{name:34s} L1 median {np.median(d):.5f} p90 {np.quantile(d,.9):.4f} max {d.max():.4f} exact0 {(d==0).sum()} types changed {(x[1][:n]!=y[1][:n]).any(1).sum()}')
