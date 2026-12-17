
import numpy as np
from astropy.table import Table
for f in ['veldist_kinematics.ecsv','rvs_veldist_kinematics.ecsv']:
    t=Table.read('/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid/input/NGC5139_dr4grid_xeast/'+f,format='ascii.ecsv'); n=t.meta['nvbins']
    L=np.array([t[f'losvd_{j}'] for j in range(n)]).T; dL=np.array([t[f'dlosvd_{j}'] for j in range(n)]).T
    s=L.sum(1,keepdims=True); d=((L/s-L)/dL)**2
    print(f,'deficit 1-sum: median %.4f max %.4f ; chi2(raw vs renormalised) total %.1f over %d cells; per bin median %.2f max %.2f'%(np.median(1-s),np.max(1-s),d.sum(),L.size,np.median(d.sum(1)),d.sum(1).max()))
