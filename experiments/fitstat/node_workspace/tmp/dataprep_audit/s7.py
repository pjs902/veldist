
import numpy as np
from astropy.table import Table
a=Table.read('/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid/input/NGC5139_dr4grid_xeast/veldist_kinematics.ecsv',format='ascii.ecsv'); b=Table.read('/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid/input/NGC5139_dr4grid_xeast/veldist_kinematics_v4.ecsv',format='ascii.ecsv')
print('cols equal',a.colnames==b.colnames)
for c in a.colnames:
    x,y=np.asarray(a[c]),np.asarray(b[c])
    if x.dtype.kind in 'fi' and not np.array_equal(x,y): print(' differs',c,np.abs(x-y).max())
print('meta diff keys',[k for k in set(a.meta)|set(b.meta) if a.meta.get(k)!=b.meta.get(k)])
t=Table.read('/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid/input/NGC5139_dr4grid_xeast/lvm_kins.ecsv',format='ascii.ecsv'); r=np.hypot(t['x'],t['y']); print('LVM bins centre r>=362:',(r>=362).sum(),'of',len(t), '; r<362:',(r<362).sum())
k=Table.read('/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid/input/NGC5139_dr4grid_xeast/rvs_veldist_kinematics.ecsv',format='ascii.ecsv'); rr=np.hypot(k['xbin'],k['ybin']); print('RVS stars total',int(k['bin_flux'].sum()),'; in bins with centre r<916:',int(k['bin_flux'][rr<916].sum()), 'bins',(rr<916).sum())
