import numpy as np, pandas as pd
from astropy.table import Table
# RVS stars per LVM bin (pack frame: x-East, y-North, sky-aligned pixel grid)
d=pd.read_csv('/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/tmp/dataprep_audit/rvs_in.csv'); d=d[d['keep'].astype(str)=='True']
ra0,de0=201.696833,-47.479569
a_,dd,a0,d0=map(np.radians,(d.RAdeg.values,d.DEdeg.values,ra0,de0))
xE=np.cos(dd)*np.sin(a_-a0)*206264.806; yN=(np.sin(dd)*np.cos(d0)-np.cos(dd)*np.sin(d0)*np.cos(a_-a0))*206264.806
L=[l.split() for l in open('/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid/input/NGC5139_dr4grid_xeast/lvm_aperture.dat').read().strip().split('\n')[1:]]
x0,y0,wx,wy,nx,ny=float(L[0][0]),float(L[0][1]),float(L[1][0]),float(L[1][1]),int(L[3][0]),int(L[3][1])
B=open('/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid/input/NGC5139_dr4grid_xeast/lvm_bins.dat').read().split(); b=np.array(B[2:2+int(B[1])],int)
ix=np.floor((xE-x0)/(wx/nx)).astype(int); iy=np.floor((yN-y0)/(wy/ny)).astype(int); ok=(ix>=0)&(ix<nx)&(iy>=0)&(iy<ny)
lb=np.zeros(len(xE),int); lb[ok]=b[iy[ok]*nx+ix[ok]]
cnt=np.bincount(lb,minlength=108)[1:]
k=Table.read('/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid/input/NGC5139_dr4grid_xeast/lvm_kins.ecsv',format='ascii.ecsv'); N=np.array(k['Nstars'])
print('RVS keep stars inside active LVM pixels:',(lb>0).sum(),'of',len(d))
print('LVM bins with >=1 RVS star:',(cnt>0).sum(),'of',len(N),'; median RVS count / Nstars over those: %.2f'%np.median(cnt[cnt>0]/N[cnt>0]))
print('Nstars vs RVS count (first 15):',list(zip(N[:15].astype(int),cnt[:15])))
print('corr(Nstars, RVS count) %.2f'%np.corrcoef(N,cnt)[0,1])
