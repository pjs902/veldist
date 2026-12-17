
import numpy as np, pandas as pd
from astropy.table import Table
# (1) sigma check with -h^2/12 for true cell masses
z=np.load('/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid/input/NGC5139_dr4grid_xeast/hst_veldist_pm_2dhist.npz'); H=z['PM_2dhist']; K=H.shape[1]; W=2*float(z['vxrange']); h=W/K
c=-W/2+h*(np.arange(K)+0.5); Hn=H/H.sum((1,2),keepdims=True)
m1=(Hn.sum(2)*c).sum(1); m2=(Hn.sum(1)*c).sum(1)
v1=(Hn.sum(2)*c**2).sum(1)-m1**2-h**2/12; v2=(Hn.sum(1)*c**2).sum(1)-m2**2-h**2/12
t=Table.read('/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/tmp/dataprep_audit/hst_bin_summary_xwest.ecsv'); r1=np.sqrt(v1)/np.array(t['sigma1']); r2=np.sqrt(v2)/np.array(t['sigma2'])
print('HST sigma(pack, true-cell-mass Sheppard -h2/12)/sigma(posterior): pm1 median %.4f [p16 %.4f p84 %.4f]  pm2 median %.4f [%.4f %.4f]'%(np.median(r1),*np.percentile(r1,[16,84]),np.median(r2),*np.percentile(r2,[16,84])))
rr=np.hypot(t['xbin'],t['ybin'])
for a,b in [(0,30),(30,100),(100,200),(200,400)]:
    m=(rr>=a)&(rr<b); print('  R %d-%d ratio pm1 %.4f pm2 %.4f'%(a,b,np.median(r1[m]),np.median(r2[m])))
# (4) RVS stars per LVM bin (pack frame: x-East, y-North, sky-aligned pixel grid)
d=pd.read_parquet('/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/tmp/dataprep_audit/rvs_input.parquet'); d=d[d['keep']]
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
