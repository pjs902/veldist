
import numpy as np, glob, os, shutil, re
from astropy.table import Table
G='/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std'
src=glob.glob(G+'/smokeB/input/NGC5139_dr4std_xeast')[0]
dst=G+'/grid/input/NGC5139_dr4grid_xeast'
assert not os.path.exists(dst), dst
shutil.copytree(src, dst)
shutil.copy(G+'/inv/mge/numdens_mge/products/dr4_floor2/mge_dr4_floor2.ecsv', dst+'/mge.ecsv')
# RVS: keep bins with centre R >= 360"
t=Table.read(dst+'/rvs_veldist_kinematics.ecsv', format='ascii.ecsv')
R=np.hypot(t['xbin'],t['ybin'])
print('RVS bins R(arcmin):', np.round(np.sort(R)/60,2))
keep=R>=360.
old=np.array(t['binID_dynamite']); assert (old==np.arange(1,len(t)+1)).all()
newid=np.zeros(len(t)+1,int); newid[old[keep]]=np.arange(1,keep.sum()+1)
lines=open(dst+'/rvs_veldist_bins.dat').read().split('\n')
hdr=lines[:2]; vals=np.array(' '.join(lines[2:]).split(),int)
assert len(vals)==int(hdr[1])
nv=newid[vals]
cnt_old=np.bincount(vals,minlength=len(t)+1); cnt_new=np.bincount(nv,minlength=keep.sum()+1)
assert (cnt_new[1:]==cnt_old[old[keep]]).all()
assert set(np.unique(nv))==set(range(0,keep.sum()+1))
body=['\t'+'\t'.join(map(str,nv[i:i+10])) for i in range(0,len(nv),10)]
os.rename(dst+'/rvs_veldist_bins.dat', dst+'/rvs_veldist_bins_all24.dat.bak')
os.rename(dst+'/rvs_veldist_kinematics.ecsv', dst+'/rvs_veldist_kinematics_all24.ecsv.bak')
open(dst+'/rvs_veldist_bins.dat','w').write('\n'.join(hdr+body)+'\n')
k=t[keep]; k['binID_dynamite']=np.arange(1,keep.sum()+1); k['binID_BayesLOSVD']=np.arange(keep.sum())
k.meta=t.meta; k.meta['nbins']=int(keep.sum())  # BayesLOSVD reader sizes arrays from meta nbins
k.write(dst+'/rvs_veldist_kinematics.ecsv', format='ascii.ecsv', overwrite=True)
print('kept',keep.sum(),'of',len(t),'; dropped R(arcmin)',np.round(np.sort(R[~keep])/60,2))
print('stars kept/total', k['bin_flux'].sum(), t['bin_flux'].sum())
