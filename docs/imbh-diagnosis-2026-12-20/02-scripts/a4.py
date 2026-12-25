
import numpy as np
from astropy.table import Table
W='/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/addback_ell'
t=Table.read(W+'/data/astrometry.fits',memmap=True); hq=np.load(W+'/data/hst_hq_mask.npy')
print(t.colnames)
RA0,DE0=201.696833,-47.479569
ra=np.radians(np.asarray(t['RA'],float)); de=np.radians(np.asarray(t['DEC'],float)); r0,d0=np.radians(RA0),np.radians(DE0)
x=-np.cos(de)*np.sin(ra-r0)*206264.806; y=(np.sin(de)*np.cos(d0)-np.cos(de)*np.sin(d0)*np.cos(ra-r0))*206264.806
R=np.hypot(x,y); k=0.2066*5.494*4.74047/0.2066  # km/s per mas/yr = 4.74047*D[kpc]
k=4.74047*5.494
pmx=np.asarray(t['pmra_corrected'],float); pmy=np.asarray(t['pmdec_corrected'],float)
ok=np.isfinite(pmx)&np.isfinite(pmy)

hqf=np.asarray(t['hst_pm_hq_flag']).astype(bool)
e=np.hypot(np.asarray(t['pmra_corrected_err'],float),np.asarray(t['pmdec_corrected_err'],float))*k/np.sqrt(2)
m=(R<10)&ok; mx=np.median(pmx[m&hq]); my=np.median(pmy[m&hq]); sp=np.hypot(pmx-mx,pmy-my)*k
for lab,sel in [('slow<40',m&(sp<40)),('fast>60',m&(sp>60)),('fast>60 & err<3',m&(sp>60)&(e<3)),('fast>60 & err<3 & hst_pm_hq_flag',m&(sp>60)&(e<3)&hqf)]:
    print(lab,'n',sel.sum(),'hst_pm_hq_flag frac',round(hqf[sel].mean(),3),'hq(mask) frac',round(hq[sel].mean(),3),'median err km/s',round(float(np.median(e[sel])),2))
sel=m&(sp>60)&(e<3)&hqf&~hq
print('fast, good err, hst_pm_hq but NOT in hq mask:',sel.sum(),'speeds',np.sort(sp[sel]).round(0)[:40])
