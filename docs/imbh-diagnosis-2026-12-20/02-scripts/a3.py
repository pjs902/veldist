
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
for Rm in [3,6,10,20]:
    m=(R<Rm)&ok
    mx=np.median(pmx[m&hq]); my=np.median(pmy[m&hq])
    sp=np.hypot(pmx-mx,pmy-my)*k
    for vcut in [60,80]:
        a=m&(sp>vcut); print(f'R<{Rm}" all={m.sum()} hq={(m&hq).sum()} | speed>{vcut}: all {a.sum()} hq {(a&hq).sum()}')
