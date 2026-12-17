
import numpy as np
from astropy.io import fits
from astropy.table import Table
t=Table.read('/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/tmp/dataprep_audit/lvm_combined.fits'); print(t.colnames); print(repr(t.meta)[:1500])
h=fits.open('/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/tmp/dataprep_audit/lvm_combined.fits'); print(repr(h[1].header)[:3000])
for c in t.colnames:
    try: a=np.asarray(t[c],float); print(c, np.nanpercentile(a,[0,50,100]).round(3))
    except Exception: print(c, t[c][:3])
ra0,de0=201.696833,-47.479569
a,d,a0,d0=map(np.radians,(np.asarray(t['RA'],float),np.asarray(t['DEC'],float),ra0,de0))
xE=np.cos(d)*np.sin(a-a0)*206264.806; yN=(np.sin(d)*np.cos(d0)-np.cos(d)*np.sin(d0)*np.cos(a-a0))*206264.806
K=4.740470*5.494; pred=K*(-3.2490*xE-6.7217*yN)/206264.806
if 'vlos' in t.colnames and 'vlos_corr' in t.colnames:
    diff=np.asarray(t['vlos'],float)-np.asarray(t['vlos_corr'],float)
    for inst in np.unique(np.char.strip(t['Inst'].astype(str))):
        m=np.char.strip(t['Inst'].astype(str))==inst
        A=np.column_stack([np.ones(m.sum()),pred[m]]); c=np.linalg.lstsq(A,diff[m],rcond=None)[0]
        print(inst,'n',m.sum(),'vlos-vlos_corr: fit const %.3f + slope %.3f * pred; rms resid %.4f; pred range %.2f..%.2f'%(c[0],c[1],np.std(diff[m]-A@c),pred[m].min(),pred[m].max()))
