
import numpy as np
from astropy.table import Table
t=Table.read('/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/tmp/dataprep_audit/lvm_combined.fits')
ra0,de0=201.696833,-47.479569
a,d,a0,d0=map(np.radians,(np.asarray(t['RA'],float),np.asarray(t['DEC'],float),ra0,de0))
xW=-np.cos(d)*np.sin(a-a0)*206264.806; yN=(np.sin(d)*np.cos(d0)-np.cos(d)*np.sin(d0)*np.cos(a-a0))*206264.806
print('LVM table dx-xW(AvdM10): median %.3f p1 %.3f p99 %.3f ; dy-yN median %.3f p1 %.3f p99 %.3f'%(np.median(t['dx']-xW),np.percentile(t['dx']-xW,1),np.percentile(t['dx']-xW,99),np.median(t['dy']-yN),np.percentile(t['dy']-yN,1),np.percentile(t['dy']-yN,99)))
