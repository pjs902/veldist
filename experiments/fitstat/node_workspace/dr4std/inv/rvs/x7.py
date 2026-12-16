
import pandas as pd, numpy as np
from astropy.table import Table
pd.set_option('display.width',250); pd.set_option('display.max_columns',40); pd.set_option('display.max_rows',300)
D='/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4mge/input/NGC5139_perstar_dr4mge_xeast'; D2='/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std'

for f in ['ad_muse.ecsv',D+'/veldist_kinematics.ecsv','rvs_veldist_kinematics.ecsv']:
    t=Table.read(f); vc=t.meta['vcent']; print(f,len(t),'dv',t.meta['dv'],'nvbins',t.meta['nvbins'],'vc',vc[0],vc[-1],'PSF',t.meta['PSF'])
t=Table.read('ad_lvm.ecsv'); print('LVM',len(t),t.colnames); print(t[:6]); print(t.meta)
for f in ['ad_lvm_ap.dat','ad_muse_ap.dat']: print(f,open(f).read())
print(open(D+'/veldist_aperture.dat').read())
