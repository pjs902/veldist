
import pandas as pd, numpy as np
from astropy.table import Table
pd.set_option('display.width',250); pd.set_option('display.max_columns',40); pd.set_option('display.max_rows',300)
D='/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4mge/input/NGC5139_perstar_dr4mge_xeast'; D2='/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std'

import re
for f in [D+'/veldist_kinematics.ecsv', D+'/veldist_gh_kinematics.ecsv', D+'/../../NGC5139_perstar_dr4mge_xeast/lvm_kins.ecsv']:
    try:
        t=Table.read(f); print('=====',f,len(t)); print([c for c in t.colnames if not c.startswith(('losvd','dlosvd'))])
        print({k:v for k,v in t.meta.items() if k in ('dv','nbins','nvbins','vcent','PSF')} if False else list(t.meta.keys()))
        for k in ('dv','nbins','nvbins'): print(k,t.meta.get(k))
        vc=t.meta.get('vcent'); print('vcent',None if vc is None else (vc[0],vc[-1],len(vc)))
        print(t[[c for c in t.colnames if not c.startswith(('losvd','dlosvd'))]][:4])
    except Exception as e: print(f,'ERR',e)
t=Table.read(D2+'/lvm_kins.ecsv'); print('LVM',len(t),t.colnames,t.meta.keys()); print(t[:5])
import glob
print(open(D2+'/lvm_aperture.dat').read()); print(open(D2+'/lvm_bins.dat').read()[:200])
