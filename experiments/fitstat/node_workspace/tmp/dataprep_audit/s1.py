
import numpy as np, glob, os, sys
from astropy.table import Table
P=sys.argv[1]
os.chdir(P)
for f in sorted(glob.glob('*aperture.dat')):
    print('==',f); print(open(f).read())
for f in sorted(glob.glob('*bins.dat')):
    L=open(f).read().split('\n'); print('==',f, L[:3])
    a=np.array(' '.join(L[1:]).split(),float) if len(L)>1 else []
    try:
        hdr=[int(x) for x in L[1].split()] if False else None
    except Exception as e: pass
for f in ['lvm_kins.ecsv','veldist_kinematics.ecsv','rvs_veldist_kinematics.ecsv','veldist_gh_kinematics.ecsv','mge.ecsv','mge_sbh_cmc5e3.ecsv']:
    t=Table.read(f, format='ascii.ecsv'); print('==',f,len(t),t.colnames[:40]); print(dict(t.meta))
    print(t[:3])
for f in sorted(glob.glob('*.npz')):
    z=np.load(f,allow_pickle=True); print('==',f)
    for k in z.files:
        v=z[k]; print('  ',k,v.dtype,v.shape, (float(np.nansum(v)) if v.dtype.kind in 'fi' and v.size<5e8 else ''))
