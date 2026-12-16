import numpy as np
from astropy.table import Table
W='/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/'
for p in ('gprun/NGC5139_output/all_models.ecsv','regrid/NGC5139_output/all_models.ecsv'):
    t=Table.read(W+p); names=[c for c in t.colnames if c not in ('which_iter','directory','all_done','orblib_done','weights_done','chi2','kinchi2','kinmapchi2','time_modified','chi2_ext_added') and np.issubdtype(t[c].dtype, np.floating)]
    X=np.array([[float(r[c]) for c in names] for r in t])
    bad=0
    for i,x in enumerate(X):
        hit=[j for j,y in enumerate(X) if np.allclose(x,y,rtol=1e-12,atol=0.0)]
        old=[j for j,y in enumerate(X) if np.allclose(x,y)]
        if hit[0]!=i or (len(old)>1): bad+=1; print(p,'row',i,'new first hit',hit[:3],'old hits',old[:3])
    print(p, len(t),'rows; params',names,'; mismatches',bad)
