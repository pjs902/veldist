import numpy as np, os, sys
from astropy.table import Table
O='/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid/NGC5139_output/'
cur=Table.read(O+'all_models.ecsv')
for bak, n in (('all_models.ecsv.bak_pre_turbo_52done',52),('all_models_r1_18done_backup.ecsv',18)):
    b=Table.read(O+bak, format='ascii.ecsv')
    print('==',bak,'rows',len(b))
    m=min(n,len(b))
    for col in ('chi2','kinchi2','directory','time_modified','m-bh','q-stars','ml'):
        a=np.asarray(cur[col][:m]); c=np.asarray(b[col][:m])
        eq = np.array([x==y or (isinstance(x,float) and np.isnan(x) and np.isnan(y)) for x,y in zip(a,c)])
        print(col,'equal rows',int(eq.sum()),'/',m, 'first diff', (np.where(~eq)[0][:5]).tolist())
import datetime
late=[]
for i,r in enumerate(cur):
    if r['which_iter']<=5:
        w=O+'models/'+r['directory']+'orbit_weights.ecsv'
        mt=datetime.datetime.fromtimestamp(os.path.getmtime(w))
        late.append((i,str(mt)))
print('iter<=5 weight mtimes: min',min(x[1] for x in late),'max',max(x[1] for x in late))
print('n after 2026-12-14 07:00:', sum(x[1]>'2026-12-14 07:00' for x in late))
