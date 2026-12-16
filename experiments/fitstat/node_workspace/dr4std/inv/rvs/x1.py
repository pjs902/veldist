
import pandas as pd, numpy as np
from astropy.table import Table
pd.set_option('display.width',250); pd.set_option('display.max_columns',40); pd.set_option('display.max_rows',200)
r=pd.read_csv('rvs_in.csv'); m=pd.read_csv('muse_all.csv'); a=pd.read_csv('apogee_n5139.csv')

print('RVS',len(r),'keep',r.keep.sum()); print(r.describe().T[['count','mean','min','max']])
print('MUSE',len(m)); print(m.describe().T[['count','mean','min','max']])
print('MUSE gaia_id>0',(m.gaia_id>0).sum(),' RVel finite',m.RVel.notna().sum())
print('MUSE HQ',m.selection_hq_los.sum(), 'HQ&astrom',((m.selection_hq_los==1)&(m.selection_hq_astrometry_and_membership==1)).sum())
print(m[m.gaia_id>0].gaia_id.head(3).tolist(), r.source_id.head(3).tolist())
