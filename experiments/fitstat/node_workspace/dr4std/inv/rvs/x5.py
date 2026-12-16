
import pandas as pd, numpy as np
from astropy.table import Table
pd.set_option('display.width',250); pd.set_option('display.max_columns',40); pd.set_option('display.max_rows',200)
r=pd.read_csv('rvs_in.csv'); m=pd.read_csv('muse_all.csv'); a=pd.read_csv('apogee_n5139.csv')

from astropy.coordinates import SkyCoord; import astropy.units as u
# reproduce the original pipeline match
mu=m[(m.selection_hq_los==1)&m.RAdeg.notna()].reset_index(drop=True); kk=r[r.keep].reset_index(drop=True)
i,sep,_=SkyCoord(kk.RAdeg.values*u.deg,kk.DEdeg.values*u.deg).match_to_catalog_sky(SkyCoord(mu.RAdeg.values*u.deg,mu.DEdeg.values*u.deg))
ok=sep.arcsec<0.5; x=pd.concat([kk[ok].reset_index(drop=True),mu.iloc[i[ok]].reset_index(drop=True).rename(columns={'RVel':'v_m','e_RVel':'e_m'}).add_suffix('')],axis=1)
x=x.loc[:,~x.columns.duplicated()]
x['dG']=x.phot_g_mean_mag-x.gaia_phot_g_mean_mag; x['dv']=x.RVel-x.v_m; x['sep']=sep.arcsec[ok]; x['id_ok']=x.source_id==x.gaia_id
print(len(x),'median dv %.2f'%x.dv.median()); print(x[['source_id','gaia_id','R','phot_g_mean_mag','gaia_phot_g_mean_mag','dG','sep','RVel','v_m','e_RVel','e_m','dv','id_ok']].round(2).to_string())
# G coverage of RVS keep inside MUSE field
for lo,hi in [(0,2),(2,4),(4,5),(5,6),(6,8)]:
    s=kk[(kk.R>=lo)&(kk.R<hi)]; print('R',lo,hi,'keep',len(s),'G>14.05:',(s.phot_g_mean_mag>14.05).sum(),'Gmed %.2f'%s.phot_g_mean_mag.median())
# MUSE star presence by ID, any RVel/HQ status
ids=set(m.gaia_id[m.gaia_id>1e6]); s=r[(r.R<6)]; print('RVS members R<6:',len(s),'in MUSE catalogue by ID:',s.source_id.isin(ids).sum())
mr=m[m.RVel.notna()]; print('MUSE RVel stars w/ gaia G<=15:',(mr.gaia_phot_g_mean_mag<=15).sum(),' HQ:',((mr.gaia_phot_g_mean_mag<=15)&(mr.selection_hq_los==1)).sum())
print('MUSE RVel gaia_id valid:', (mr.gaia_id>1e6).sum())
