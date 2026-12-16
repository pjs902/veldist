
import pandas as pd, numpy as np
from astropy.table import Table
pd.set_option('display.width',250); pd.set_option('display.max_columns',40); pd.set_option('display.max_rows',200)
r=pd.read_csv('rvs_in.csv'); m=pd.read_csv('muse_all.csv'); a=pd.read_csv('apogee_n5139.csv')

x=pd.read_csv('id_match.csv'); x['dv_raw']=x.radial_velocity-x.RVel_m; x['dv_apo']=x.RVel_r-x.RVel_m; x['dm']=x.phot_g_mean_mag-x.gaia_phot_g_mean_mag
print(x.to_string())
for nm,s in [('all8',x),('HQ7',x[x.hq]),('keepHQ5',x[x.hq&x.keep])]:
    d=s.dv_apo; print(nm,len(d),'mean %.2f median %.2f sd %.2f sem %.2f'%(d.mean(),d.median(),d.std(),d.std()/np.sqrt(len(d))))
p=pd.read_csv('pos_match.csv'); p['dm']=p.phot_g_mean_mag-p.m_G
q=p[(p.dm.abs()<0.3)]; print('pos<1 & |dG|<0.3:',len(q),' idmatch among them',q.idmatch.sum()); print(q[['source_id','m_id','R','dm','dpos','dv']].round(2))
print('non-idmatch but pos<0.5 & |dG|<0.3:'); print(p[(~p.idmatch)&(p.dpos<0.5)&(p.dm.abs()<0.5)][['source_id','m_id','R','dm','dpos','dv']].round(2))
