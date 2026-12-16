
import pandas as pd, numpy as np
from astropy.table import Table
pd.set_option('display.width',250); pd.set_option('display.max_columns',40); pd.set_option('display.max_rows',200)
r=pd.read_csv('rvs_in.csv'); m=pd.read_csv('muse_all.csv'); a=pd.read_csv('apogee_n5139.csv')

from astropy.coordinates import SkyCoord; import astropy.units as u
mm=m[m.RVel.notna()].copy(); mm['hq']=(mm.selection_hq_los==1)
print('MUSE with RVel',len(mm),'hq',mm.hq.sum())
# ID match
x=r.merge(mm,left_on='source_id',right_on='gaia_id',suffixes=('_r','_m'))
print('ID matches (all RVS members x all MUSE RVel):',len(x),'HQ:',x.hq.sum(),'RVS keep:',x.keep.sum(),'keep&HQ:',(x.keep&x.hq).sum())
# position match
cr=SkyCoord(r.RAdeg.values*u.deg,r.DEdeg.values*u.deg); cm=SkyCoord(mm.RAdeg.values*u.deg,mm.DEdeg.values*u.deg)
idx,d2,_=cr.match_to_catalog_sky(cm); r['dpos']=d2.arcsec; r['mi']=idx
print('RVS stars in MUSE footprint (dpos<1" to any MUSE RVel star):',(r.dpos<1).sum(), ' <2":',(r.dpos<2).sum(),' <0.5":',(r.dpos<0.5).sum())
print('RVS R range of those',r[r.dpos<1].R.describe())
p=r[r.dpos<1].copy(); mt=mm.iloc[p.mi.values].reset_index(drop=True); p=p.reset_index(drop=True)
p['m_id']=mt.gaia_id; p['m_G']=mt.gaia_phot_g_mean_mag; p['m_v']=mt.RVel; p['m_e']=mt.e_RVel; p['m_snr']=mt.muse_SNR; p['m_hq']=mt.hq; p['m_ID']=mt.ID
p['idmatch']=p.source_id==p.m_id
p['dv']=p.radial_velocity-p.m_v
print(p[['source_id','m_id','idmatch','R','phot_g_mean_mag','m_G','grvs','radial_velocity','radial_velocity_error','e_RVel','RVel','m_v','m_e','m_snr','m_hq','dpos','dv','keep','clipped','rv_var','n_ep','p_var']].round(2).to_string())
p.to_csv('pos_match.csv',index=False)
x[['source_id','R','phot_g_mean_mag','gaia_phot_g_mean_mag','radial_velocity','RVel_r','RVel_m','e_RVel_r','e_RVel_m','hq','keep']].round(2).to_csv('id_match.csv',index=False)
