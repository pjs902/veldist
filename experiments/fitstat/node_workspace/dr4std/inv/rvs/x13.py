
import pandas as pd, numpy as np
from astropy.table import Table
pd.set_option('display.width',250); pd.set_option('display.max_columns',40); pd.set_option('display.max_rows',200)
r=pd.read_csv('rvs_in.csv'); m=pd.read_csv('muse_all.csv'); a=pd.read_csv('apogee_n5139.csv')

rmad=lambda x:1.4826*np.median(np.abs(x-np.median(x)))
r['gg']=r.phot_g_mean_mag-r.grvs
b=r[np.isfinite(r.bp_rp)&(r.R>8)]
co=np.polyfit(b.bp_rp,b.gg,2); r['exc']=r.gg-np.polyval(co,r.bp_rp.fillna(r.bp_rp.median()))
print('fit gg(bp_rp) coeffs',co,' resid rsd',rmad(r.exc[r.R>8]))
ids=[6083699717441346944,6083699992335540480,6083701263604190336,6083707998121937280,6083703080368534400,6083708135563189120,6083708101201184384,6083708169920798592,6083699992318956032]
print(r[r.source_id.isin(ids)][['source_id','bp_rp','gg','exc','R']].round(2).to_string())
print('exc pctl 50/90/99 all:',np.percentile(r.exc,[50,90,99]).round(2),' R<6:',np.percentile(r.exc[r.R<6],[50,90,99]).round(2))
# APOGEE test: dv vs exc
from astropy.coordinates import SkyCoord; import astropy.units as u
ap=a[np.isfinite(a.VHELIO_AVG)&(a.VERR>0)&((a.NVISITS<2)|(a.VSCATTER<1))]
x=r.merge(ap,left_on='source_id',right_on='GAIAEDR3_SOURCE_ID'); x['dv']=x.radial_velocity-x.VHELIO_AVG
x=x[x.keep]
for lo,hi in [(-9,0.3),(0.3,0.6),(0.6,1),(1,9)]:
    s=x[(x.exc>=lo)&(x.exc<hi)]
    if len(s)>3: print('exc',lo,hi,'n',len(s),'rsd %.2f  frac|dv|>10 %.2f'%(rmad(s.dv),(s.dv.abs()>10).mean()))
k=r[r.keep]; print('keep n',len(k),'exc>0.6:',(k.exc>0.6).sum(),' R<6 & exc>0.6:',((k.exc>0.6)&(k.R<6)).sum(),'of',(k.R<6).sum())
