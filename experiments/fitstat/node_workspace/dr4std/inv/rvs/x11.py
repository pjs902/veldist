
import pandas as pd, numpy as np
from astropy.table import Table
pd.set_option('display.width',250); pd.set_option('display.max_columns',40); pd.set_option('display.max_rows',300)
D='/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4mge/input/NGC5139_perstar_dr4mge_xeast'; D2='/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std'

r=pd.read_csv('rvs_in.csv'); m=pd.read_csv('muse_all.csv'); a=pd.read_csv('apogee_n5139.csv')

ra0,de0=201.69683,-47.47969
def xy(ra,de): return (ra-ra0)*np.cos(np.radians(de0))*3600,(de-de0)*3600
rmad=lambda x:1.4826*np.median(np.abs(x-np.median(x)))
r['xe'],r['yn']=xy(r.RAdeg,r.DEdeg); r['Rm']=np.hypot(r.xe,r.yn)/60
a['xe'],a['yn']=xy(a.RA,a.DEC); a['Rm']=np.hypot(a.xe,a.yn)/60
mh=m[(m.selection_hq_los==1)&m.RAdeg.notna()].copy(); mh['xe'],mh['yn']=xy(mh.RAdeg,mh.DEdeg); mh['Rm']=np.hypot(mh.xe,mh.yn)/60
# APOGEE good (same cuts as pipeline)
ap=a[np.isfinite(a.VHELIO_AVG)&(a.VERR>0)&((a.NVISITS<2)|(a.VSCATTER<1))&(a.MEMBER.astype(str).isin(['1','True','1.0']) | True)].copy()
print('APOGEE N5139',len(a),'good',len(ap),'MEMBER vals',a.MEMBER.astype(str).value_counts().to_dict())
# APOGEE vs MUSE by ID and position
mm=m[m.RVel.notna()]
x=ap.merge(mm,left_on='GAIAEDR3_SOURCE_ID',right_on='gaia_id'); print('APOGEE x MUSE by ID:',len(x),'HQ',(x.selection_hq_los==1).sum())
if len(x): print(x[['GAIAEDR3_SOURCE_ID','VHELIO_AVG','VERR','VSCATTER','RVel','e_RVel','selection_hq_los','gaia_phot_g_mean_mag']].round(2).to_string()); d=x.VHELIO_AVG-x.RVel; print('APOGEE-MUSE median %.2f mean %.2f sd %.2f n %d'%(d.median(),d.mean(),d.std(),len(d)))
from astropy.coordinates import SkyCoord; import astropy.units as u
cm=SkyCoord(mm.RAdeg.values*u.deg,mm.DEdeg.values*u.deg); ca=SkyCoord(ap.RA.values*u.deg,ap.DEC.values*u.deg); i,s,_=ca.match_to_catalog_sky(cm); ap['sep']=s.arcsec
print('APOGEE with MUSE neighbour <1":',(ap.sep<1).sum(),'<0.5:',(ap.sep<0.5).sum())
# APOGEE in the MUSE footprint region (R<5.4') stats
print('APOGEE good R<5.4:',(ap.Rm<5.4).sum(),' R<6.5:',(ap.Rm<6.5).sum())
# windows: v0 from linear fit v=v0+a x+b y, in arcmin windows for RVS keep (raw gaia = RVel+zp ~ APOGEE frame), MUSE HQ, APOGEE
def fit(df,v,xc='xe',yc='yn'):
    A=np.c_[df[xc],df[yc],np.ones(len(df))]; y=df[v].values; co=np.linalg.lstsq(A,y,rcond=None)[0]; res=y-A@co
    for _ in range(3):
        k=np.abs(res)<4*rmad(res); co=np.linalg.lstsq(A[k],y[k],rcond=None)[0]; res=y-A@co
    k=np.abs(res)<4*rmad(res); n=k.sum(); sg=res[k].std(); cov=np.linalg.inv(A[k].T@A[k])*sg**2
    return n,co[2],np.sqrt(cov[2,2]),sg
rows=[]
wins=[(0,1.5),(1.5,3),(3,4.5),(4.5,6),(6,9),(9,15),(15,30)]
rk=r[r.keep]
for lo,hi in wins:
    row={'R':f'{lo}-{hi}'}
    for nm,df,v in (('RVS',rk,'RVel'),('MUSE',mh,'RVel'),('APO',ap,'VHELIO_AVG')):
        s=df[(df.Rm>=lo)&(df.Rm<hi)]
        if len(s)>=15: n,v0,e,sg=fit(s,v); row[nm+'_n']=n; row[nm+'_v0']=round(v0,2); row[nm+'_e']=round(e,2); row[nm+'_sd']=round(sg,1)
    rows.append(row)
print(pd.DataFrame(rows).to_string())
# MUSE HQ with G<=16 only
mg=mh[mh.gaia_phot_g_mean_mag<=16]; print('MUSE HQ G<=16 n',len(mg))
rows=[]
for lo,hi in wins[:4]:
    s=mg[(mg.Rm>=lo)&(mg.Rm<hi)]
    if len(s)>=15: n,v0,e,sg=fit(s,'RVel'); rows.append((lo,hi,n,round(v0,2),round(e,2),round(sg,1)))
print('MUSE G<=16 windows',rows)
# global sample medians
print('sample medians: RVS keep %.2f (pipeline 233.80 applied to RVel? raw gaia %.2f); MUSE HQ(astrom+mem) per notebook 232.61; MUSE HQ all %.2f'%(rk.RVel.median(),rk.radial_velocity.median(),mh.RVel.median()))
print('RVS keep median by R<6:',rk[rk.Rm<6].RVel.median(),' R>=6:',rk[rk.Rm>=6].RVel.median(),' MUSE HQ R<6',mh[mh.Rm<6].RVel.median())
