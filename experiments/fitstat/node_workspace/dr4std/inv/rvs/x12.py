
import pandas as pd, numpy as np
from astropy.table import Table
pd.set_option('display.width',250); pd.set_option('display.max_columns',40); pd.set_option('display.max_rows',300)
D='/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4mge/input/NGC5139_perstar_dr4mge_xeast'; D2='/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std'

r=pd.read_csv('rvs_in.csv'); m=pd.read_csv('muse_all.csv'); a=pd.read_csv('apogee_n5139.csv')

from astropy.coordinates import SkyCoord; import astropy.units as u
rmad=lambda x:1.4826*np.median(np.abs(x-np.median(x)))
ap=a[np.isfinite(a.VHELIO_AVG)&(a.VERR>0)&((a.NVISITS<2)|(a.VSCATTER<1))].copy()
# positional RVS x APOGEE (DR4 id changes)
cr=SkyCoord(r.RAdeg.values*u.deg,r.DEdeg.values*u.deg); ca=SkyCoord(ap.RA.values*u.deg,ap.DEC.values*u.deg)
i,s,_=ca.match_to_catalog_sky(cr); ap['sep']=s.arcsec; ap['ri']=i
ok=ap[ap.sep<1].copy(); rr=r.iloc[ok.ri.values].reset_index(drop=True); ok=ok.reset_index(drop=True)
ok['id_eq']=(ok.GAIAEDR3_SOURCE_ID.values==rr.source_id.values); print('APOGEE-RVS pos<1":',len(ok),' of which ID equal:',ok.id_eq.sum())
ok['dv']=rr.radial_velocity.values-ok.VHELIO_AVG.values; ok['R']=rr.R.values; ok['G']=rr.phot_g_mean_mag.values; ok['grvs']=rr.grvs.values; ok['e']=rr.e_RVel.values; ok['keep']=rr.keep.values; ok['sid']=rr.source_id.values
g=ok[ok.keep]
print('RVS keep x APOGEE (pos): n',len(g),'median dv %.2f robust sd %.2f'%(g.dv.median(),rmad(g.dv)))
for lo,hi in [(0,3),(3,5),(5,6),(6,9),(9,20),(20,60)]:
    s=g[(g.R>=lo)&(g.R<hi)]
    if len(s)>3: print('R',lo,hi,'n',len(s),'med dv %.2f  rsd %.2f  frac|dv|>10: %.2f'%(s.dv.median(),rmad(s.dv),(np.abs(s.dv)>10).mean()))
for lo,hi in [(10,12),(12,13),(13,14),(14,15.1),(15.1,17)]:
    s=ok[(ok.G>=lo)&(ok.G<hi)&(ok.R<6)]
    if len(s)>3: print('R<6 Gband',lo,hi,'n',len(s),'med dv %.2f rsd %.2f'%(s.dv.median(),rmad(s.dv)))
# three-way for the MUSE-overlap stars
mm=m[m.RVel.notna()&m.RAdeg.notna()]; cm=SkyCoord(mm.RAdeg.values*u.deg,mm.DEdeg.values*u.deg)
j,s2,_=cr.match_to_catalog_sky(cm); r['msep']=s2.arcsec; r['mj']=j
t=r[(r.msep<0.5)].copy(); mt=mm.iloc[t.mj.values]; t['mG']=mt.gaia_phot_g_mean_mag.values; t=t[(t.phot_g_mean_mag-t.mG).abs()<0.3]
t['m_v']=mt.RVel.values[(r[(r.msep<0.5)].phot_g_mean_mag.values-mt.gaia_phot_g_mean_mag.values).__abs__()<0.3]; t['m_hq']=mt.selection_hq_los.values[(r[(r.msep<0.5)].phot_g_mean_mag.values-mt.gaia_phot_g_mean_mag.values).__abs__()<0.3]
t['m_e']=mm.iloc[r[(r.msep<0.5)].mj.values].e_RVel.values[(r[(r.msep<0.5)].phot_g_mean_mag.values-mt.gaia_phot_g_mean_mag.values).__abs__()<0.3]
cc=SkyCoord(t.RAdeg.values*u.deg,t.DEdeg.values*u.deg); k,s3,_=cc.match_to_catalog_sky(ca); t['apo_sep']=s3.arcsec; t['apo_v']=np.where(s3.arcsec<1,ap.VHELIO_AVG.values[k],np.nan)
print(t[['R','grvs','radial_velocity','e_RVel','n_ep','ruwe','keep','clipped','m_v','m_e','m_hq','apo_v']].round(2).to_string())
