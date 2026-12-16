
import pandas as pd, numpy as np
from astropy.table import Table
pd.set_option('display.width',250); pd.set_option('display.max_columns',40); pd.set_option('display.max_rows',300)
D='/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4mge/input/NGC5139_perstar_dr4mge_xeast'; D2='/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std'

r=pd.read_csv('rvs_in.csv'); m=pd.read_csv('muse_all.csv'); a=pd.read_csv('apogee_n5139.csv')

ra0,de0=201.69683,-47.47969
def xy(ra,de): return (ra-ra0)*np.cos(np.radians(de0))*3600,(de-de0)*3600
rmad=lambda x:1.4826*np.median(np.abs(x-np.median(x)))
r['xe'],r['yn']=xy(r.RAdeg,r.DEdeg); r['Rm']=np.hypot(r.xe,r.yn)/60
r['gg']=r.phot_g_mean_mag-r.grvs; b=r[np.isfinite(r.bp_rp)&(r.R>8)]; co=np.polyfit(b.bp_rp,b.gg,2); r['exc']=r.gg-np.polyval(co,r.bp_rp.fillna(1.25))
mh=m[(m.selection_hq_los==1)&m.RAdeg.notna()].copy(); mh['xe'],mh['yn']=xy(mh.RAdeg,mh.DEdeg); mh['Rm']=np.hypot(mh.xe,mh.yn)/60
a['xe'],a['yn']=xy(a.RA,a.DEC); a['Rm']=np.hypot(a.xe,a.yn)/60; ap=a[np.isfinite(a.VHELIO_AVG)&(a.VERR>0)&((a.NVISITS<2)|(a.VSCATTER<1))].copy(); ap['e']=ap.VERR
def sig(df,v,e):
    A=np.c_[df.xe,df.yn,np.ones(len(df))]; y=df[v].values
    co=np.linalg.lstsq(A,y,rcond=None)[0]; res=y-A@co
    for _ in range(4):
        k=np.abs(res)<4*np.sqrt(max(rmad(res)**2,1)+df[e].values**2); co=np.linalg.lstsq(A[k],y[k],rcond=None)[0]; res=y-A@co
    k=np.abs(res)<4*np.sqrt(max(rmad(res)**2,1)+df[e].values**2)
    s2=np.mean(res[k]**2)-np.mean(df[e].values[k]**2); n=k.sum()
    return n,np.sqrt(max(s2,0)),np.sqrt(max(s2,0))/np.sqrt(2*n)
rk=r[r.keep]; samples={'RVS_keep':(rk,'RVel','e_RVel'),'RVS_exc<.6':(rk[rk.exc<0.6],'RVel','e_RVel'),'MUSE_HQ':(mh,'RVel','e_RVel'),'MUSE_G<=16':(mh[mh.gaia_phot_g_mean_mag<=16],'RVel','e_RVel'),'APOGEE':(ap,'VHELIO_AVG','e')}
edges=[0,1,2,3,4,5,6,8,10,15,20,30,45]; rows=[]
for lo,hi in zip(edges[:-1],edges[1:]):
    row={'R':f'{lo}-{hi}'}
    for nm,(df,v,e) in samples.items():
        s=df[(df.Rm>=lo)&(df.Rm<hi)]
        if len(s)>=20: n,sg,es=sig(s,v,e); row[nm]=f'{sg:.1f}({n})'
    rows.append(row)
print('STAR-LEVEL deconvolved sigma (dipole removed, N in parens):'); print(pd.DataFrame(rows).fillna('').to_string(index=False))
# pack-level
p=Table.read('rvs_veldist_kinematics.ecsv').to_pandas(); q=Table.read('ad_muse.ecsv').to_pandas(); l=Table.read('ad_lvm.ecsv').to_pandas()
for t,x,y in ((p,'xbin','ybin'),(q,'xbin','ybin'),(l,'x','y')): t['R']=np.hypot(t[x],t[y])/60
p['v_h']=p.v+233.80; q['v_h']=q.v+232.61
rows=[]
for lo,hi in zip(edges[:-1],edges[1:]):
    row={'R':f'{lo}-{hi}'}
    for nm,t in (('RVSbins',p),('MUSEbins',q),('LVMbins',l)):
        s=t[(t.R>=lo)&(t.R<hi)]
        if len(s): row[nm+'_n']=len(s); row[nm+'_sig']=round(s.sigma.median(),1) if nm!='LVMbins' else np.nan; row[nm+'_vabs_rms']=round(np.sqrt(np.mean(s.v**2)),1)
    rows.append(row)
print('PACK bins (sigma median over bins; v rms about pack zero):'); print(pd.DataFrame(rows).to_string(index=False))
print(p[['binID_BayesLOSVD','bin_flux','xbin','ybin','R','v','sigma']].round(2).sort_values('R').to_string(index=False))
