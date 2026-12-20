
import numpy as np, pandas as pd
from scipy.optimize import minimize
df=pd.read_parquet('/Users/pesmith/research/omegaCen/dynamite_dataprep/merged.parquet',columns=['RA','DEC','RVel','e_RVel','selection_hq_los','selection_hq_astrometry_and_membership']).rename(columns={'RA':'RAdeg','DEC':'DEdeg'})
m=(df.selection_hq_los==1)&(df.selection_hq_astrometry_and_membership==1)
c=df.loc[m,['RAdeg','DEdeg','RVel','e_RVel']].dropna()
RA0,DE0=201.696833,-47.479569
ra,de=np.radians(c.RAdeg.values),np.radians(c.DEdeg.values); r0,d0=np.radians(RA0),np.radians(DE0)
x=np.cos(de)*np.sin(ra-r0)*206264.806; y=(np.sin(de)*np.cos(d0)-np.cos(de)*np.sin(d0)*np.cos(ra-r0))*206264.806
R=np.hypot(x,y); v=c.RVel.values; e=c.e_RVel.values
print('N',len(c),'all rows',len(df), 'median e R<20', np.median(e[R<20]))
def ml(v,e):
    v=v-np.median(v)
    f=lambda p: 0.5*np.sum((v-p[0])**2/(np.exp(2*p[1])+e**2)+np.log(np.exp(2*p[1])+e**2))
    r=minimize(f,[0,np.log(np.std(v))],method='Nelder-Mead'); s=np.exp(r.x[1]); s2=s**2+e**2
    return s, s/np.sqrt(np.sum(2*s**4/s2**2))
for a0,a1 in [(0,3),(3,5),(5,10),(10,15),(15,20),(20,30),(30,50),(50,80)]:
    mm=(R>=a0)&(R<a1)
    if mm.sum()>5:
        s,d=ml(v[mm],e[mm]); print(a0,a1,int(mm.sum()),round(s,2),round(d,2), 'med_e',round(float(np.median(e[mm])),2))
mm=(R<10); mall=(df.selection_hq_los==1)
print('R<10 all hq_los rows', )
