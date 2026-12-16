
import pandas as pd, numpy as np
from astropy.table import Table
pd.set_option('display.width',250); pd.set_option('display.max_columns',40); pd.set_option('display.max_rows',300)
D='/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4mge/input/NGC5139_perstar_dr4mge_xeast'; D2='/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std'

p=Table.read('rvs_veldist_kinematics.ecsv').to_pandas(); q=Table.read('ad_muse.ecsv').to_pandas(); l=Table.read('ad_lvm.ecsv').to_pandas()
def interp(t,x,y,xc,yc,vc='v',rad=150.,sc=80.):
    d=np.hypot(t[x]-xc,t[y]-yc); k=d<rad
    if k.sum()<3: return np.nan,k.sum()
    w=np.exp(-0.5*(d[k]/sc)**2); return np.sum(w*t[vc][k])/w.sum(),k.sum()
rows=[]
for _,b in p.iterrows():
    vm,nm=interp(q,'xbin','ybin',b.xbin,b.ybin); vl,nl=interp(l,'x','y',b.xbin,b.ybin,rad=200,sc=100)
    rows.append((int(b.binID_BayesLOSVD),round(np.hypot(b.xbin,b.ybin)/60,2),round(b.v,2),round(b.sigma/np.sqrt(b.bin_flux),2),round(vm,2),nm,round(vl,2),nl))
t=pd.DataFrame(rows,columns=['bin','R','v_rvs','err~','v_muse_interp','nM','v_lvm_interp','nL']).sort_values('R'); print(t.to_string(index=False))
for nm,col in (('MUSE','v_muse_interp'),('LVM','v_lvm_interp')):
    s=t[np.isfinite(t[col])]; d=s.v_rvs-s[col]; print(nm,'n',len(s),'mean(rvs-%s) %.2f  median %.2f  rms %.2f  chi2/n %.2f'%(nm,d.mean(),d.median(),d.std(),np.mean((d/s['err~'])**2)))
# gradient amplitude in x-East frame for matched annuli: pack bins
def grad(t,x,y,v,lo,hi):
    R=np.hypot(t[x],t[y])/60; s=t[(R>=lo)&(R<hi)]
    if len(s)<5: return None
    A=np.c_[s[x],s[y],np.ones(len(s))]; co=np.linalg.lstsq(A,s[v].values,rcond=None)[0]; return len(s),round(np.hypot(co[0],co[1])*60,2),round(np.degrees(np.arctan2(co[1],co[0]))%360,0)
print('rotation gradient (km/s per arcmin, dir deg) [n,amp,dir]; expected dir 345.7')
for lo,hi in [(0,3),(3,6),(4,13),(6,13),(9,13)]:
    print((lo,hi),'MUSE',grad(q,'xbin','ybin','v',lo,hi),'RVS',grad(p,'xbin','ybin','v',lo,hi),'LVM',grad(l,'x','y','v',lo,hi))
