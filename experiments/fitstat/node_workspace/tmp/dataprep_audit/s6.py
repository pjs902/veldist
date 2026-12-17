
import numpy as np
from astropy.table import Table
z=np.load('/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid/input/NGC5139_dr4grid_xeast/hst_veldist_pm_2dhist.npz'); H=z['PM_2dhist']; K=H.shape[1]; W=2*float(z['vxrange']); h=W/K
c=-W/2+h*(np.arange(K)+0.5)
Hn=H/H.sum((1,2),keepdims=True)
m1=(Hn.sum(2)*c).sum(1); m2=(Hn.sum(1)*c).sum(1)
v1=(Hn.sum(2)*c**2).sum(1)-m1**2+h**2/12; v2=(Hn.sum(1)*c**2).sum(1)-m2**2+h**2/12
s1p,s2p=np.sqrt(v1),np.sqrt(v2)
t=Table.read('/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/tmp/dataprep_audit/hst_bin_summary_xwest.ecsv'); print(len(t), t.colnames[:20])
ok=np.isfinite(t['sigma1'])
s1,s2=np.array(t['sigma1'])[ok],np.array(t['sigma2'])[ok]
print('n',ok.sum(),'vs pack',len(H))
if ok.sum()==len(H):
    r1=s1p/s1; r2=s2p/s2
    print('sigma(pack normalised medians)/sigma(posterior): pm1 median %.4f p16 %.4f p84 %.4f ; pm2 median %.4f p16 %.4f p84 %.4f'%(np.median(r1),*np.percentile(r1,[16,84]),np.median(r2),*np.percentile(r2,[16,84])))
    print('mean v1 pack vs summary: median diff %.3f km/s'%np.median(m1-np.array(t['v1'])[ok]))
    print('posterior sigma1 err median %.3f km/s; median |s1p-s1| %.3f'%(np.median(np.array(t['sigma1_err'])[ok]),np.median(np.abs(s1p-s1))))
    rr=np.hypot(np.array(t['xbin'])[ok],np.array(t['ybin'])[ok])
    for a,b in [(0,30),(30,100),(100,200),(200,400)]:
        m=(rr>=a)&(rr<b); print(' R %d-%d n %d ratio pm1 %.4f pm2 %.4f'%(a,b,m.sum(),np.median(r1[m]),np.median(r2[m])))
