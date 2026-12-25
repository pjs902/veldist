
import sys, numpy as np
sys.dont_write_bytecode=True
sys.path.insert(0,'/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/pack_v2_scripts')
from pathlib import Path
import rebuild_hst_pm_gg as R
A=Path('/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/addback_ell')
bd,meta,fp=R.build_hst_bin_data(A/'data/astrometry.fits',A/'data/hst_hq_mask.npy',A/'out/addback_ell_dr4.fits',A/'ref_xwest')
xb=np.array([b['xbin'] for b in meta['bins']]); yb=np.array([b['ybin'] for b in meta['bins']]); Rr=np.hypot(xb,yb)
def kstats(v,e2):
    m=v.mean(); d=v-m; m2=(d**2).mean(); m4=(d**4).mean()
    E2=e2.mean(); E4=(e2**2).mean()
    s2=m2-E2; k4=m4-6*s2*E2-3*E4  # intrinsic 4th central moment, gaussian per-star errors
    return np.sqrt(s2), k4/s2**2-3
order=np.argsort(Rr)
print('R N sig1 sig2 kurt1 kurt2 med_err1 med_err2 n|v|>60 n|v|>82.8  (raw-star moment deconvolution)')
allv=[]
for i in order[:43]:
    b=bd[i]; e1=b['cov'][:,0,0]; e2=b['cov'][:,1,1]
    s1,k1=kstats(b['pm1'],e1); s2,k2=kstats(b['pm2'],e2)
    sp=np.hypot(b['pm1']-b['pm1'].mean(), b['pm2']-b['pm2'].mean())
    print(f"{Rr[i]:5.1f} {len(b['pm1']):5d} {s1:5.2f} {s2:5.2f} {k1:+.3f} {k2:+.3f} {np.sqrt(np.median(e1)):.2f} {np.sqrt(np.median(e2)):.2f} {(sp>60).sum()} {((abs(b['pm1'])>82.8)|(abs(b['pm2'])>82.8)).sum()}")
# pooled stats by ring, bootstrap kurtosis error
rng=np.random.default_rng(1)
for r0,r1 in [(0,10),(10,20),(20,40),(40,80),(80,160)]:
    sel=[i for i in range(len(bd)) if r0<=Rr[i]<r1]
    v=np.concatenate([np.r_[bd[i]['pm1']-bd[i]['pm1'].mean(), bd[i]['pm2']-bd[i]['pm2'].mean()] for i in sel])
    e=np.concatenate([np.r_[bd[i]['cov'][:,0,0], bd[i]['cov'][:,1,1]] for i in sel])
    s,k=kstats(v,e)
    bs=[kstats(v[j],e[j])[1] for j in [rng.integers(0,len(v),len(v)) for _ in range(200)]]
    print('ring',r0,r1,'nap',len(sel),'n(comp)',len(v),'sig',round(s,2),'kurt',round(k,3),'+-',round(np.std(bs),3),'med err',round(float(np.sqrt(np.median(e))),2))
np.savez('/dev/shm/pes_central_hst.npz', **{f'pm1_{i}':bd[i]['pm1'] for i in order[:10]}) if False else None
# dump central 2 apertures to stdout as compact arrays for local sim
import json
out={str(int(i)):dict(R=float(Rr[i]),pm1=bd[i]['pm1'].round(3).tolist(),pm2=bd[i]['pm2'].round(3).tolist(),c11=bd[i]['cov'][:,0,0].round(4).tolist(),c22=bd[i]['cov'][:,1,1].round(4).tolist(),c12=bd[i]['cov'][:,0,1].round(4).tolist()) for i in order[:7]}
print('JSON'+json.dumps(out))
