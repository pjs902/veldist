
import os
os.environ.setdefault("OMP_NUM_THREADS","1")
import numpy as np
from astropy.table import Table
from scipy.optimize import minimize
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
W="/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std"
post=np.load(W+"/inference/final_audited_posteriors/kin_only_T2000.npz",allow_pickle=True)
names=[str(n) for n in post["names"]]; is_log=np.asarray(post["is_log"],bool); plo=np.asarray(post["lo"],float); phi=np.asarray(post["hi"],float)
t=Table.read(W+"/grid/NGC5139_output/all_models.ecsv",format="ascii.ecsv")
X=np.column_stack([np.log10(np.asarray(t[n],float)) if lg else np.asarray(t[n],float) for n,lg in zip(names,is_log)])
y=np.asarray(t["kinchi2"],float); dy=y-y.min(); b=dy<50000
u=lambda A:(A-plo)/(phi-plo)
for sig in (600.0,1500.0):
    k=ConstantKernel(1e8,(1e4,1e12))*Matern(length_scale=np.full(X.shape[1],0.3),length_scale_bounds=(0.02,10.0),nu=2.5)+WhiteKernel(sig**2,noise_level_bounds="fixed")
    gp=GaussianProcessRegressor(k,n_restarts_optimizer=2,random_state=0).fit(u(X[b]),dy[b]-dy[b].mean())
    f=lambda z: float(gp.predict(z[None,:])[0])
    starts=u(X[b])[np.argsort(dy[b])[:8]]
    best=min((minimize(f,s,method="L-BFGS-B",bounds=[(0,1)]*len(names)) for s in starts),key=lambda r:r.fun)
    z0=best.x; free=[i for i in range(len(z0)) if 0.01<z0[i]<0.99]
    h=0.01; n=len(free); H=np.zeros((n,n))
    for a,i in enumerate(free):
        for c,j in enumerate(free):
            def fe(di,dj):
                z=z0.copy(); z[i]+=di; z[j]+=dj; return f(z)
            H[a,c]=(fe(h,h)-fe(h,-h)-fe(-h,h)+fe(-h,-h))/(4*h*h)
    ev=np.linalg.eigvalsh(H)
    m=names.index("m-bh"); span=phi[m]-plo[m]
    print(f"sigma={sig:.0f} argmin(theta)={dict(zip(names,np.round(plo+z0*(phi-plo),3)))} mu_min={best.fun+dy[b].mean():.0f}")
    print("  free dims", [names[i] for i in free], "| Hessian eig (chi2 per unit^2)", np.round(ev,0))
    if m in free and ev.min()>0:
        Hi=np.linalg.inv(H); a=free.index(m)
        for kap in (1.0,4.7,40.0,1263.0,2000.0):
            sd_u=np.sqrt(2*kap*Hi[a,a]); sd_log=sd_u*span
            print(f"  kappa={kap:7.1f}: sd(log10 M_BH)={sd_log:.4f} -> M_BH {10**(plo[m]+z0[m]*span):.0f} x/ {10**sd_log:.3f}")
    else:
        print("  m-bh at bound or Hessian not PD; marginal not computed")
