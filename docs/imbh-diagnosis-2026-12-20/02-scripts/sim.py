
import sys, json, time, numpy as np
from scipy.optimize import brentq
from veldist.veldist2d import KinematicSolver2D
d=json.load(open('/private/tmp/claude-397689092/s/737329595387/scratchpad/central7.json'))
key=min(d,key=lambda k:d[k]['R']); a=d[key]
c11=np.array(a['c11']); c22=np.array(a['c22']); c12=np.array(a['c12']); N=len(c11)
cov=np.zeros((N,2,2)); cov[:,0,0]=c11; cov[:,1,1]=c22; cov[:,0,1]=cov[:,1,0]=c12
W=165.61277588006868; K=23; vr=W/2; h=W/K; c=np.linspace(-vr,vr,2*K+1)[1::2]
def mix(kappa,ratio=2.5):
    if kappa<=0: return 0.0,1.0,1.0
    t=ratio**2; f=brentq(lambda f: 3*((1-f)+f*t*t)/((1-f)+f*t)**2-3-kappa,1e-6,0.5)
    return f,1.0,ratio
def draw(rng,n,sig,kappa):
    f,s1,s2=mix(kappa); sc=np.where(rng.random(n)<f,s2,s1); norm=np.sqrt((1-f)*s1**2+f*s2**2)
    return rng.normal(size=(n,2))*(sc*sig/norm)[:,None]
def mom(p2):
    out=[]
    for p in (p2.sum(1),p2.sum(0)):
        m=(p*c).sum(); v=(p*(c-m)**2).sum(); k=(p*(c-m)**4).sum()
        out.append((np.sqrt(v-h*h/12),k/v**2-3))
    V1,V2=np.meshgrid(c,c,indexing='ij'); wing=p2[np.hypot(V1,V2)>50].sum()
    return np.mean([o[0] for o in out]),np.mean([o[1] for o in out]),wing
def truth(sig,kappa,rng):
    x=draw(rng,4_000_000,sig,kappa); H,_,_=np.histogram2d(x[:,0],x[:,1],bins=K,range=[[-vr,vr],[-vr,vr]]); return mom(H/len(x))
sig=21.3; res=[]
for kappa in [0.0,0.65,1.25]:
    tr=truth(sig,kappa,np.random.default_rng(0))
    print('TRUTH kappa',kappa,'sigma %.3f kurt %+.3f wing50 %.4f'%tr,flush=True)
    for rep in range(int(sys.argv[1])):
        rng=np.random.default_rng(100+rep)
        x=draw(rng,N,sig,kappa)
        e=np.stack([rng.multivariate_normal([0,0],cv) for cv in cov])
        obs=x+e
        raw=np.sqrt(((obs-obs.mean(0))**2).mean()-np.mean([c11.mean(),c22.mean()]))
        for prior in ['gg_core','gaussian_core']:
            t0=time.time(); s=KinematicSolver2D(); s.setup_grid((0.,0.),(W,W),K); s.add_data(obs[:,0],obs[:,1],cov)
            smp=s.run(num_warmup=300,num_samples=1000,prior=prior,target_accept_prob=0.92,seed=rep)
            pdf=np.asarray(smp['intrinsic_pdf']); ms=np.array([mom(p.reshape(K,K)) for p in pdf[::10]])
            r=dict(kappa=kappa,rep=rep,prior=prior,sig=ms[:,0].mean(),sig_sd=ms[:,0].std(),kurt=ms[:,1].mean(),kurt_sd=ms[:,1].std(),wing=ms[:,2].mean(),raw_sig=raw,dt=time.time()-t0)
            res.append(r); print('FIT',json.dumps(r),flush=True)
json.dump(res,open('/private/tmp/claude-397689092/s/737329595387/scratchpad/sim_res.json','w'))
