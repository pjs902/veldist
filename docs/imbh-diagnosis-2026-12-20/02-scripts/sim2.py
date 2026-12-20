
import sys, json, time, numpy as np
sys.argv=['x','0']
exec(open('/private/tmp/claude-397689092/s/737329595387/scratchpad/jeans.py').read().split('obs=np.array')[0])
src=open('/private/tmp/claude-397689092/s/737329595387/scratchpad/sim.py').read().split('sig=21.3; res=[]')[0]
exec(src)
def jeans_draw(rng,n,mbh,ml,Rmax_as=6.0):
    s2=sig2(ml,mbh)
    # star positions: R from Sigma(R)*R on [0,Rmax], z from nu along LOS (rejection on grid)
    Rg=np.linspace(0.05,Rmax_as,200)*as2pc; zg=np.geomspace(1e-4,150,3000)
    rr=np.sqrt(Rg[:,None]**2+zg[None,:]**2); w=np.interp(rr,r,nu)*np.gradient(zg)[None,:]*Rg[:,None]
    sg=np.sqrt(np.interp(rr,r,s2)); p=(w/w.sum()).ravel()
    idx=rng.choice(p.size,size=n,p=p); return rng.normal(size=(n,2))*sg.ravel()[idx][:,None]
res=[]
for mbh,ml in [(0,3.68),(4.5e4,3.34)]:
    big=jeans_draw(np.random.default_rng(0),2_000_000,mbh,ml)
    sd=big.std(0).mean(); m4=((big-big.mean(0))**4).mean(0)/big.var(0)**2-3
    off=np.mean(np.any(np.abs(big)>vr,axis=1)); sp60=np.mean(np.hypot(*big.T)>60)
    H,_,_=np.histogram2d(big[:,0],big[:,1],bins=K,range=[[-vr,vr],[-vr,vr]]); tr=mom(H/H.sum())
    print(f'TRUTH Mbh={mbh:g}: untruncated sigma {sd:.2f} kurt {m4.mean():+.3f}; frac off-grid {off:.4f}; frac speed>60 {sp60:.4f}; on-grid sigma {tr[0]:.2f} kurt {tr[1]:+.3f} wing50 {tr[2]:.4f}',flush=True)
    for rep in range(2):
        rng=np.random.default_rng(200+rep); x=jeans_draw(rng,N,mbh,ml)
        e=np.stack([rng.multivariate_normal([0,0],cv) for cv in cov]); obs=x+e
        for prior in ['gg_core','gaussian_core']:
            s=KinematicSolver2D(); s.setup_grid((0.,0.),(W,W),K); s.add_data(obs[:,0],obs[:,1],cov)
            smp=s.run(num_warmup=300,num_samples=1000,prior=prior,target_accept_prob=0.92,seed=rep)
            pdf=np.asarray(smp['intrinsic_pdf']); ms=np.array([mom(p.reshape(K,K)) for p in pdf[::10]])
            ok=np.all(np.abs(obs)<vr+3,axis=1)
            raw=np.sqrt(((obs[ok]-obs[ok].mean(0))**2).mean()-np.mean([c11.mean(),c22.mean()]))
            print('FIT',json.dumps(dict(mbh=mbh,rep=rep,prior=prior,nstar_ongrid=int(ok.sum()),sig=round(ms[:,0].mean(),3),sig_sd=round(ms[:,0].std(),3),kurt=round(ms[:,1].mean(),3),kurt_sd=round(ms[:,1].std(),3),wing=round(ms[:,2].mean(),4),raw_sig=round(raw,3))),flush=True)
