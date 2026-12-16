
import numpy as np
S=0.9648110076518193
a=np.load('/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/stretch/ml2.76/exact_wgold.npz'); b=np.load('/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/stretch/gold/exact.npz')
for name,dim in (('hst_pm',2),('gaia_pm',2),('veldist',1)):
    hs,hg=a[name+'_h'].astype(float),b[name+'_h'].astype(float)
    K=hs.shape[1]; side=int(round(K**(1/dim))); idx=np.indices((side,)*dim).reshape(dim,-1).T-(side-1)/2
    out=[]
    for h,sc in ((hs,S),(hg,1.0)):
        m=h.sum(1); mu=(h@idx)/m[:,None]; v=np.stack([(h@(idx[:,j]**2))/m-mu[:,j]**2 for j in range(dim)],1)
        out.append((m,mu*sc,v*sc**2))
    (ms,mus,vs),(mg,mug,vg)=out
    dv=vs-vg; exp=(S**2-1)/12
    np.set_printoptions(precision=5)
    print(name,'mass ratio med',np.median(ms/mg),'dmu med/sd (cells)',np.median(mus-mug,0),np.std(mus-mug,0),
      'dvar med (cells^2)',np.median(dv,0),'sd',np.std(dv,0),'sheppard expect',exp,'mean var',np.mean(vg,0),
      'dvar/var med',np.median(dv/vg,0),'wmean',np.sum(dv*mg[:,None],0)/np.sum(mg)/np.mean(vg,0))
