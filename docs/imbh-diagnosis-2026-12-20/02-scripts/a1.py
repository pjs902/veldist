
import sys, numpy as np
sys.dont_write_bytecode=True
from scipy.stats import norm
W='/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat'
z=np.load(W+'/dr4std/pack_v2_gg_floor/hst_veldist_pm_2dhist.npz',allow_pickle=True)
H=z['PM_2dhist']; S=z['PM_2dhist_sigma']; N=z['nstarbin']; xb=z['xbin']; yb=z['ybin']
K=H.shape[1]; vr=float(z['vxrange']); h=2*vr/K
c=np.linspace(-vr,vr,2*K+1)[1::2]
R=np.hypot(xb,yb)
sc=H.sum(axis=(1,2)); w=H/sc[:,None,None]; s=S/sc[:,None,None]
def mom(p):
    m=(p*c).sum(); v=(p*(c-m)**2).sum(); k=(p*(c-m)**4).sum()
    return m, np.sqrt(v-h*h/12), k/v**2-3
# Fisher information on ln sigma per aperture using the pack's own sigma
def info(i):
    m1,s1,_=mom(w[i].sum(1)); m2,s2,_=mom(w[i].sum(0)); sg=np.sqrt((s1**2+s2**2)/2)
    def cellmass(sig):
        e=np.linspace(-vr,vr,K+1)
        a=np.diff(norm.cdf(e,m1,sig)); b=np.diff(norm.cdf(e,m2,sig)); return np.outer(a,b)
    d=(cellmass(sg*1.01)-cellmass(sg*0.99))/0.02
    I=np.sum(d**2/s[i]**2)
    return sg, 1/np.sqrt(I), 1/np.sqrt(N[i])  # ideal 2D: sd(ln sigma)=1/sqrt(2*2N)? use 1/sqrt(4N)*... report raw
order=np.argsort(R)
print('nap',len(R),'Nstars',N.sum(),'cell km/s',h,'vrange',vr)
print('R  N  sig1 sig2 kurt1 kurt2 edgeMass(|v|>60) sdlnsig_pack sdlnsig_ideal')
rows=[]
for i in order:
    if R[i]>40: break
    _,s1,k1=mom(w[i].sum(1)); _,s2,k2=mom(w[i].sum(0))
    V1,V2=np.meshgrid(c,c,indexing='ij'); em=w[i][np.hypot(V1,V2)>60].sum()
    sg,sdp,_=info(i)
    print(f"{R[i]:5.1f} {N[i]:5d} {s1:5.2f} {s2:5.2f} {k1:+.3f} {k2:+.3f} {em:.4f} {sdp:.4f} {1/np.sqrt(4*N[i]):.4f}")
# whole-pack info budget
tot=[];
for i in range(len(R)):
    sg,sdp,_=info(i); tot.append(1/sdp**2)
tot=np.array(tot)
for r0,r1 in [(0,5),(5,10),(10,15),(15,30),(30,60),(60,120),(120,1e9)]:
    m=(R>=r0)&(R<r1); print('Rbin',r0,r1,'nap',m.sum(),'Nst',N[m].sum(),'info frac',tot[m].sum()/tot.sum(),'pack/ideal info',tot[m].sum()/(4*N[m]).sum())
