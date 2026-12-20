
import numpy as np
from astropy.table import Table
from scipy.special import erf
S='/private/tmp/claude-397689092/s/737329595387/scratchpad/imbh03'; PC=5494*4.8481368e-6
def g(M,s,r): x=r/s; return M*(erf(x/np.sqrt(2))-np.sqrt(2/np.pi)*x*np.exp(-x*x/2))
sb=Table.read(f'{S}/mge_sbh_cmc5e3.ecsv'); st=Table.read(f'{S}/mge.ecsv'); sg=Table.read(f'{S}/mge_seg_limepy_d017.ecsv')
Msb=2*np.pi*sb['I']*(sb['sigma']*PC)**2
def S_(ms,rs,r): return sum(g(m*ms,s*rs,r) for m,s in zip(Msb,sb['sigma']))
def L_(t,r): return sum(g(2*np.pi*I*(s*PC)**2*q,s*q**(1/3),r) for I,s,q in zip(t['I'],t['sigma'],t['q']))
print('seg excess L total',sum(2*np.pi*sg['I']*(sg['sigma']*PC)**2*sg['q']), {r:round(L_(sg,r)) for r in [2,5,10,20,50]})
z=np.load(f'{S}/pocomc_336_free_kin/pocomc_posterior.npz',allow_pickle=True); X=z['samples'].copy(); print('raw med',np.median(X,0)); X[:,0]=10**X[:,0]; X[:,1]=10**X[:,1]; X[:,2]=10**X[:,2]; w=z['weights']/z['weights'].sum()
def wq(a): i=np.argsort(a); c=np.cumsum(w[i]); return [a[i][np.searchsorted(c,q)] for q in (.16,.5,.84)]
for r in [2,5,10,20]:
    Sv=np.array([S_(m,s,r) for m,s in zip(X[:,1],X[:,2])]); T=Sv+X[:,0]+X[:,6]*L_(st,r)
    print(r,'S',np.round(wq(Sv)),'T',np.round(wq(T)))
print('Mtot sBH',np.round(wq(X[:,1]*Msb.sum())),'frac of stars',np.round(wq(X[:,1]*Msb.sum()/(X[:,6]*1307961)),3))
