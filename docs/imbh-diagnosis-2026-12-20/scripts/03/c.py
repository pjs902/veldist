
import numpy as np
from astropy.table import Table
S='/private/tmp/claude-397689092/s/737329595387/scratchpad/imbh03'
d=Table.read(f'{S}/df.ecsv')
mb=np.array(d['mbh']); dk=np.array(d['dk'])
print('N',len(d),'mbh>3e4:',np.sum(mb>3e4),' 1e4-3e4:',np.sum((mb>1e4)&(mb<=3e4)))
# profile in mbh
edges=[100,300,1000,3000,1e4,2e4,3e4,5e4,1e5]
print('profile min dk by M_BH bin (all models):')
for a,b in zip(edges[:-1],edges[1:]):
    m=(mb>=a)&(mb<b)
    if m.sum()==0: continue
    i=np.where(m)[0][np.argmin(dk[m])]
    r=d[i]
    print(f'  [{a:>6.0f},{b:>6.0f}) n={m.sum():3d} min dk={dk[i]:7.1f} mbh={r["mbh"]:7.0f} ms={r["ms"]:.2f} rs={r["rs"]:.2f} ml={r["ml"]:.3f} q={r["q"]:.3f} S10={r["S10"]:.0f} T5={r["T5"]:.0f} T10={r["T10"]:.0f} T20={r["T20"]:.0f} it={r["it"]}')
# min dk vs total mass within r, split by imbh class
for rr in [2,5,10,20]:
    T=np.array(d[f'T{rr}'])
    print(f'r={rr}"  profile min dk vs log10 T(<r):')
    bins=np.arange(np.floor(np.log10(T.min())*10)/10, np.log10(T.max())+0.1, 0.1)
    for a in bins:
        line=f'   {10**a:8.0f}-{10**(a+0.1):8.0f}:'
        for nm,cls in [('M<1k',mb<1e3),('1k-1e4',(mb>=1e3)&(mb<1e4)),('>=1e4',mb>=1e4)]:
            m=cls&(np.log10(T)>=a)&(np.log10(T)<a+0.1)
            line+=f' {nm}:{(dk[m].min() if m.any() else np.nan):7.1f}(n{m.sum():2d})'
        print(line)
# good set
g=dk<30
print('dk<30 n=',g.sum())
for c in ['mbh','S2','S5','S10','S20','T2','T5','T10','T20','ms','rs','ml']:
    x=np.array(d[c])[g]; print(f'  {c}: min {x.min():.3g} med {np.median(x):.3g} max {x.max():.3g}')
z=np.load(f'{S}/pocomc_336_free_kin/pocomc_posterior.npz',allow_pickle=True)
print(z['names'])
X=z['samples']; w=z['weights']/z['weights'].sum()
def wcorr(a,b):
    ma=(w*a).sum(); mb_=(w*b).sum(); return (w*(a-ma)*(b-mb_)).sum()/np.sqrt((w*(a-ma)**2).sum()*(w*(b-mb_)**2).sum())
names=list(z['names'])
C=np.array([[wcorr(X[:,i],X[:,j]) for j in range(X.shape[1])] for i in range(X.shape[1])])
np.set_printoptions(precision=2,suppress=True,linewidth=200); print(C)
