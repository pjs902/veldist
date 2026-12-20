
import numpy as np, json
from astropy.table import Table
from scipy.special import erf
S='/private/tmp/claude-397689092/s/737329595387/scratchpad/imbh03'
PC=5494*4.8481368e-6
def gauss_menc(M, sig, r):
    x=r/sig; return M*(erf(x/np.sqrt(2))-np.sqrt(2/np.pi)*x*np.exp(-x*x/2))
sbh=Table.read(f'{S}/mge_sbh_cmc5e3.ecsv'); st=Table.read(f'{S}/mge.ecsv')
Msb=2*np.pi*sbh['I']*(sbh['sigma']*PC)**2   # q=1
Lst=2*np.pi*st['I']*(st['sigma']*PC)**2*st['q']
print('M0_sBH',Msb.sum(),'L_tot',Lst.sum())
R=np.array([2,5,10,13,20,50])
def menc_sbh(ms,rs,r): return sum(gauss_menc(m*ms,s*rs,r) for m,s in zip(Msb,sbh['sigma']))
def lenc(r): return sum(gauss_menc(l,s*q**(1/3),r) for l,s,q in zip(Lst,st['sigma'],st['q']))  # spherical approx: sigma_eff = sigma q^(1/3)
print('L(<r)',dict(zip(R,np.round([lenc(r) for r in R]))))
print('M0sBH(<r)',dict(zip(R,np.round([menc_sbh(1,1,r) for r in R]))))
t=Table.read(f'{S}/all_models.ecsv')
print(len(t), np.unique(t['which_iter'],return_counts=True))
t=t[t['all_done']]
def row(r):
    out=dict(it=int(r['which_iter']),mbh=r['m-bh'],ms=r['mscale-sbh'],rs=r['rscale-sbh'],ml=r['ml'],q=r['q-stars'],kin=r['kinchi2'])
    for rr in [2,5,10,20]:
        out[f'S{rr}']=menc_sbh(r['mscale-sbh'],r['rscale-sbh'],rr); out[f'*{rr}']=r['ml']*lenc(rr)
        out[f'T{rr}']=out[f'S{rr}']+out[f'*{rr}']+r['m-bh']
    return out
rows=[row(r) for r in t]

from astropy.table import Table as T
df=T(rows); df['dk']=df['kin']-df['kin'].min()
for c in df.colnames:
    if c[0] in 'S*T' or c in('mbh',): df[c].format='.0f'
for c in ['ms','rs']: df[c].format='.2f'
for c in ['ml','q']: df[c].format='.3f'
for c in ['kin','dk']: df[c].format='.1f'
df.write(f'{S}/df.ecsv',overwrite=True)
df.sort('kin'); df[:25].pprint_all()
print('iter28/29'); d2=df[df['it']>=28]; d2.sort('mbh'); d2.pprint_all()
