
import pandas as pd, numpy as np
from astropy.table import Table
pd.set_option('display.width',250); pd.set_option('display.max_columns',40); pd.set_option('display.max_rows',300)
D='/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4mge/input/NGC5139_perstar_dr4mge_xeast'; D2='/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std'

t=Table.read('rvs_veldist_kinematics.ecsv'); print('binID_dynamite',t['binID_dynamite'].min(),t['binID_dynamite'].max(), 'flux=N stars',t['bin_flux'].sum())
L=np.array([[t[f'losvd_{i}'][j] for i in range(26)] for j in range(len(t))]); dL=np.array([[t[f'dlosvd_{i}'][j] for i in range(26)] for j in range(len(t))])
print('sum losvd per bin median/min/max',np.median(L.sum(1)).round(3),L.sum(1).min().round(3),L.sum(1).max().round(3))
print('edge-bin mass (first+last) per bin: max %.4f median %.5f'%((L[:,0]+L[:,-1]).max(),np.median(L[:,0]+L[:,-1])), 'min dlosvd',dL.min())
dv=t.meta['dv']; vc=np.array(t.meta['vcent'])
mean=(L*vc).sum(1)/L.sum(1); sg=np.sqrt((L*vc**2).sum(1)/L.sum(1)-mean**2)
print('hist-moment mean vs pack v: max|diff| %.2f; sigma vs pack sigma: max|diff| %.2f median %.2f'%(np.abs(mean-t['v']).max(),np.abs(sg-t['sigma']).max(),np.median(sg-t['sigma'])))
q=Table.read('ad_muse.ecsv'); vcq=np.array(q.meta['vcent']); Lq=np.array([[q[f'losvd_{i}'][j] for i in range(21)] for j in range(len(q))]); print('MUSE sums median',np.median(Lq.sum(1)).round(3),'MUSE edge mass max %.4f'%((Lq[:,0]+Lq[:,-1]).max()))
mq=(Lq*vcq).sum(1)/Lq.sum(1); print('MUSE hist-mean vs pack v max diff %.2f; v range %.1f..%.1f'%(np.abs(mq-q['v']).max(),q['v'].min(),q['v'].max()))
# bins.dat
txt=open('rvs_veldist_bins.dat').read().splitlines(); n=int(txt[1]); ids=np.array(' '.join(txt[2:]).split(),int); print('bins.dat npix',n,len(ids),'unique',np.unique(ids)[:5],np.unique(ids).max(),'pix per bin min/med/max',np.bincount(ids[ids>0])[1:].min(),np.median(np.bincount(ids[ids>0])[1:]),np.bincount(ids[ids>0])[1:].max())
