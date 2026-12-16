
import pandas as pd, numpy as np
from astropy.table import Table
pd.set_option('display.width',250); pd.set_option('display.max_columns',40); pd.set_option('display.max_rows',300)
D='/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4mge/input/NGC5139_perstar_dr4mge_xeast'; D2='/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std'

f=Table.read('lvm.fits').to_pandas()
g=f.groupby('voronoi_id').agg(x=('x','mean'),y=('y','mean'),vp=('v_mean_peter','first'),vm=('v_mean_muse','first'),n=('x','size'),vor_n=('vorbin_n','first'),bad=('bad_flag','first')).reset_index()
print(len(g), g.bad.sum()); 
p=Table.read('ad_lvm.ecsv').to_pandas()
from scipy.spatial import cKDTree
for sx in (1,-1):
    t=cKDTree(np.c_[sx*g.x,g.y]); d,i=t.query(np.c_[p.x,p.y]); print('sx',sx,'median match dist',np.median(d),'n<30',(d<30).sum())
    q=g.iloc[i]; 
    for col in ['vp','vm']:
        dd=(p.v.values-q[col].values); ok=(d<30)&np.isfinite(dd); print('  ',col,'offset pack-fit median',np.nanmedian(dd[ok]),'sd',np.nanstd(dd[ok]),'n',ok.sum())
print('fit vp median',g.vp.median(),'mean',g.vp.mean(),'vm median',g.vm.median())
