
import pandas as pd, numpy as np
from astropy.table import Table
pd.set_option('display.width',250); pd.set_option('display.max_columns',40); pd.set_option('display.max_rows',300)
D='/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4mge/input/NGC5139_perstar_dr4mge_xeast'; D2='/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std'

t=Table.read('lvm.fits'); print(len(t))
for c in ['dx','dy','x','y','r','theta','v_mean_muse','v_mean_peter','v_mean_peter_err','v_mean_muse_err','los_velocity_perspective_corrected','voronoi_id','vorbin_n','bad_flag','los_raw_velocities','los_relative_velocities']:
    a=np.asarray(t[c]); 
    try: print(c,a.dtype,np.nanmin(a),np.nanmedian(a),np.nanmax(a), a[:3])
    except Exception as e: print(c,a[:2])
v=Table.read('ad_lvm.ecsv').to_pandas(); print(v[['v','dv','x','y','Nstars']].describe())
print('pack v mean',v.v.mean(), 'median',v.v.median(), 'weighted', np.average(v.v,weights=1/v.dv**2))
