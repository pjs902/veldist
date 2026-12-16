
import pandas as pd, numpy as np
from astropy.table import Table
pd.set_option('display.width',250); pd.set_option('display.max_columns',40); pd.set_option('display.max_rows',300)
D='/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4mge/input/NGC5139_perstar_dr4mge_xeast'; D2='/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std'

r=pd.read_csv('rvs_in.csv'); m=pd.read_csv('muse_all.csv'); a=pd.read_csv('apogee_n5139.csv')

from astropy.coordinates import SkyCoord; import astropy.units as u
f=Table.read('lvm.fits').to_pandas(); c=(f.los_raw_velocities-f.los_relative_velocities); print('LVM raw-rel const',c.min(),c.max(),'| perspective corr (rel - persp) med',(f.los_relative_velocities-f.los_velocity_perspective_corrected).median())
print('LVM v_mean_peter-(rel?) first rows', f[['los_raw_velocities','v_mean_peter','v_mean_muse']].head(3).values.tolist())
# centre
ra0,de0=201.69683,-47.47969   # AvdM10 (13:26:47.24 -47:28:46.9)
def xy(ra,de):
    x=(ra-ra0)*np.cos(np.radians(de0))*3600; y=(de-de0)*3600; return x,y   # x-East, tangent approx ok at <1 deg
r['xe'],r['yn']=xy(r.RAdeg,r.DEdeg); print('RVS keep extents xE',r[r.keep].xe.min(),r[r.keep].xe.max(),'yN',r[r.keep].yn.min(),r[r.keep].yn.max())
print('pack aperture x [-2760,2940] y [-3360,2340]; mirrored x would be [-2940,2760]')
def dip(x,y,v,w=None):
    A=np.c_[x,y,np.ones(len(x))]; w=np.ones(len(x)) if w is None else w
    s=np.sqrt(w); co=np.linalg.lstsq(A*s[:,None],v*s,rcond=None)[0]; return co, np.degrees(np.arctan2(co[1],co[0]))%360
k=r[r.keep&(r.R<15)]; co,th=dip(k.xe.values,k.yn.values,k.RVel.values); print('RVS stars (x-East from RA/Dec, R<15) grad km/s/arcsec',co[:2],'theta_maj',round(th,1),'expected 345.7; v0',co[2])
mh=m[(m.selection_hq_los==1)&m.RAdeg.notna()].copy(); mh['xe'],mh['yn']=xy(mh.RAdeg,mh.DEdeg); co,th=dip(mh.xe.values,mh.yn.values,mh.RVel.values); print('MUSE HQ stars grad',co[:2],'theta_maj',round(th,1),'v0',co[2],'n',len(mh))
p=Table.read('rvs_veldist_kinematics.ecsv').to_pandas(); co,th=dip(p.xbin.values,p.ybin.values,p.v.values,w=1/(p.sigma.values**2/p.bin_flux.values)); print('RVS PACK bins theta_maj',round(th,1),co[:2],'v0',co[2])
q=Table.read('ad_muse.ecsv').to_pandas(); co,th=dip(q.xbin.values,q.ybin.values,q.v.values); print('MUSE PACK bins theta_maj',round(th,1),co[:2],'v0',co[2])
l=Table.read('ad_lvm.ecsv').to_pandas(); co,th=dip(l.x.values,l.y.values,l.v.values); print('LVM PACK bins theta_maj',round(th,1),co[:2],'v0',co[2])
# RVS pack bins at R>~15' for rotation too
p['R']=np.hypot(p.xbin,p.ybin)/60; q['R']=np.hypot(q.xbin,q.ybin)/60; l['R']=np.hypot(l.x,l.y)/60
for nm,t in (('RVS',p),('MUSE',q),('LVM',l)): print(nm,len(t),'R arcmin pctl 0/10/50/90/100',np.percentile(t.R,[0,10,50,90,100]).round(2))
