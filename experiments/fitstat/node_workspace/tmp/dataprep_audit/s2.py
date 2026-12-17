
import numpy as np, glob, os, sys
from astropy.table import Table
P=sys.argv[1]; os.chdir(P)
def binsdat(f):
    L=open(f).read().split()
    n=int(L[1]); a=np.array(L[2:2+n],int); return a
for f in sorted(glob.glob('*bins.dat')):
    a=binsdat(f); u=np.unique(a); print(f,'npix',a.size,'nbins(>0)',(u>0).sum(),'max',u.max(),'n_unused_pix',(a==0).sum())
for f in ['mge.ecsv','mge_sbh_cmc5e3.ecsv']:
    t=Table.read(f,format='ascii.ecsv'); print('==',f); print('\n'.join(t.meta.get('comments',[]))); print(t)
t=Table.read('lvm_kins.ecsv',format='ascii.ecsv')
print('LVM cols',t.colnames)
for c in ['v','dv','sigma','dsigma','h3','dh3','h4','dh4','Nstars','x','y']:
    print(c, np.percentile(t[c],[0,5,50,95,100]).round(3))
print('dsigma==100 rows',(np.array(t['dsigma'])>=99).sum(), 'dh3 vals',np.unique(t['dh3'])[:5],'dh4',np.unique(t['dh4'])[:5])
print('vmean LVM',np.mean(t['v']), 'r range', np.percentile(np.hypot(t['x'],t['y']),[0,50,100]))
for f in ['veldist_kinematics.ecsv','rvs_veldist_kinematics.ecsv']:
    t=Table.read(f,format='ascii.ecsv'); print('==',f,len(t)); print({k:(v if not isinstance(v,list) or len(v)<6 else (len(v),v[0],v[-1])) for k,v in t.meta.items()})
    lc=[c for c in t.colnames if c.startswith('losvd_')]; L=np.array([t[c] for c in lc]).T
    dl=np.array([t['d'+c] for c in lc]).T
    print(' ncell',len(lc),'sum per bin pct',np.percentile(L.sum(1),[0,50,100]).round(4),'min dlosvd',dl.min(),'bin_flux pct',np.percentile(t['bin_flux'],[0,50,100]))
    print(' v pct',np.percentile(t['v'],[0,50,100]).round(2),'sigma pct',np.percentile(t['sigma'],[0,50,100]).round(2))
    print(' r pct',np.percentile(np.hypot(t['xbin'],t['ybin']),[0,50,100]).round(1), 'other cols',[c for c in t.colnames if not c.startswith(('losvd','dlosvd'))])
for f in ['hst_veldist_pm_2dhist.npz','gaia_veldist_pm_2dhist.npz']:
    z=np.load(f); H=z['PM_2dhist']; S=z['PM_2dhist_sigma']
    s=H.reshape(len(H),-1).sum(1); print('==',f,'sum/bin pct',np.percentile(s,[0,5,50,100]).round(4),'nstar pct',np.percentile(z['nstarbin'],[0,5,50,100]),'min sigma',S.min(),'sigma/H at min H', 'r pct',np.percentile(np.hypot(z['xbin'],z['ybin']),[0,50,100]).round(1))
    print(' binID range',z['binID_dynamite'].min(),z['binID_dynamite'].max(),'K',H.shape[1],'h',2*float(z['vxrange'])/H.shape[1])
    # edge mass: fraction in outer ring of cells
    e=H.copy(); e[:,1:-1,1:-1]=0; print(' edge-cell mass pct',np.percentile(e.reshape(len(H),-1).sum(1),[50,95,100]).round(4))
