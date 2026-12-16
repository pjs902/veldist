import numpy as np, glob
W='/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/'
pairs={'seed4244 vs orig 007_008': (glob.glob(W+'noise/orblib_007_008_seed4244/NGC5139_output/models/*/datfil')[0], W+'gprun/NGC5139_output/models/orblib_007_008/datfil'),
       'logrp vs orig 007_008': (glob.glob(W+'noise/orblib_007_008_logrp/NGC5139_output/models/*/datfil')[0], W+'gprun/NGC5139_output/models/orblib_007_008/datfil'),
       'gold vs s1': ('/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/stretch/gold/NGC5139_output/models/orblib_007_012/datfil', '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/stretch/s1/NGC5139_output/models/orblib_001_001/datfil')}
for name,(a,b) in pairs.items():
    for f in ('orblib','orblibbox'):
        try:
            x=np.load(a+'/'+f+'_qgrid.dat.bz2.dens.npz')['density_3D']; y=np.load(b+'/'+f+'_qgrid.dat.bz2.dens.npz')['density_3D']
        except Exception as e: print(name,f,'missing',e); continue
        x=x.reshape(len(x),-1).astype(float); y=y.reshape(len(y),-1).astype(float)
        if x.shape!=y.shape: print(name,f,'shape',x.shape,y.shape); continue
        d=np.abs(x-y).sum(1)/np.maximum(y.sum(1),1e-30)
        print(f'{name:26s} {f:9s} L1 median {np.median(d):.4f} p90 {np.quantile(d,.9):.4f} chunk medians', [round(float(np.median(d[i:i+1250])),3) for i in range(0,len(d),1250)])
