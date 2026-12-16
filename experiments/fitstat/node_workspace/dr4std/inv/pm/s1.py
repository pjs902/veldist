
import numpy as np,sys
sys.path.insert(0,'/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/inv/pm/')
B='/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/'
P4=B+'dr4mge/input/NGC5139_perstar_dr4mge_xeast/'
P3=B+'prod/input/NGC5139_perstar_xeast/'
import dynamite_frame as df
print('check_datapack ->',df.check_datapack(P4))
def readbins(p):
    L=open(p).read().split('\n'); n=int(L[1]); v=np.array(' '.join(L[2:]).split(),int); assert len(v)==n,(len(v),n); return v
for tag,P in (('DR4',P4),('DR3',P3)):
    ap=[l.split() for l in open(P+'gaia_veldist_aperture.dat') if l.strip() and not l.startswith('#')]
    print(tag,'aperture',ap)
    b=readbins(P+'gaia_veldist_bins.dat'); z=np.load(P+'gaia_veldist_pm_2dhist.npz')
    ids=np.unique(b); print(tag,'bins ids',ids.min(),ids.max(),len(ids)-(0 in ids),'zero pix',(b==0).sum(),'nap',z['PM_2dhist'].shape[0],'ids consecutive',set(ids[ids>0])==set(range(1,z['PM_2dhist'].shape[0]+1)))
    nx,ny=int(ap[3][0]),int(ap[3][1]); x0,y0=float(ap[0][0]),float(ap[0][1]); dx=float(ap[1][0])/nx; dy=float(ap[1][1])/ny
    print(tag,'pixel',dx,dy,'sum',b.size,nx*ny)
    res={}
    for order in ('xfast','yfast'):
        g=b.reshape((ny,nx)) if order=='xfast' else b.reshape((nx,ny)).T  # g[iy,ix]
        X=x0+(np.arange(nx)+.5)*dx; Y=y0+(np.arange(ny)+.5)*dy
        XX,YY=np.meshgrid(X,Y)
        err=[]
        for k in range(1,z['PM_2dhist'].shape[0]+1):
            m=g==k
            err.append((XX[m].mean()-z['xbin'][k-1],YY[m].mean()-z['ybin'][k-1]))
        err=np.abs(np.array(err)); print(tag,order,'max |centroid-xbin|,|ybin| (arcsec)',err.max(0))
