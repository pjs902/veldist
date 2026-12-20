
import numpy as np, json
from astropy.table import Table
P='/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/pack_v2_gg_floor/'
z=np.load(P+'hst_veldist_pm_2dhist.npz',allow_pickle=True)
print('HSTkeys',list(z.keys()))
h=np.asarray(z['PM_2dhist'],float); k=h.shape[1]
vxr=float(z['vxrange']); vyr=float(z['vyrange']); print('vxr',vxr,vyr,'k',k, h.shape)
cx=np.linspace(-vxr,vxr,2*k+1)[1::2]; cy=np.linspace(-vyr,vyr,2*k+1)[1::2]; dh=cx[1]-cx[0]
w=h/h.sum(axis=(1,2),keepdims=True)
m1=(w*cx[None,:,None]).sum((1,2)); m2=(w*cy[None,None,:]).sum((1,2))
s1=np.sqrt((w*cx[None,:,None]**2).sum((1,2))-m1**2-dh**2/12); s2=np.sqrt((w*cy[None,None,:]**2).sum((1,2))-m2**2-dh**2/12)
edge=(w[:,0,:].sum(1)+w[:,-1,:].sum(1)+w[:,:,0].sum(1)+w[:,:,-1].sum(1))
xb=np.asarray(z['xbin'],float); yb=np.asarray(z['ybin'],float); R=np.hypot(xb,yb); n=np.asarray(z['nstarbin'])
toks=open(P+'hst_veldist_bins.dat').read().split(); ids=np.array(toks[2:],int)
npix=np.bincount(ids,minlength=len(xb)+1)[1:]
o=np.argsort(R)
print('apertures R<40: idx R xb yb npix area_arcsec2 Reff nstar s1 s2 m1 m2 edgemass')
for i in o:
  if R[i]>40: break
  print(i, round(R[i],2), round(xb[i],2), round(yb[i],2), npix[i], npix[i]*25, round(np.sqrt(npix[i]*25/np.pi),2), n[i], round(s1[i],2), round(s2[i],2), round(m1[i],2), round(m2[i],2), '%.2e'%edge[i])
print('ap x0 etc', open(P+'hst_veldist_aperture.dat').read())
# pixel map around centre
nx,ny=118,117
idm=ids.reshape(ny,nx)
lines=open(P+'hst_veldist_aperture.dat').read().split('\n')
x0,y0=map(float,lines[1].split()); 
ix0=int(np.floor((0-x0)/5)); iy0=int(np.floor((0-y0)/5))
print('centre pixel', ix0, iy0, 'pixel edges x', x0+5*ix0, x0+5*ix0+5, 'y', y0+5*iy0, y0+5*iy0+5)
print(idm[iy0-4:iy0+5, ix0-4:ix0+5])
# MUSE
t=Table.read(P+'veldist_kinematics.ecsv',format='ascii.ecsv')
print('MUSEcols', t.colnames[:12], 'meta keys', list(t.meta.keys()))
nv=int(t.meta['nvbins']); vc=np.asarray(t.meta['vcent'],float); dv=float(t.meta['dv'])
L=np.column_stack([np.asarray(t['losvd_%d'%j],float) for j in range(nv)]); L/=L.sum(1,keepdims=True)
mu=(L*vc).sum(1); sg=np.sqrt((L*vc**2).sum(1)-mu**2-dv**2/12)
xm=np.asarray(t['xbin'],float); ym=np.asarray(t['ybin'],float); Rm=np.hypot(xm,ym)
tm=open(P+'veldist_bins.dat').read().split(); idsm=np.array(tm[2:],int); npm=np.bincount(idsm,minlength=len(t)+1)[1:]
print('MUSE nv dv vrange', nv, dv, vc[0], vc[-1])
for i in np.argsort(Rm)[:12]:
  print('MUSE', i, round(Rm[i],1), npm[i], npm[i]*225, t['bin_flux'][i], round(mu[i],2), round(sg[i],2), '%.2e'%(L[i,0]+L[i,-1]))
print(open(P+'veldist_aperture.dat').read())
s=np.load('/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/pack_v2_gg_work/muse_xeast/veldist_kinematics_stars.npz',allow_pickle=True)
print('MUSEstars', {kk:np.shape(s[kk]) for kk in s.keys()})
