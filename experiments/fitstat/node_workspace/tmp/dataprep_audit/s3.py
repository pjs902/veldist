
import numpy as np, os, sys
from astropy.table import Table
P=sys.argv[1]; T=sys.argv[2]
def binsdat(f):
    L=open(f).read().split(); n=int(L[1]); return np.array(L[2:2+n],int)
def ap(f):
    L=[l.split() for l in open(f).read().strip().split('\n')[1:]]
    return dict(x0=float(L[0][0]),y0=float(L[0][1]),wx=float(L[1][0]),wy=float(L[1][1]),ang=float(L[2][0]),nx=int(L[3][0]),ny=int(L[3][1]))
g=np.load(P+'/hst_veldist_pm_2dhist.npz'); a=np.load(T+'/hst_addback_input_xeast.npz'); w=np.load(T+'/hst_dataprep_root_nov5_xwest.npz')
print('HST grid',g['PM_2dhist'].shape,'addback_input_xeast',a['PM_2dhist'].shape,'root nov5 (xwest)',w['PM_2dhist'].shape)
if a['PM_2dhist'].shape==g['PM_2dhist'].shape:
    print(' max|grid-addback_input_xeast| hist',np.abs(g['PM_2dhist']-a['PM_2dhist']).max(),'sigma',np.abs(g['PM_2dhist_sigma']-a['PM_2dhist_sigma']).max(), 'nstar eq',np.array_equal(g['nstarbin'],a['nstarbin']))
print(' root nov5 vs grid nstar sums', w['nstarbin'].sum(), g['nstarbin'].sum())
# parity of per-star rows
def parity(z,name):
    H=z['PM_2dhist']; K=H.shape[1]; ip=z['PM_star_indptr']; c=z['PM_star_cell']; m=z['PM_star_mass'].astype(float); apid=z['PM_star_aperture']
    star_of=np.repeat(np.arange(len(ip)-1), np.diff(ip)); aps=apid[star_of]
    A=len(H); W=np.bincount(aps,weights=m,minlength=A)
    for lay in ['i1=c//K,i2=c%K','i1=c%K,i2=c//K']:
        i1,i2=(c//K,c%K) if lay.startswith('i1=c//K') else (c%K,c//K)
        s1=np.bincount(aps,weights=m*i1,minlength=A)/W; s2=np.bincount(aps,weights=m*i2,minlength=A)/W
        idx=np.arange(K); h1=(H.sum(2)*idx).sum(1)/H.sum((1,2)); h2=(H.sum(1)*idx).sum(1)/H.sum((1,2))
        print(name,lay,'corr(star,hist) axis1 %.3f axis2 %.3f'%(np.corrcoef(s1,h1)[0,1],np.corrcoef(s2,h2)[0,1]), 'mean|d2| %.3f'%np.abs(s2-h2).mean(), 'aperture idx base', apid.min(), apid.max())
parity(g,'HST'); parity(np.load(P+'/gaia_veldist_pm_2dhist.npz'),'Gaia')
# footprint overlaps in aperture coordinates (all packs share angle 14.3)
def pix(name):
    A=ap(P+f'/{name}_aperture.dat'); b=binsdat(P+f'/{name}_bins.dat')
    dx=A['wx']/A['nx']; dy=A['wy']/A['ny']
    xc=A['x0']+(np.arange(A['nx'])+0.5)*dx; yc=A['y0']+(np.arange(A['ny'])+0.5)*dy
    X,Y=np.meshgrid(xc,yc,indexing='xy')  # x fastest in file
    return X.ravel(),Y.ravel(),b,A
for name in ['hst_veldist','gaia_veldist','veldist','lvm','rvs_veldist']:
    X,Y,b,A=pix(name); m=b>0; R=np.hypot(X[m],Y[m]); print(name,'pix',A['wx']/A['nx'],'active r range %.0f-%.0f'%(R.min(),R.max()),'box x %.0f..%.0f y %.0f..%.0f'%(A['x0'],A['x0']+A['wx'],A['y0'],A['y0']+A['wy']))
Xh,Yh,bh,Ah=pix('hst_veldist'); hb=np.zeros(1);
def inside_active(X,Y,name):
    Xa,Ya,ba,A=pix(name); dx=A['wx']/A['nx']; dy=A['wy']/A['ny']
    ix=np.floor((X-A['x0'])/dx).astype(int); iy=np.floor((Y-A['y0'])/dy).astype(int)
    ok=(ix>=0)&(ix<A['nx'])&(iy>=0)&(iy<A['ny']); out=np.zeros(len(X),bool)
    out[ok]=ba[iy[ok]*A['nx']+ix[ok]]>0; return out
Xg,Yg,bg,Ag=pix('gaia_veldist'); gin=(bg>0)&inside_active(Xg,Yg,'hst_veldist')
zg=np.load(P+'/gaia_veldist_pm_2dhist.npz'); npix=np.bincount(bg,minlength=70)[1:]; ov=np.bincount(bg[gin],minlength=70)[1:]
print('Gaia pixels inside active HST pixels:',gin.sum(),'of',(bg>0).sum(),'; Gaia bins touched',(ov>0).sum(),'; star-weighted overlap ~',round(float((zg['nstarbin']*ov/npix).sum())),'of',zg['nstarbin'].sum())
Xl,Yl,bl,Al=pix('lvm'); lin=(bl>0)&inside_active(Xl,Yl,'rvs_veldist'); print('LVM pixels inside active RVS pixels',lin.sum(),'of',(bl>0).sum(),'LVM bins touched',len(np.unique(bl[lin])))
lin2=(bl>0)&inside_active(Xl,Yl,'veldist'); print('LVM pixels inside active MUSE pixels',lin2.sum())
Xm,Ym,bm,Am=pix('veldist'); min_=(bm>0)&inside_active(Xm,Ym,'hst_veldist'); print('MUSE pix inside HST active',min_.sum(),'of',(bm>0).sum())
# MGE comparison
D=5494.; pc=D/206264.806
def L_enc(t,R):
    I=np.array(t['I'],float); s=np.array(t['sigma'],float); q=np.array(t['q'],float)
    return np.sum(2*np.pi*I*(s*pc)**2*q*(1-np.exp(-R**2/(2*s**2*q))))  # rough circular aperture
f2=Table.read(P+'/mge.ecsv',format='ascii.ecsv'); d4=Table.read(T+'/mge_dr4_refit_adopted.ecsv',format='ascii.ecsv')
for R in [2,5,10,20,50,100,300,3000]:
    a1,a2=L_enc(f2,R),L_enc(d4,R); print('MGE L(<%5d") floor2 %.4g  dr4refit %.4g  ratio %.4f'%(R,a1,a2,a1/a2))
# perspective rotation in LOS: dv = K * (mu_E x_E + mu_N y_N)/206265, x in arcsec (pack is x-East, y-North sky offsets)
K=4.740470*5.494; muE,muN=-3.2490,-6.7217
for f in ['rvs_veldist_kinematics.ecsv','veldist_kinematics.ecsv']:
    t=Table.read(P+'/'+f,format='ascii.ecsv'); x,y=np.array(t['xbin']),np.array(t['ybin'])
    dv=K*(muE*x+muN*y)/206264.806
    print(f,'persp dv range %.2f..%.2f km/s, rms %.2f; bin v range %.2f..%.2f'%(dv.min(),dv.max(),dv.std(),np.min(t['v']),np.max(t['v'])))
t=Table.read(P+'/lvm_kins.ecsv',format='ascii.ecsv'); x,y=np.array(t['x']),np.array(t['y'])
dv=K*(muE*x+muN*y)/206264.806; print('LVM (x,y as written) persp dv range %.2f..%.2f, rms %.2f; median dv(err) %.2f'%(dv.min(),dv.max(),dv.std(),np.median(t['dv'])))
# Does LVM v already contain or lack this pattern? regress v on dv_persp and on the major-axis rotation pattern
A=np.column_stack([np.ones(len(x)),dv, x, y]); c=np.linalg.lstsq(A/np.array(t['dv'])[:,None],np.array(t['v'])/np.array(t['dv']),rcond=None)[0]; print('LVM v ~ a + b*dv_persp + c x + d y : (collinear w/ c,d) coef',c.round(3))
# shot noise
N=np.array(t['Nstars']); dve=np.sqrt(np.array(t['dv'])**2+5.4**2/N); print('LVM dv median %.2f -> with 5.4/sqrt(N) term median %.2f; weight ratio median %.3f'%(np.median(t['dv']),np.median(dve),np.median((np.array(t['dv'])/dve)**2)))
