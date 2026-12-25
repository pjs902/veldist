
import numpy as np, json, sys
from astropy.io import fits
from scipy.optimize import minimize
SP=sys.argv[1]
D='/Users/pesmith/research/fast-stars/bella_fitting/astrometry.fits'
RA0,DE0=201.696833,-47.479569
KMS=4.74047*5.494
a=fits.open(D,memmap=True)[1].data
col=lambda c: np.asarray(a[c],dtype=np.float64)
ids=np.asarray(a['ID'])
ra,de=np.radians(col('RA')),np.radians(col('DEC')); r0,d0=np.radians(RA0),np.radians(DE0)
xE=np.cos(de)*np.sin(ra-r0)*206264.806
yN=(np.sin(de)*np.cos(d0)-np.cos(de)*np.sin(d0)*np.cos(ra-r0))*206264.806
hq=np.load(SP+'/node/hst_hq_mask.npy')
pmE=col('pmra_corrected')*KMS; pmN=col('pmdec_corrected')*KMS
eE=col('pmra_corrected_err')*KMS; eN=col('pmdec_corrected_err')*KMS
eEr=col('pmra_err')*KMS
c2x=col('chi2x'); ncs=col('n_correction_stars'); rmx=col('rmax_correction_stars')
out={}
pa=np.radians(104.3); ux,uy=-np.sin(pa),np.cos(pa)
pm1=(ux*(-pmE)+uy*pmN); pm2=(-uy*(-pmE)+ux*pmN)
GRID=82.80638794003434
def ml(v,e):
    v=v-np.median(v)
    def nll(p):
        m,ls=p; s2=np.exp(2*ls)+e**2
        return 0.5*np.sum((v-m)**2/s2+np.log(s2))
    r=minimize(nll,[0,np.log(np.std(v))],method='Nelder-Mead',options={'xatol':1e-6,'fatol':1e-7})
    s=np.exp(r.x[1]); s2=s**2+e**2
    return s, s/np.sqrt(np.sum(2*s**4/s2**2))
def mlclip(v,e,k=3.0):
    keep=np.ones(len(v),bool)
    for _ in range(10):
        s,_e=ml(v[keep],e[keep]); m=np.median(v[keep])
        nk=np.abs(v-m)<k*np.sqrt(s**2+e**2)
        if (nk==keep).all(): break
        keep=nk
    return s,_e,int((~keep).sum())
centres={'AvdM10':(0.0,0.0),'HB26':(0.05,0.44),'H24mcmc':(0.647,0.417)}
rings=[(0,1),(1,2),(2,3),(3,5),(5,7.5),(7.5,10),(10,13),(13,20),(20,30),(30,50),(50,80),(80,120)]
for cn,(cx,cy) in centres.items():
    dx,dy=xE-cx,yN-cy; R=np.hypot(dx,dy)
    ur,ut=dx/np.maximum(R,1e-9),dy/np.maximum(R,1e-9)
    vR=pmE*ur+pmN*ut; vT=-pmE*ut+pmN*ur
    eR=np.sqrt((eE*ur)**2+(eN*ut)**2); eT=np.sqrt((eE*ut)**2+(eN*ur)**2)
    rows=[]
    for a0,a1 in rings:
        m=hq&(R>=a0)&(R<a1); n=int(m.sum())
        sR,dR=ml(vR[m],eR[m]); sT,dT=ml(vT[m],eT[m])
        s1d=np.sqrt((sR**2+sT**2)/2); d1d=0.5*np.hypot(dR*sR,dT*sT)/s1d
        g=m&(np.abs(pm1)<GRID)&(np.abs(pm2)<GRID)
        sRg,_=ml(vR[g],eR[g]); sTg,_=ml(vT[g],eT[g]); s1g=np.sqrt((sRg**2+sTg**2)/2)
        cR,_,nR=mlclip(vR[m],eR[m]); cT,_,nT=mlclip(vT[m],eT[m]); s1c=np.sqrt((cR**2+cT**2)/2)
        sc={}
        for f in (0.8,1.2):
            a_,_=ml(vR[m],f*eR[m]); b_,_=ml(vT[m],f*eT[m]); sc[f]=np.sqrt((a_**2+b_**2)/2)
        rows.append(dict(r=f'{a0}-{a1}',N=n,dens=round(n/(np.pi*(a1**2-a0**2)),2),med_e=round(float(np.median(np.hypot(eR[m],eT[m])/np.sqrt(2))),2),
            sR=round(sR,2),sT=round(sT,2),s1d=round(s1d,2),ds1d=round(d1d,2),gridcut=round(s1g,2),n_off=int((m&~g).sum()),
            clip3=round(s1c,2),n_clip=nR+nT,e08=round(sc[0.8],2),e12=round(sc[1.2],2)))
    out[cn]=rows
FAST=dict(A=532867,B=475236,C=1422379,D=476492,E=509644,F=476467,G=510061)
fs={}
for k,i in FAST.items():
    j=np.nonzero(ids==i)[0]
    if len(j)==0: fs[k]='missing'; continue
    j=j[0]
    fs[k]=dict(R=round(float(np.hypot(xE[j],yN[j])),2),hq=bool(hq[j]),pm1=round(float(pm1[j]),1),pm2=round(float(pm2[j]),1),v2d=round(float(np.hypot(pmE[j],pmN[j])),1),
       ongrid=bool(abs(pm1[j])<GRID and abs(pm2[j])<GRID), e=round(float(eE[j]),1))
out['fast']=fs
R0=np.hypot(xE,yN)
for lim in (10,20,50):
    m=hq&(R0<lim); og=m&~((np.abs(pm1)<GRID)&(np.abs(pm2)<GRID))
    out[f'offgrid_R<{lim}']=dict(N=int(m.sum()),off=int(og.sum()),ids=[int(x) for x in ids[og][:20]], v=[round(float(x),1) for x in np.hypot(pmE,pmN)[og][:20]])
m=(R0<15)&np.isfinite(pmE)
out['hq_frac_R<15']=dict(all=int(m.sum()),hq=int((m&hq).sum()))
er=[]
for a0,a1 in [(0,5),(5,13),(13,30),(30,100),(100,300)]:
    m=hq&(R0>=a0)&(R0<a1)
    er.append(dict(r=(a0,a1),med_eE=round(float(np.median(eE[m])),2),med_eE_raw=round(float(np.median(eEr[m])),2),med_chi2x=round(float(np.median(c2x[m])),2),
      frac_chi2gt2=round(float(np.mean(c2x[m]>2)),3),med_ncorr=float(np.median(ncs[m])),med_rmaxcorr=round(float(np.median(rmx[m])),1)))
out['errors']=er
sel=hq&(R0<400)
np.savez(SP+'/hq_centre.npz',ids=ids[sel],xE=xE[sel],yN=yN[sel],pmE=pmE[sel],pmN=pmN[sel],eE=eE[sel],eN=eN[sel],pm1=pm1[sel],pm2=pm2[sel])
json.dump(out,open(SP+'/ring_profile.json','w'),indent=1)
print(json.dumps(out))
