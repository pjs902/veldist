
import numpy as np, json, sys
from astropy.io import fits
from scipy.optimize import minimize
SP=sys.argv[1]
D='/Users/pesmith/research/fast-stars/bella_fitting/astrometry.fits'
RA0,DE0=201.696833,-47.479569; KMS=4.74047*5.494
a=fits.open(D,memmap=True)[1].data
col=lambda c: np.asarray(a[c],dtype=np.float64)
ra,de=np.radians(col('RA')),np.radians(col('DEC')); r0,d0=np.radians(RA0),np.radians(DE0)
xE=np.cos(de)*np.sin(ra-r0)*206264.806
yN=(np.sin(de)*np.cos(d0)-np.cos(de)*np.sin(d0)*np.cos(ra-r0))*206264.806
R=np.hypot(xE,yN)
hq=np.load(SP+'/node/hst_hq_mask.npy')
# use uncorrected PMs for the relaxed sample (Haeberle fast-star convention) and corrected ones too
pmE=col('pmra_corrected')*KMS; pmN=col('pmdec_corrected')*KMS
eE=col('pmra_corrected_err')*KMS; eN=col('pmdec_corrected_err')*KMS
pmx,pmy,ex,ey=(col(c) for c in ('pmra','pmdec','pmra_err','pmdec_err'))
nf,nu,base=col('nfound'),col('nused'),col('baseline'); c2x,c2y=col('chi2x'),col('chi2y')
with np.errstate(invalid='ignore',divide='ignore'):
    qa=((nu>=20)&(base>=20)&((nf-nu)/nf<0.15)&(ex<0.194)&(ey<0.194)&(c2x<10)&(c2y<10)&np.isfinite(pmx)&np.isfinite(pmy))
exi,eyi=ex*np.sqrt(np.maximum(c2x,1)),ey*np.sqrt(np.maximum(c2y,1))
out={'units_check':dict(med_pmra_err_raw=float(np.nanmedian(ex[R<30])),med_pmra_corr_err=float(np.nanmedian(eE[(R<30)&hq])/KMS))}
def ml(v,e):
    v=v-np.median(v)
    def nll(p):
        m,ls=p; s2=np.exp(2*ls)+e**2
        return 0.5*np.sum((v-m)**2/s2+np.log(s2))
    r=minimize(nll,[0,np.log(np.std(v))],method='Nelder-Mead',options={'xatol':1e-6,'fatol':1e-7})
    s=np.exp(r.x[1]); s2=s**2+e**2
    return s, s/np.sqrt(np.sum(2*s**4/s2**2))
def ring_sigma(m,vE,vN,eEx,eNx):
    ur,ut=xE[m]/R[m],yN[m]/R[m]
    vR=vE[m]*ur+vN[m]*ut; vT=-vE[m]*ut+vN[m]*ur
    eR=np.sqrt((eEx[m]*ur)**2+(eNx[m]*ut)**2); eT=np.sqrt((eEx[m]*ut)**2+(eNx[m]*ur)**2)
    a_,da=ml(vR,eR); b_,db=ml(vT,eT); s=np.sqrt((a_**2+b_**2)/2)
    return round(s,2), round(0.5*np.hypot(da*a_,db*b_)/s,2), int(m.sum())
# hq retention vs speed
v=np.hypot(pmE,pmN); fin=np.isfinite(v)&qa
ret=[]
for a0,a1 in [(0,10),(10,30),(30,100)]:
    m=fin&(R>=a0)&(R<a1)
    for v0,v1 in [(0,20),(20,40),(40,60),(60,200)]:
        mm=m&(v>=v0)&(v<v1)
        ret.append(dict(R=f'{a0}-{a1}',v=f'{v0}-{v1}',N=int(mm.sum()),hq_frac=round(float(hq[mm].mean()),3) if mm.sum() else None))
out['hq_retention_vs_speed (within Haeberle qa sample)']=ret
rows=[]
for a0,a1 in [(0,3),(3,5),(5,7.5),(7.5,10),(10,13),(13,20),(20,30),(30,50)]:
    m=(R>=a0)&(R<a1)
    r1=ring_sigma(m&hq,pmE,pmN,eE,eN)
    r2=ring_sigma(m&qa&np.isfinite(pmE)&np.isfinite(eE),pmE,pmN,eE,eN)
    r3=ring_sigma(m&qa,pmx*KMS,pmy*KMS,exi*KMS,eyi*KMS)
    rows.append(dict(r=f'{a0}-{a1}',hq=r1,qa_corrected=r2,qa_uncorr_inflated=r3))
out['rings_selection']=rows
json.dump(out,open(SP+'/selection.json','w'),indent=1)
print(json.dumps(out))
