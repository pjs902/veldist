
import numpy as np, json, sys
from astropy.io import fits
from scipy.optimize import minimize
from scipy.interpolate import interp1d
SP=sys.argv[1]
B='/Users/pesmith/research/fast-stars/bella_fitting/'
RA0,DE0=201.696833,-47.479569; KMS=4.74047*5.494
a=fits.open(B+'astrometry.fits',memmap=True)[1].data
col=lambda c: np.asarray(a[c],dtype=np.float64)
ids=np.asarray(a['ID'])
ra,de=np.radians(col('RA')),np.radians(col('DEC')); r0,d0=np.radians(RA0),np.radians(DE0)
xE=np.cos(de)*np.sin(ra-r0)*206264.806
yN=(np.sin(de)*np.cos(d0)-np.cos(de)*np.sin(d0)*np.cos(ra-r0))*206264.806
R=np.hypot(xE,yN)
hq=np.load(SP+'/node/hst_hq_mask.npy')
pmx,pmy,ex,ey=(col(c) for c in ('pmra','pmdec','pmra_err','pmdec_err'))
pmE=col('pmra_corrected'); pmN=col('pmdec_corrected'); eE=col('pmra_corrected_err'); eN=col('pmdec_corrected_err')
nf,nu,base=col('nfound'),col('nused'),col('baseline'); c2x,c2y=col('chi2x'),col('chi2y')
with np.errstate(invalid='ignore',divide='ignore'):
    qa=((nu>=20)&(base>=20)&((nf-nu)/nf<0.15)&(ex<0.194)&(ey<0.194)&(c2x<10)&(c2y<10)&np.isfinite(pmx)&np.isfinite(pmy))
mag={}
for f in ('F606W','F814W'):
    p=fits.open(B+f'{f}_photometry.fits',memmap=True)[1].data
    pid=np.asarray(p['ID']); o=np.argsort(pid); k=np.searchsorted(pid,ids,sorter=o).clip(0,len(pid)-1); hit=pid[o[k]]==ids
    m=np.full(len(ids),np.nan); m[hit]=np.asarray(p['corrected_mag'],float)[o[k[hit]]]; mag[f]=m
L=np.loadtxt(B+'cmd_f606w_f814w_left.txt',delimiter=','); Rt=np.loadtxt(B+'cmd_f606w_f814w_right.txt',delimiter=',')
fl=interp1d(L[:,1],L[:,0],fill_value='extrapolate'); fr=interp1d(Rt[:,1],Rt[:,0],fill_value='extrapolate')
c_=mag['F606W']-mag['F814W']
with np.errstate(invalid='ignore'):
    cmd=(fl(mag['F606W'])<c_)&(c_<fr(mag['F606W']))&(mag['F606W']<24)&(mag['F606W']>16)
okc=np.isfinite(pmE)&np.isfinite(eE)&(eE>0)
QC=qa&cmd&okc
FAST=np.isin(ids,[532867,475236,1422379,476492,509644,476467,510061])
def ml(v,e):
    v=v-np.median(v)
    def nll(p):
        m,ls=p; s2=np.exp(2*ls)+e**2
        return 0.5*np.sum((v-m)**2/s2+np.log(s2))
    r=minimize(nll,[0,np.log(np.std(v))],method='Nelder-Mead',options={'xatol':1e-6,'fatol':1e-7})
    s=np.exp(r.x[1]); s2=s**2+e**2
    return s, s/np.sqrt(np.sum(2*s**4/s2**2))
def rs(m):
    ur,ut=xE[m]/R[m],yN[m]/R[m]
    vE,vN=pmE[m]*KMS,pmN[m]*KMS; eEx,eNx=eE[m]*KMS,eN[m]*KMS
    vR=vE*ur+vN*ut; vT=-vE*ut+vN*ur
    eR=np.sqrt((eEx*ur)**2+(eNx*ut)**2); eT=np.sqrt((eEx*ut)**2+(eNx*ur)**2)
    a_,da=ml(vR,eR); b_,db=ml(vT,eT); s=np.sqrt((a_**2+b_**2)/2)
    return [round(s,2), round(0.5*np.hypot(da*a_,db*b_)/s,2), int(m.sum())]
rows=[]
for a0,a1 in [(0,1.5),(1.5,3),(0,3),(3,5),(5,7.5),(7.5,10),(10,13),(13,20),(20,30),(30,50),(50,80)]:
    m=(R>=a0)&(R<a1)
    rows.append(dict(r=f'{a0}-{a1}',hq=rs(m&hq),qa_cmd=rs(m&QC),qa_cmd_nofast=rs(m&QC&~FAST),qa_cmd_and_hq=rs(m&QC&hq),qa_cmd_not_hq=rs(m&QC&~hq)))
out={'rings':rows,'fast_in_QC':int((QC&FAST).sum()),'N_QC_R<90':int((QC&(R<90)).sum())}
json.dump(out,open(SP+'/selection_cmd.json','w'),indent=1)
print(json.dumps(out))
