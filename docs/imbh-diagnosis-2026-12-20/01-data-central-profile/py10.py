
import numpy as np, json, sys
from astropy.io import fits
from scipy.optimize import minimize
from scipy.special import erf
from scipy.integrate import quad
SP=sys.argv[1]
z=np.load(SP+'/hq_centre.npz')
xE,yN,pmE,pmN,eE,eN=(z[k] for k in ('xE','yN','pmE','pmN','eE','eN'))
out={}
def ml(v,e):
    v=v-np.median(v)
    def nll(p):
        m,ls=p; s2=np.exp(2*ls)+e**2
        return 0.5*np.sum((v-m)**2/s2+np.log(s2))
    r=minimize(nll,[0,np.log(np.std(v))],method='Nelder-Mead',options={'xatol':1e-6,'fatol':1e-7})
    s=np.exp(r.x[1]); s2=s**2+e**2
    return s, s/np.sqrt(np.sum(2*s**4/s2**2))
# aperture mapping
toks=open(SP+'/node/hst_veldist_bins.dat').read().split(); ids=np.array(toks[2:],int).reshape(117,118)
x0,y0=-300.,-275.
known={9:519,4:455,67:426,24:376,254:331,30:487,199:420,18:435,1:417}
for sgn in (1,-1):
    ix=np.floor((sgn*xE-x0)/5).astype(int); iy=np.floor((yN-y0)/5).astype(int)
    ok=(ix>=0)&(ix<118)&(iy>=0)&(iy<117)
    ap=np.full(len(xE),-1); ap[ok]=ids[iy[ok],ix[ok]]-1
    cnt={k:int((ap==k).sum()) for k in known}
    out[f'map_sgn{sgn}']=cnt
    if all(abs(cnt[k]-v)<=2 for k,v in known.items()): AP=ap; out['map_ok']=sgn
# star-level sigma per inner aperture (pm1/pm2 frame), compare with pack
pm1,pm2=z['pm1'],z['pm2']
pa=np.radians(104.3); ux,uy=-np.sin(pa),np.cos(pa)
c11,c22=eE**2,eN**2
e1=np.sqrt(ux**2*c11+uy**2*c22); e2=np.sqrt(uy**2*c11+ux**2*c22)
pack={9:(21.27,21.33),4:(20.68,20.87),67:(20.54,20.22),24:(19.92,20.67),254:(20.54,20.79),30:(21.08,19.41),199:(20.38,19.91),18:(20.38,20.02),1:(20.9,19.23)}
ap_rows=[]
for k,(p1,p2) in pack.items():
    m=AP==k
    s1,d1=ml(pm1[m],e1[m]); s2,d2=ml(pm2[m],e2[m])
    R=np.hypot(xE[m],yN[m])
    ap_rows.append(dict(ap=k,N=int(m.sum()),Rmed=round(float(np.median(R)),1),Rmin=round(float(R.min()),1),Rmax=round(float(R.max()),1),star_s1=round(s1,2),star_s2=round(s2,2),ds=round(d1,2),pack_s1=p1,pack_s2=p2))
out['apertures']=ap_rows
# ---- Jeans prediction from MGE (spherical isotropic) ----
mge=np.loadtxt(SP+'/node/mge.ecsv',comments='#',skiprows=1+0, usecols=(0,1,2), dtype=float, converters=None) if False else None
L=[l for l in open(SP+'/node/mge.ecsv') if not l.startswith('#')][1:]
I=np.array([float(l.split()[0]) for l in L]); sg=np.array([float(l.split()[1]) for l in L]); q=np.array([float(l.split()[2]) for l in L])
pc=5494/206264.806
sp=sg*pc*np.sqrt(q)   # circularised sigma in pc
Lj=2*np.pi*I*(sg*pc)**2*q
G=4.3009e-3
def nu(r): return np.sum(Lj[:,None]/((2*np.pi)**1.5*sp[:,None]**3)*np.exp(-r[None,:]**2/(2*sp[:,None]**2)),0)
def Lr(r):
    x=r[None,:]/sp[:,None]
    return np.sum(Lj[:,None]*(erf(x/np.sqrt(2))-np.sqrt(2/np.pi)*x*np.exp(-x**2/2)),0)
def Sigma(Rp): return np.sum(Lj[:,None]/(2*np.pi*sp[:,None]**2)*np.exp(-Rp[None,:]**2/(2*sp[:,None]**2)),0)
rg=np.logspace(np.log10(0.0005),np.log10(300),4000)
def sigp(Rarc, ups, mbh):
    nur=nu(rg); M=ups*Lr(rg)+mbh
    integ=nur*G*M/rg**2
    # cumulative from outside: P(r)=int_r^inf
    c=np.concatenate([[0],np.cumsum(0.5*(integ[1:]+integ[:-1])*np.diff(rg))]); P=c[-1]-c
    res=[]
    for Ra in np.atleast_1d(Rarc):
        R=Ra*pc
        # r = sqrt(R^2+z^2), integrate over z
        zz=np.logspace(-5,np.log10(300),3000)*1.0; zz=np.concatenate([[0],zz])
        rr=np.sqrt(R**2+zz**2)
        Pz=np.interp(rr,rg,P)
        num=2*np.trapezoid(Pz,zz)
        res.append(np.sqrt(num/Sigma(np.array([R]))[0]))
    return np.array(res)
Rfit=np.array([25,40,65,100])
obs=np.array([19.73,19.45,18.94,18.06])
best={}
Rs=np.array([0.5,1,1.5,2,3,4,5,7.5,10,13,20,30,50,80])
for mbh in (0,2e4,4.5e4,6e4):
    base=sigp(Rfit,1.0,mbh*0)  # ups=1 no bh
    # fit ups by scaling: sigma^2 linear in ups for mbh=0; with bh solve numerically
    f=lambda u: np.sum((sigp(Rfit,u,mbh)-obs)**2)
    from scipy.optimize import minimize_scalar
    u=minimize_scalar(f,bounds=(0.5,6),method='bounded').x
    prof=sigp(Rs,u,mbh)
    best[mbh]=(u,prof)
    out[f'jeans_M{int(mbh)}']=dict(ups=round(u,3),R=Rs.tolist(),sig=[round(x,2) for x in prof])

# extended dark Plummer alternative (no IMBH) vs IMBH, fitted to hq ring data 0-30" (star-weighted), Ups refit to outer
import os
V=os.environ['VAR']
if V=='qa_cmd': ringd=[(0,1.5,24.69,1.69),(1.5,3,21.66,0.9),(3,5,22.08,0.58),(5,7.5,21.66,0.41),(7.5,10,20.64,0.34),(10,13,20.36,0.28),(13,20,20.53,0.16),(20,30,20.16,0.10),(30,50,19.89,0.06),(50,80,19.37,0.04)]
else: ringd=[(0,1.5,19.13,1.34),(1.5,3,21.09,0.89),(3,5,22.08,0.58),(5,7.5,21.66,0.41),(7.5,10,20.64,0.34),(10,13,20.36,0.28),(13,20,20.53,0.16),(20,30,20.16,0.10),(30,50,19.89,0.06),(50,80,19.37,0.04)]
R0=np.hypot(xE,yN)
Rg=np.concatenate([np.linspace(0.05,2,30),np.linspace(2.3,100,90)])
def sigp_gen(Rarc, ups, mbh, md, apc):
    nur=nu(rg); M=ups*Lr(rg)+mbh+md*rg**3/(rg**2+apc**2)**1.5
    integ=nur*G*M/rg**2
    c=np.concatenate([[0],np.cumsum(0.5*(integ[1:]+integ[:-1])*np.diff(rg))]); P=c[-1]-c
    zz=np.concatenate([[0],np.logspace(-5,np.log10(300),2000)])
    res=[]
    for Ra in Rarc:
        Rr=Ra*pc; rr=np.sqrt(Rr**2+zz**2)
        res.append(np.sqrt(2*np.trapezoid(np.interp(rr,rg,P),zz)/Sigma(np.array([Rr]))[0]))
    return np.array(res)
masks=[(R0>=a)&(R0<b) for a,b,_,_ in ringd]
obs=np.array([r[2] for r in ringd]); err=np.array([r[3] for r in ringd])
def chi2(ups,mbh,md,apc,ret=False):
    s=sigp_gen(Rg,ups,mbh,md,apc)
    pred=np.array([np.sqrt(np.mean(np.interp(R0[m],Rg,s**2))) for m in masks])
    c=np.sum(((obs-pred)/err)**2)
    return (c,pred) if ret else c
from scipy.optimize import minimize as mn
res={}
for mbh in (0,2e4,4.5e4,6e4):
    best=None
    for apc in (0.05,0.1,0.2,0.4,0.8):
        for md in (0,2e4,5e4,1e5,2e5):
            r=mn(lambda p: chi2(p[0],mbh,abs(p[1])*1e4,apc),[3.4,md/1e4],method='Nelder-Mead',options={'xatol':1e-3,'fatol':1e-3,'maxiter':200})
            if best is None or r.fun<best[0]: best=(r.fun,r.x[0],abs(r.x[1])*1e4,apc)
    c,pred=chi2(best[1],mbh,best[2],best[3],ret=True)
    res[int(mbh)]=dict(chi2=round(best[0],2),ups=round(best[1],3),Mdark=round(best[2]),a_pc=best[3],pred=[round(x,2) for x in pred])
print(json.dumps(res))
