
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
# BH increment as function of R (sigma^2 diff) for 4.5e4
u0=best[0][0]
Rgrid=np.concatenate([np.linspace(0.05,2,40),np.linspace(2.2,60,120)])
s0=sigp(Rgrid,best[4.5e4][0],0); s1=sigp(Rgrid,best[4.5e4][0],4.5e4)
inc=s1**2-s0**2
s00=sigp(Rgrid,u0,0)
# star-weighted aperture / ring predictions with BH at different offsets
def pred(mask,bx,by,base=s00):
    R=np.hypot(xE[mask],yN[mask]); Rb=np.hypot(xE[mask]-bx,yN[mask]-by)
    s2=np.interp(R,Rgrid,s0**2)+np.interp(Rb,Rgrid,inc)
    sNo=np.interp(R,Rgrid,s00**2)
    return float(np.sqrt(np.mean(s2))), float(np.sqrt(np.mean(sNo)))
offs={'AvdM10':(0,0),'HB26':(0.05,0.44),'H24':(0.647,0.417),'1.0arcsecN':(0,1.0)}
pa_rows=[]
for k in pack:
    m=AP==k
    row=dict(ap=k)
    for on,(bx,by) in offs.items():
        w,n=pred(m,bx,by); row[on]=round(w,2); row['noBH']=round(n,2)
    pa_rows.append(row)
out['aperture_pred']=pa_rows
R0=np.hypot(xE,yN)
ring_rows=[]
for a0,a1 in [(0,1),(1,2),(2,3),(3,5),(5,7.5),(7.5,10),(10,13),(13,20),(20,30)]:
    m=(R0>=a0)&(R0<a1); row=dict(r=f'{a0}-{a1}')
    for on,(bx,by) in offs.items():
        w,n=pred(m,bx,by); row[on]=round(w,2); row['noBH']=round(n,2)
    ring_rows.append(row)
out['ring_pred']=ring_rows
json.dump(out,open(SP+'/pred.json','w'),indent=1)
print(json.dumps(out))
