
import numpy as np, pandas as pd, sys, io
B='/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/'
W='/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/inv/pm/'
P4=B+'dr4mge/input/NGC5139_perstar_dr4mge_xeast/gaia_veldist_pm_2dhist.npz'
P3=B+'prod/input/NGC5139_perstar_xeast/gaia_veldist_pm_2dhist.npz'
KMS=4.74047*5.494; PA=np.radians(104.3)
e1=np.array([np.sin(PA),np.cos(PA)]); e2=np.array([-np.cos(PA),np.sin(PA)])
np.set_printoptions(linewidth=200,precision=3,suppress=True)
z4=np.load(P4); z3=np.load(P3); zl=np.load(W+'local_west_std.npz')
out=[]
def P(*a):
    s=' '.join(str(x) for x in a); print(s); out.append(s)
# ---------- CHECK 1
for tag,z in (('DR4',z4),('DR3',z3)):
    H=z['PM_2dhist']; S=z['PM_2dhist_sigma']; n,K,_=H.shape; vr=float(z['vxrange']); h=2*vr/K
    s=H.sum((1,2)); sl=z['PM_lap_h0'].sum((1,2))
    P(f'[1] {tag}: n_ap={n} K={K} half-width={vr:.3f} km/s cell h={h:.3f} km/s; sum PM_2dhist per ap min/med/max={s.min():.3f}/{np.median(s):.3f}/{s.max():.3f}; PM_lap_h0 sums {sl.min():.6f}-{sl.max():.6f}')
    P(f'    NaN/inf hist={(~np.isfinite(H)).sum()} sigma={(~np.isfinite(S)).sum()}; hist<0: {(H<0).sum()}; hist==0: {(H==0).sum()}; sigma<=0: {(S<=0).sum()}; sigma min={S.min():.3e} max={S.max():.3e}')
    fl=S.min(); P(f'    cells with sigma within 1e-3 rel of global min (floor?): {(S<fl*1.001).sum()} of {S.size}; per-ap min sigma: min {S.min((1,2)).min():.2e} med {np.median(S.min((1,2))):.2e} max {S.min((1,2)).max():.2e}')
    # sigma/hist
    big=H>1e-3; P(f'    cells hist>1e-3: {big.sum()}; sigma/hist there: med {np.median(S[big]/H[big]):.2f} p90 {np.percentile(S[big]/H[big],90):.2f}; cells with hist<1e-8: {(H<1e-8).sum()} ({(H<1e-8).mean():.1%}), their sigma med {np.median(S[H<1e-8]):.2e}')
    mx=H.max((1,2)); P(f'    peak cell mass per ap: {mx.min():.4f}-{mx.max():.4f} (mass, not density: density would be mass/h^2 = x{1/h**2:.4f}); nstarbin {z["nstarbin"].min()}-{z["nstarbin"].max()} sum {z["nstarbin"].sum()}; stars/cell (N/K^2) min/med/max {(z["nstarbin"]/K**2).min():.2f}/{np.median(z["nstarbin"]/K**2):.2f}/{(z["nstarbin"]/K**2).max():.2f}')
    P(f'    keys: {z.files}')
# local npz identity
for k in ('PM_2dhist','PM_2dhist_sigma','xbin','ybin','nstarbin'):
    a=z4[k]; b=zl[k]
    P(f'[2] node DR4 vs local west-frame source std npz, key {k}: shapes {a.shape} {b.shape}; max|a-b|={np.abs(a-b).max():.3g}; max|a-flipy(b)|={np.abs(a-(b[:,:,::-1] if a.ndim==3 else b)).max():.3g}; max|x+xwest|={np.abs(z4["xbin"]+zl["xbin"]).max():.3g}')
# ---------- moments
def moms(z):
    H=z['PM_2dhist']; n,K,_=H.shape; vr=float(z['vxrange']); h=2*vr/K
    c=-vr+h*(np.arange(K)+.5); w=H/H.sum((1,2),keepdims=True)
    m1=(w.sum(2)*c).sum(1); m2=(w.sum(1)*c).sum(1)
    c11=(w.sum(2)*c**2).sum(1)-m1**2-h*h/12; c22=(w.sum(1)*c**2).sum(1)-m2**2-h*h/12
    c12=np.einsum('aij,i,j->a',w,c,c)-m1*m2
    edge=np.zeros((K,K),bool); edge[0]=edge[-1]=True; edge[:,0]=edge[:,-1]=True
    return dict(m1=m1,m2=m2,c11=c11,c22=c22,c12=c12,h=h,K=K,vr=vr,edge=(w*edge).sum((1,2)),N=z['nstarbin'].astype(float),x=z['xbin'],y=z['ybin'],r=np.hypot(z['xbin'],z['ybin']))
def toRT(M):
    phi=np.arctan2(M['y'],M['x']); rh=np.stack([np.cos(phi),np.sin(phi)],1); th=np.stack([-np.sin(phi),np.cos(phi)],1)
    a=np.stack([rh@e1,rh@e2],1); b=np.stack([th@e1,th@e2],1)   # R = a.(pm1,pm2); T = b.(pm1,pm2)
    mR=a[:,0]*M['m1']+a[:,1]*M['m2']; mT=b[:,0]*M['m1']+b[:,1]*M['m2']
    cRR=a[:,0]**2*M['c11']+2*a[:,0]*a[:,1]*M['c12']+a[:,1]**2*M['c22']
    cTT=b[:,0]**2*M['c11']+2*b[:,0]*b[:,1]*M['c12']+b[:,1]**2*M['c22']
    M.update(mR=mR,mT=mT,cRR=cRR,cTT=cTT)
M4=moms(z4); M3=moms(z3); toRT(M4); toRT(M3)
np.savez(W+'moments_dr4.npz',**{k:v for k,v in M4.items() if isinstance(v,np.ndarray)})
# ---------- CHECK 5 cells per sigma
s1=np.sqrt(M4['c11']); s2=np.sqrt(M4['c22']); h=M4['h']
P(f"[5] DR4 K={M4['K']} h={h:.3f} km/s ({h/KMS:.3f} mas/yr); intrinsic sigma pm1 {s1.min():.1f}-{s1.max():.1f}, pm2 {s2.min():.1f}-{s2.max():.1f} km/s")
smin=np.minimum(s1,s2); cps=h/smin
P(f"    cell/sigma (h/sigma_min-axis): min {cps.min():.3f} med {np.median(cps):.3f} max {cps.max():.3f}; guidance ~0.47 (K=15): bins with h/sigma>0.47: {(cps>0.47).sum()}/{len(cps)}; h/sigma>0.35: {(cps>0.35).sum()}; <0.25: {(cps<0.25).sum()}")
ext=M4['vr']/np.maximum(s1,s2); ext_min=M4['vr']/smin
P(f"    half-extent/sigma (vr/sigma_max-axis): min {ext.min():.2f} med {np.median(ext):.2f}; vr/sigma_min-axis max {ext_min.max():.2f}; bins with vr/sigma_max<3.5: {(ext<3.5).sum()}; <3: {(ext<3).sum()}; edge-cell mass frac max {M4['edge'].max():.4f} med {np.median(M4['edge']):.4f}")
occ=M4['N']/M4['K']**2; P(f"    occupancy N/K^2: <0.52 in {(occ<0.52).sum()}/{len(occ)} bins")
# by radius table
rb=[300,450,600,800,1000,1300,1700,2400]
P('    radial table (arcsec): n  sig1 sig2 [km/s]  h/sig_min  vr/sig_max  edge  N/K2')
for lo,hi in zip(rb[:-1],rb[1:]):
    m=(M4['r']>=lo)&(M4['r']<hi)
    if m.sum(): P(f"    {lo:5d}-{hi:5d}: {m.sum():3d}  {np.median(s1[m]):5.1f} {np.median(s2[m]):5.1f}   {np.median(cps[m]):.3f} ({cps[m].min():.2f}-{cps[m].max():.2f})   {np.median(ext[m]):.2f} (min {ext[m].min():.2f})   {np.median(M4['edge'][m]):.4f}  {np.median(occ[m]):.2f}")
# DR3 same
s31=np.sqrt(M3['c11']);s32=np.sqrt(M3['c22']); P(f"[5] DR3 K={M3['K']} h={M3['h']:.2f} sig pm1 {s31.min():.1f}-{s31.max():.1f}: h/sigma_min med {np.median(M3['h']/np.minimum(s31,s32)):.3f}; vr/sigma_max min {np.min(M3['vr']/np.maximum(s31,s32)):.2f}")
# ---------- CHECK 3a vs ecsv
ref=pd.read_csv(W+'profile_dr4_pm.ecsv',comment='#',sep=r'\s+')
def annulus(M,lo,hi):
    m=(M['r']>=lo*60)&(M['r']<hi*60)
    if m.sum()<2: return None
    w=M['N'][m]/M['N'][m].sum()
    d={'nb':int(m.sum()),'vR':(w*M['mR'][m]).sum(),'vT':(w*M['mT'][m]).sum()}
    d['sR']=np.sqrt((w*(M['cRR'][m]+(M['mR'][m]-d['vR'])**2)).sum()); d['sT']=np.sqrt((w*(M['cTT'][m]+(M['mT'][m]-d['vT'])**2)).sum()); d['Nst']=int(M['N'][m].sum()); return d
P('[3] annuli: pack DR4 (bins by centroid) vs profile_dr4_pm.ecsv (km/s = mas/yr*%.3f); ref columns *_at_mmed; sign(T) check'%KMS)
P('  r_in-r_out  nb  Nst |  sigR_pack  sigR_ref(+-tot)  zR |  sigT_pack  sigT_ref(+-tot)  zT | vR_pack vR_ref | vT_pack vT_ref  DR3: sigR sigT vR vT')
for _,r in ref.iterrows():
    a=annulus(M4,r.r_in,r.r_out); a3=annulus(M3,r.r_in,r.r_out)
    if a is None: continue
    zR=(a['sR']-r.sigR_at_mmed*KMS)/(r.e_sigR_tot*KMS); zT=(a['sT']-r.sigT_at_mmed*KMS)/(r.e_sigT_tot*KMS)
    d3=f"{a3['sR']:.2f} {a3['sT']:.2f} {a3['vR']:+.2f} {a3['vT']:+.2f} (nb {a3['nb']})" if a3 else '-'
    P(f"  {r.r_in:4.1f}-{r.r_out:4.1f} {a['nb']:3d} {a['Nst']:5d} | {a['sR']:7.2f} {r.sigR_at_mmed*KMS:7.2f}({r.e_sigR_tot*KMS:.2f}) {zR:+5.1f} | {a['sT']:7.2f} {r.sigT_at_mmed*KMS:7.2f}({r.e_sigT_tot*KMS:.2f}) {zT:+5.1f} | {a['vR']:+6.2f} {r.vR*KMS:+6.2f}({r.e_vR*KMS:.2f}) | {a['vT']:+6.2f} {r.vT*KMS:+6.2f}({r.e_vT*KMS:.2f}) | {d3}")
# ---------- CHECK 3b DR4 vs DR3 per bin nearest neighbour
P('[3b] per-bin DR4 vs nearest DR3 bin (centroid distance < 0.6*bin spacing); z uses naive stat errors sigma/sqrt(2N), sigma/sqrt(N) (stars partly shared -> z overstated if anything)')
rows=[]
for i in range(len(M4['x'])):
    d=np.hypot(M3['x']-M4['x'][i],M3['y']-M4['y'][i]); j=d.argmin()
    if M4['r'][i]<462: continue
    rows.append((i,j,d[j]))
rows=pd.DataFrame(rows,columns=['i','j','d'])
rows['dthr']=0.6*np.sqrt(np.pi)*0+60.0
sel=rows[rows.d<60]
P(f'    DR4 bins with r>=462": {len(rows)}; matched within 60": {len(sel)} (median d {sel.d.median():.1f}")')
fl=[]
def zs(M,k):  # stat error of sigma for axis var
    return None
for _,q in sel.iterrows():
    i,j=int(q.i),int(q.j); rec={'i4':i+1,'i3':j+1,'r':M4['r'][i],'d':q.d}
    for nm,key in (('s1','c11'),('s2','c22'),('sR','cRR'),('sT','cTT')):
        a=np.sqrt(M4[key][i]); b=np.sqrt(M3[key][j]); ea=a/np.sqrt(2*M4['N'][i]); eb=b/np.sqrt(2*M3['N'][j])
        rec[nm+'_4']=a; rec[nm+'_3']=b; rec[nm+'_z']=(a-b)/np.hypot(ea,eb)
    for nm,key in (('m1','m1'),('m2','m2'),('mR','mR'),('mT','mT')):
        cv={'m1':'c11','m2':'c22','mR':'cRR','mT':'cTT'}[nm]
        ea=np.sqrt(M4[cv][i]/M4['N'][i]); eb=np.sqrt(M3[cv][j]/M3['N'][j]); rec[nm+'_4']=M4[key][i]; rec[nm+'_3']=M3[key][j]; rec[nm+'_z']=(M4[key][i]-M3[key][j])/np.hypot(ea,eb)
    fl.append(rec)
fl=pd.DataFrame(fl); fl.to_csv(W+'dr4_vs_dr3_bins.csv',index=False)
for nm in ('s1','s2','sR','sT','m1','m2','mR','mT'):
    zz=fl[nm+'_z']; dd=(fl[nm+'_4']-fl[nm+'_3'])
    P(f"    {nm}: mean(DR4-DR3)={dd.mean():+.2f} km/s med {dd.median():+.2f}; z mean {zz.mean():+.2f} rms {np.sqrt((zz**2).mean()):.2f}; |z|>2: {(zz.abs()>2).sum()}/{len(zz)}; |z|>3: {(zz.abs()>3).sum()}")
bad=fl[(fl[['s1_z','s2_z','m1_z','m2_z']].abs()>3).any(axis=1)]
P('    bins with any |z|>3 (DR4 id, DR3 id, r, d, s1_4,s1_3,s2_4,s2_3, m1_4,m1_3, m2_4,m2_3):')
for _,q in bad.iterrows(): P(f"      {int(q.i4):3d} {int(q.i3):3d} r={q.r:5.0f} d={q.d:4.0f}  s1 {q.s1_4:5.1f}/{q.s1_3:5.1f}  s2 {q.s2_4:5.1f}/{q.s2_3:5.1f}  m1 {q.m1_4:+5.1f}/{q.m1_3:+5.1f}  m2 {q.m2_4:+5.1f}/{q.m2_3:+5.1f}  z={q.s1_z:+.1f},{q.s2_z:+.1f},{q.m1_z:+.1f},{q.m2_z:+.1f}")
# radial trend of DR4-DR3 sigma
for lo,hi in ((462,600),(600,800),(800,1000),(1000,1300),(1300,1700),(1700,2400)):
    m=(fl.r>=lo)&(fl.r<hi)
    if m.sum(): P(f"    r {lo}-{hi}: n={m.sum()} <s1_4/s1_3-1>={np.mean(fl.s1_4[m]/fl.s1_3[m]-1):+.3f} <s2>={np.mean(fl.s2_4[m]/fl.s2_3[m]-1):+.3f} <m1_4-m1_3>={np.mean(fl.m1_4[m]-fl.m1_3[m]):+.2f} <m2>={np.mean(fl.m2_4[m]-fl.m2_3[m]):+.2f}")
# ---------- CHECK 4
d=pd.read_csv(W+'veldist_input_dr4.csv')
a0,b0=np.radians(201.696833),np.radians(-47.479569)
a=np.radians(d.ra.values); b=np.radians(d.dec.values)
cc=np.sin(b0)*np.sin(b)+np.cos(b0)*np.cos(b)*np.cos(a-a0)
d['xe']=np.cos(b)*np.sin(a-a0)/cc*206264.806; d['yn']=(np.sin(b)*np.cos(b0)-np.cos(b)*np.sin(b0)*np.cos(a-a0))/cc*206264.806
d['r']=np.hypot(d.xe,d.yn)
bins=np.array(' '.join(open(B+'dr4mge/input/NGC5139_perstar_dr4mge_xeast/gaia_veldist_bins.dat').read().split('\n')[2:]).split(),int).reshape(160,159)
ix=np.floor((d.xe.values+2400)/30).astype(int); iy=np.floor((d.yn.values+2400)/30).astype(int)
ok=(ix>=0)&(ix<159)&(iy>=0)&(iy<160); bid=np.zeros(len(d),int); bid[ok]=bins[iy[ok],ix[ok]]
d['bid']=bid; sub=d[(d.bid>0)&(d.r>=300)]
cnt=np.bincount(sub.bid,minlength=70)[1:]
P(f"[4] star->bin: parquet {len(d)} stars; in a bin & r>=300: {len(sub)} (pack PM_star_indptr stars {len(z4['PM_star_aperture'])}, sum nstarbin {z4['nstarbin'].sum()}); per-bin count diff vs nstarbin: max |d| {np.abs(cnt-z4['nstarbin']).max()}, n bins differing {(cnt!=z4['nstarbin']).sum()}")
P(f"    r<300 stars with bin>0: {((d.bid>0)&(d.r<300)).sum()}; stars with r>=300 not in bin: {((d.bid==0)&(d.r>=300)).sum()}; origin in pack {sub.origin.value_counts().to_dict()}")
# covariance in km/s^2, rotate to pm1/pm2
def cov_axes(ea,eb,rho,fac=1.0):
    ea=ea*KMS*fac; eb=eb*KMS*fac; c=np.zeros((len(ea),2,2)); c[:,0,0]=ea**2; c[:,1,1]=eb**2; c[:,0,1]=c[:,1,0]=rho*ea*eb
    R=np.stack([e1,e2]); return np.einsum('ij,njk,lk->nil',R,c,R)  # (n,2,2) in pm1,pm2
R_ar=sub.R_arcmin.values; s_cur=sub.s.values; org=sub.origin.values==('all_source_astrometry'); ecut=sub.ecut.values if 'ecut' in sub else None
def scen(name):
    f=np.ones(len(sub))
    if name=='A: AGIS s=max(s,4) at R<12':
        t=np.where(org&(R_ar<12),np.maximum(s_cur,4)/s_cur,1); f=t
    if name=='B: AGIS s x0.8': f=np.where(org,0.8,1)
    if name=='C: AGIS s x1.2': f=np.where(org,1.2,1)
    if name=='D: AGIS s=4.0 for R<12, x1.2 beyond (stress)': f=np.where(org,np.where(R_ar<12,4/s_cur,1.2),1)
    if name=='E: CF s=1.0': f=np.where(~org,1/s_cur,1)
    if name=='F: CF s=1.3': f=np.where(~org,1.3/s_cur,1)
    if name=='G: AGIS s=3.0 flat inside 22 (lower)': f=np.where(org&(R_ar<22),3.0/s_cur,1)
    return f
C0=cov_axes(sub.pmrae.values/1.0,sub.pmdece.values,sub.pmcorr.values)
# raw sigma_obs per bin from stars (pm1,pm2 raw)
pm=np.stack([sub.pmra.values,sub.pmdec.values],1)*KMS; q1=pm@e1; q2=pm@e2
bid=sub.bid.values
names=['A: AGIS s=max(s,4) at R<12','B: AGIS s x0.8','C: AGIS s x1.2','D: AGIS s=4.0 for R<12, x1.2 beyond (stress)','E: CF s=1.0','F: CF s=1.3','G: AGIS s=3.0 flat inside 22 (lower)']
nb=len(z4['nstarbin']); res=[]
for k in range(1,nb+1):
    m=bid==k; rec={'bin':k,'N':int(m.sum()),'r':M4['r'][k-1],'frac_agis':org[m].mean(),'s_med':np.median(s_cur[m])}
    e11=C0[m,0,0].mean(); e22=C0[m,1,1].mean()
    v1=q1[m].var(); v2=q2[m].var()
    s1h=M4['c11'][k-1]; s2h=M4['c22'][k-1]
    rec.update(e11=e11,e22=e22,var1_obs=v1,var2_obs=v2,sig1_h2=s1h,sig2_h2=s2h,chk1=v1-e11-s1h,chk2=v2-e22-s2h,e2frac1=e11/v1,e2frac2=e22/v2)
    for nm in names:
        f=scen(nm)[m]; Ca=C0[m]*(f**2)[:,None,None]
        for ax,(sh,e0) in enumerate(((s1h,e11),(s2h,e22))):
            ea=Ca[:,ax,ax].mean(); new=sh+e0-ea
            sg=np.sqrt(sh); sgn=np.sqrt(max(new,1e-6)); stat=sg/np.sqrt(2*m.sum())
            rec[f'{nm[0]}_d{ax+1}']=(sgn-sg); rec[f'{nm[0]}_z{ax+1}']=(sgn-sg)/stat; rec[f'{nm[0]}_rel{ax+1}']=(sgn-sg)/sg
    res.append(rec)
res=pd.DataFrame(res); res.to_csv(W+'errscale_per_bin.csv',index=False)
P(f"[4] consistency: var_obs(stars, raw) - <e^2>(current scaled) - sigma_hist^2 : median {np.median(res.chk1):+.1f}/{np.median(res.chk2):+.1f} km2/s2 (pm1/pm2) vs sigma^2 med {np.median(res.sig1_h2):.0f}/{np.median(res.sig2_h2):.0f}; ratio median {np.median((res.chk1)/res.sig1_h2):+.3f}/{np.median(res.chk2/res.sig2_h2):+.3f}; |ratio|>0.1 in {(np.abs(res.chk1/res.sig1_h2)>0.1).sum()}/{(np.abs(res.chk2/res.sig2_h2)>0.1).sum()} bins (outliers/clipping/tails + bin-mean gradients)")
P(f"    e^2/var_obs fraction (current errors): median pm1 {res.e2frac1.median():.3f}, pm2 {res.e2frac2.median():.3f}; max {res.e2frac1.max():.3f}/{res.e2frac2.max():.3f}")
P(f"    AGIS fraction by bin: median {res.frac_agis.median():.3f}; bins with CF>10%: {(res.frac_agis<0.9).sum()}")
P('    Scenario summary over bins (rel = (sigma_alt-sigma_hist)/sigma_hist; z = shift in units of sigma_stat = sigma/sqrt(2N)) pm1 | pm2:')
for nm in names:
    c=nm[0]
    P(f"    {nm:48s}: rel median {res[c+'_rel1'].median():+.4f}|{res[c+'_rel2'].median():+.4f} min {res[c+'_rel1'].min():+.3f}|{res[c+'_rel2'].min():+.3f} max {res[c+'_rel1'].max():+.3f}|{res[c+'_rel2'].max():+.3f}; |z|>1: {(res[c+'_z1'].abs()>1).sum()}|{(res[c+'_z2'].abs()>1).sum()}; |z|>2: {(res[c+'_z1'].abs()>2).sum()}|{(res[c+'_z2'].abs()>2).sum()}; max|dsig| {res[c+'_d1'].abs().max():.2f}|{res[c+'_d2'].abs().max():.2f} km/s")
P('    by radius, scenario A and C (rel pm1/pm2 median) and e^2 fraction:')
for lo,hi in zip(rb[:-1],rb[1:]):
    m=(res.r>=lo)&(res.r<hi)
    if m.sum(): P(f"      {lo}-{hi}: n={m.sum()} s_med={res.s_med[m].median():.2f} e2frac={res.e2frac1[m].median():.3f} | A {res.A_rel1[m].median():+.3f}/{res.A_rel2[m].median():+.3f} (max|z| {max(res.A_z1[m].abs().max(),res.A_z2[m].abs().max()):.1f}) | B {res.B_rel1[m].median():+.3f} C {res.C_rel1[m].median():+.3f} D {res.D_rel1[m].median():+.3f}/{res.D_rel2[m].median():+.3f} G {res.G_rel1[m].median():+.3f} | E {res.E_rel1[m].median():+.4f} F {res.F_rel1[m].median():+.4f}")
open(W+'summary_s2.txt','w').write('\n'.join(out))
