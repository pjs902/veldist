import numpy as np
a=np.load('perap_fin1_mbh100.npz',allow_pickle=True); b=np.load('perap_fin0_mbh15000.npz',allow_pickle=True)
print([k for k in a.files if k.startswith('hst')])
c0,c1=a['hst_pm__c_ap'],b['hst_pm__c_ap']; r=a['hst_pm__rbin']; d=c1-c0
print('total HST d', d.sum())
for lo,hi in [(0,10),(10,30),(30,100),(100,300),(300,3000)]:
    m=(r>=lo)&(r<hi); dd=d[m]; o=np.sort(dd)[::-1]
    print(f'{lo}-{hi}: n={m.sum()} sum={dd.sum():+.1f} pos={dd[dd>0].sum():+.1f} neg={dd[dd<0].sum():+.1f} top5={np.round(o[:5],1)} frac_ap_worse={np.mean(dd>0):.2f}')
# moments of model hist difference vs obs in 30-300
hm0,hm1,ho=a['hst_pm__h_model'],b['hst_pm__h_model'],a['hst_pm__h_obs']
n=int(round(np.sqrt(hm0.shape[1]))); v=(np.arange(n)-(n-1)/2)*7.2
X,Y=np.meshgrid(v,v,indexing='ij'); X=X.ravel(); Y=Y.ravel()
def mom(h):
    h=h/h.sum(1,keepdims=True); m1=h@X; m2=h@Y; s2=h@(X**2+Y**2)-m1**2-m2**2; k=(h@((X**2+Y**2)**2))/s2**2
    return m1,m2,np.sqrt(s2/2),k
m=(r>=30)&(r<300)
for nm,h in [('obs',ho),('ext',hm0),('pt',hm1)]:
    m1,m2,s,k=mom(h[m]); print(nm, 'sigma %.3f kurt2d %.4f mean1 %.3f mean2 %.3f'%(s.mean(),k.mean(),m1.mean(),m2.mean()))
m1o,m2o,so,ko=mom(ho[m]); m1a,m2a,sa,ka=mom(hm0[m]); m1b,m2b,sb,kb=mom(hm1[m])
print('|kurt resid| ext %.4f pt %.4f ; |mean1 resid| ext %.3f pt %.3f ; |mean2| ext %.3f pt %.3f'%(np.abs(ka-ko).mean(),np.abs(kb-ko).mean(),np.abs(m1a-m1o).mean(),np.abs(m1b-m1o).mean(),np.abs(m2a-m2o).mean(),np.abs(m2b-m2o).mean()))
print('corr of d with (kb-ka):', np.corrcoef(d[m], np.abs(kb-ko)-np.abs(ka-ko))[0,1], ' with mean resid change:', np.corrcoef(d[m], np.hypot(m1b-m1o,m2b-m2o)-np.hypot(m1a-m1o,m2a-m2o))[0,1])
