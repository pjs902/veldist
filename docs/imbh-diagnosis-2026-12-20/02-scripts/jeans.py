
import numpy as np
from scipy.integrate import cumulative_trapezoid as ctz
from scipy.special import erf
G=4.3009e-3; D=5494.; as2pc=D/206264.806
mge=np.array([[0.000780821725575892,2.0001520361401184,0.9999],[0.0018608898748125918,2.0282925213244667,0.9999],[0.0005424278036965699,3.8085336935308476,0.9999],[12.466170354426072,4.545651407556223,0.9999],[0.0002743365176449106,4.639374598706514,0.9999],[499.94529978585365,17.143508396823538,0.9999],[8.640904084170987,17.149265911471872,0.9999],[8.126014139077947e-05,22.13705173757521,0.9999],[2897.7691969006833,92.54328743458524,0.9493836321424473],[1405.012998509931,192.11446904241043,0.766044444118978],[2308.433697465145,267.4289838977702,0.8805124724921912],[288.9341348485239,501.8134797630571,0.9533515427699952],[19.351742669620318,867.172775015525,0.9520565650005449],[0.4509287431467402,1772.8041109417481,0.9853857118267377]])
I,sa,q=mge.T; s=sa*np.sqrt(q)*as2pc; L=2*np.pi*I*(sa*as2pc)**2*q
r=np.geomspace(1e-3,200,4000)
nu=(L[:,None]/((2*np.pi)**1.5*s[:,None]**3)*np.exp(-r**2/(2*s[:,None]**2))).sum(0)
Lr=(L[:,None]*(erf(r/(np.sqrt(2)*s[:,None]))-np.sqrt(2/np.pi)*r/s[:,None]*np.exp(-r**2/(2*s[:,None]**2)))).sum(0)
def sig2(ml,mbh):
    M=ml*Lr+mbh; integrand=nu*G*M/r**2
    tail=-ctz(integrand[::-1],r[::-1],initial=0)[::-1]
    return tail/nu
def proj(ml,mbh,Rs):
    s2=sig2(ml,mbh); out=[]
    for R in Rs:
        z=np.geomspace(1e-4,150,3000); rr=np.sqrt(R**2+z**2)
        n=np.interp(rr,r,nu); v=np.interp(rr,r,s2)
        m2=np.trapezoid(n*v,z)/np.trapezoid(n,z); m4=np.trapezoid(n*v**2,z)/np.trapezoid(n,z)
        out.append((np.sqrt(m2),3*m4/m2**2-3))
    return np.array(out)
obs=np.array([[5,21.01],[15,20.25],[30,19.75],[60,19.0],[120,17.55]])
Rpc=obs[:,0]*as2pc
def fit(mbh):
    mls=np.linspace(0.5,5,451); c=[np.sum((proj(ml,mbh,Rpc[2:])[:,0]-obs[2:,1])**2) for ml in mls]
    return mls[int(np.argmin(c))]
Rq=np.array([1,2,3.5,5.6,8,12,15,20,30,60])
for mbh in [0,2e4,4.5e4]:
    ml=fit(mbh); p=proj(ml,mbh,Rq*as2pc)
    print('Mbh',mbh,'ML(fit 30-120")',round(ml,3))
    for R,(sg,k) in zip(Rq,p): print(f'   R={R:5.1f}" sigma={sg:6.2f} mixture-kurt={k:+.3f}')
