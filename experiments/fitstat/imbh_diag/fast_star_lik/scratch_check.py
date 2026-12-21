
import numpy as np
from fast_star_lik import *
from fast_star_lik import _LR
_, mges = load_inputs()
POINT={"ml":0.0,"mscale_sbh":0.0,"rscale_sbh":1.0,"q":0.42,"p":0.99,"family":None,"m_bh":4e4}
sel=(R_GRID>0.3)&(R_GRID<300)
for g in (1.5,1.75,0.5,0.0):
    tab=radial_tables(POINT,mges,tracer_log_density("cusp",None,g),r_tidal=None)
    et=edd_tables(tab,V_CUT); df=et["df"]
    n=np.exp(tab["log_nu"]-tab["log_nu"].max())
    j=(df["eps"]>df["eps"][-1]*1e-4)&(df["eps"]<df["eps"][-1]*0.01)
    sl=np.polyfit(np.log(df["eps"][j]),np.log(np.abs(df["f"][j])),1)[0]
    rat=et["n_rec"][sel]/n[sel]
    _,s2=edd_moments(df,et["psi"])
    print("point g",g,"f slope",round(sl,3),"exp",g-1.5,"neg",df["neg_frac"],"nrec/n",rat.min(),rat.max(),"sig/jeans",(np.sqrt(s2[sel])/tab["sig"][sel]).min(),(np.sqrt(s2[sel])/tab["sig"][sel]).max())
for fam,bg in {"cored":{"mscale_sbh":2.6,"rscale_sbh":1.8,"ml":2.18},"compact":{"mscale_sbh":6.5,"rscale_sbh":1.0,"ml":2.15}}.items():
    for m in (0.0,1e4,4e4):
      for g in (1.5,1.75,0.5):
        row={**bg,"q":0.42,"p":0.99,"family":fam,"m_bh":m}
        if m>0: ln,rb=cusp_mge_log_nu(row,mges,g)
        else: ln,rb=tracer_log_density("mge",mges["stars"]),0
        tab=radial_tables(row,mges,ln); et=edd_tables(tab,V_CUT); df=et["df"]
        n=np.exp(ln-ln.max()); s=(R_GRID>0.3)&(R_GRID<1000)
        _,s2=edd_moments(df,et["psi"])
        rs=np.sqrt(s2[s])/tab["sig"][s]
        print(fam,m,g,"rb",round(rb,1),"neg",round(df["neg_frac"],3),round(df["min_rel"],4),"nrec/n",round((et["n_rec"][s]/n[s]).min(),3),round((et["n_rec"][s]/n[s]).max(),3),"sig/J",round(rs.min(),3),round(rs.max(),3), "Psel@1,2",[round(float(np.exp(np.interp(np.log(x),_LR,et["lsel"]))),3) for x in (1.,2.)])
        if m==0: break
