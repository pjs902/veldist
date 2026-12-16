
import numpy as np
for p in ["r0_ml2.66","r0_ml2.86","r0_ml3.165"]:
    z = np.load(f"diag/sd_{p}.npz"); nm="hst_pm"
    dl = z[f"{nm}_lap_s"]-z[f"{nm}_lap_g"]; de = z[f"{nm}_ex_s"]-z[f"{nm}_ex_g"]; gap=de-dl
    print("==",p,"hst dLap %+.0f dEx %+.0f gap %+.0f"%(dl.sum(),de.sum(),gap.sum()))
    o=np.argsort(gap)
    for a in list(o[:4])+list(o[-4:]):
        print("  ap %4d n %5d  lap_s %+9.1f lap_g %+9.1f ex_s %+9.1f ex_g %+9.1f e0_s %+9.1f e0_g %+9.1f gap %+8.1f np %d/%d"%(a,z[nm+"_n"][a],z[nm+"_lap_s"][a],z[nm+"_lap_g"][a],z[nm+"_ex_s"][a],z[nm+"_ex_g"][a],z[nm+"_e0_s"][a],z[nm+"_e0_g"][a],gap[a],z[nm+"_np_s"][a],z[nm+"_np_g"][a]))
    rest = np.delete(gap, o[:3]); print("  gap without 3 most negative aps %+.0f; robust: median per-ap gap %+.2f, sum of per-ap gap clipped |g|<50: %+.0f"%(rest.sum(), np.median(gap), gap[np.abs(gap)<50].sum()))
    ap = z[nm+"_star_ap"]; ls, lg = z[nm+"_star_l_s"], z[nm+"_star_l_g"]
    bad = (ls>1000)|(lg>1000); print("  p<=0-ish stars in aps:", np.unique(ap[bad].astype(int))[:20])
