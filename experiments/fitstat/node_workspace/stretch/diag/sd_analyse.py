
import numpy as np, sys
for p in ["r0_ml2.66","r0_ml2.86","r0_ml3.165"]:
    z = np.load(f"diag/sd_{p}.npz"); print("==", p, "s", float(z["stretch"]))
    for nm in ("hst_pm","gaia_pm","veldist"):
        dl = z[f"{nm}_lap_s"]-z[f"{nm}_lap_g"]; de = z[f"{nm}_ex_s"]-z[f"{nm}_ex_g"]; d0 = z[f"{nm}_e0_s"]-z[f"{nm}_e0_g"]
        gap = de-dl
        print(f" {nm}: dLap {dl.sum():+.0f} dEx {de.sum():+.0f} gap {gap.sum():+.0f} | dE0(h0 term) {d0.sum():+.0f} | p<=0 {int(z[nm+'_np_s'].sum())}/{int(z[nm+'_np_g'].sum())}")
        o = np.argsort(-np.abs(gap)); cs = np.cumsum(gap[o])
        print("   gap concentration: top1/5/20/50 apertures", [round(float(cs[k-1])) for k in (1,5,20,50) if k<=len(cs)], "of", len(gap))
        # per star: exact change at solution and at expansion point
        ls, lg, l0s, l0g, edge = z[nm+"_star_l_s"], z[nm+"_star_l_g"], z[nm+"_star_l0_s"], z[nm+"_star_l0_g"], z[nm+"_star_edge"]
        cap = lambda x: np.minimum(x, 2*np.log(1e300))
        d = cap(ls)-cap(lg); d0s = cap(l0s)-cap(l0g)
        big = (ls>1000)|(lg>1000)
        print(f"   stars: sum d(-2lnp) {d[~big].sum():+.0f} (excl {big.sum()} p<=0-ish stars); h0-only {d0s[~big].sum():+.0f}")
        for lo,hi in ((0,1),(1,2),(2,4),(4,8),(8,99)):
            m = (edge>=lo)&(edge<hi)&~big
            if m.any(): print(f"     edge {lo}-{hi} cells: n {m.sum():7d}  sum d {d[m].sum():+9.0f}  sum d-h0 {(d-d0s)[m].sum():+9.0f}  mean d {d[m].mean():+.4f}")
        q = np.quantile(d[~big], [0.001,0.01,0.5,0.99,0.999]); print("   d quantiles", np.round(q,3))
        o2 = np.argsort(d[~big]); dd = d[~big]
        print("   top 1%/5% stars by d carry", round(float(dd[o2][-len(dd)//100:].sum())), round(float(dd[o2][-len(dd)//20:].sum())), "; bottom 1%/5%", round(float(dd[o2][:len(dd)//100].sum())), round(float(dd[o2][:len(dd)//20].sum())))
