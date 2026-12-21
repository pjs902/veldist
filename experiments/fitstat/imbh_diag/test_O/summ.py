import json,glob,re
from pathlib import Path
D=Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/imbh_diag/decoupled_sbh")
r=json.load(open(D/"results.json"))
ref=r["fin1_mbh100"]
for k in ["fin1_mbh100","fin0_mbh100","fin0_mbh15000","fin0_mbh30000","fin0_mbh45000"]:
    v=r[k];d=v["datasets"]
    tag=k.split("_")[0][3:]; m=int(k.split("mbh")[1])
    # meta
    import astropy.table as at
    am=at.Table.read(D/f"out_fin{tag}"/"all_models.ecsv")
    i=[j for j in range(len(am)) if int(round(am["m-bh"][j]))==m][0]
    w=at.Table.read(D/f"out_fin{tag}/models"/str(am["directory"][i]).strip().split("/")[0]/"ml02.45/orbit_weights.ecsv")
    me=w.meta
    print(k, "kin %.1f"%v["recon_kinchi2"], "ridge_pen %.2f"%me["ridge_kl_penalty"], "chi2tot %.1f"%me["chi2_tot"], "nnz",me["nnz"],"gap %.1e"%me["polish_gap"], "rounds",me["rounds"])
    sh=d["hst_pm"]["shells"]
    print("  HST shells dchi2:", {s:round(sh[s]["chi2_kin"]-ref["datasets"]["hst_pm"]["shells"][s]["chi2_kin"],1) for s in sh}, "n_ap",{s:sh[s]["n_ap"] for s in sh})
    print("  others dchi2:", {n:round(d[n]["chi2_kin"]-ref["datasets"][n]["chi2_kin"],1) for n in ("veldist","gaia_pm","rvs")})
    print("  model sPM:", {s:v_["sPM"] for s,v_ in d["hst_pm"]["moments"].items()}, "sLOS", {s:v_["sLOS"] for s,v_ in d["veldist"]["moments"].items()})
    print("  smaj/smin:", {s:(v_["smaj"],v_["smin"]) for s,v_ in d["hst_pm"]["moments"].items()})
