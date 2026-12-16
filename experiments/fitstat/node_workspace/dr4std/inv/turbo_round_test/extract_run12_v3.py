import glob, json, os, numpy as np
from astropy.table import Table
from scipy.stats import spearmanr

W = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"
out_base = f"{W}/dr4std/inv/turbo_round_test/run12_v3_clean/NGC5139_output"
ref = Table.read(f"{W}/dr4std/grid/NGC5139_output/all_models.ecsv")
cur = Table.read(f"{out_base}/all_models.ecsv")
tim = json.load(open(f"{out_base}/pool_timings_iter0.json"))
tim_by_row = {m["row"]: m for m in tim["models"]}

def load_w(model_dir):
    wf = [os.path.join(model_dir, f) for f in os.listdir(model_dir) if "weight" in f and f.endswith(".ecsv")][0]
    return np.asarray(Table.read(wf)["weights"], dtype=float)

def count_log(path):
    if not os.path.exists(path):
        return None, None
    retries = 0
    failed = 0
    with open(path, "r", errors="ignore") as f:
        for line in f:
            if "Increasing integrator accuracy" in line:
                retries += 1
            elif "Failed to conserve" in line:
                failed += 1
    return retries, failed

tw = tim["total_wall_s"]
print(f"=== run12_v3_clean: {len(cur)} models, total_wall={tw:.1f}s ({tw/60:.2f} min = {tw/3600:.3f} h) ===")
rows = []
for i, r in enumerate(cur):
    m_idx = [
        j for j, rr in enumerate(ref)
        if abs(float(rr["m-bh"]) - float(r["m-bh"])) < 1e-3
        and abs(float(rr["q-stars"]) - float(r["q-stars"])) < 1e-6
    ][0]
    rr = ref[m_idx]
    ref_dir = str(rr["directory"])
    cur_dir = str(r["directory"])
    ref_noml = ref_dir.split("/")[0]
    cur_noml = cur_dir.split("/")[0]

    ref_full = f"{W}/dr4std/grid/NGC5139_output/models/{ref_dir}"
    cur_full = f"{out_base}/models/{cur_dir}"
    ref_dat  = f"{W}/dr4std/grid/NGC5139_output/models/{ref_noml}/datfil"
    cur_dat  = f"{out_base}/models/{cur_noml}/datfil"

    w_ref = load_w(ref_full)
    w_cur = load_w(cur_full)

    wt_ref, wb_ref = float(w_ref[:30000].sum()), float(w_ref[30000:].sum())
    wt_cur, wb_cur = float(w_cur[:30000].sum()), float(w_cur[30000:].sum())
    w_sh_ref = (w_ref[:30000].reshape(30, 1000).sum(1) + w_ref[30000:].reshape(30, 500).sum(1))
    w_sh_cur = (w_cur[:30000].reshape(30, 1000).sum(1) + w_cur[30000:].reshape(30, 500).sum(1))
    sh_l1 = float(np.abs(w_sh_cur - w_sh_ref).sum())
    inner_ref = float(w_sh_ref[:20].sum())
    inner_cur = float(w_sh_cur[:20].sum())

    rt_c, ft_c = count_log(f"{cur_dat}/orblib.log")
    rb_c, fb_c = count_log(f"{cur_dat}/orblibbox.log")
    rt_r, ft_r = count_log(f"{ref_dat}/orblib.log")
    rb_r, fb_r = count_log(f"{ref_dat}/orblibbox.log")

    bz2_n = len(glob.glob(f"{cur_dat}/*.bz2"))
    raw_n = len(glob.glob(f"{cur_dat}/orblib*.dat"))

    tm = tim_by_row[i]
    c_new, k_new = float(r["chi2"]), float(r["kinchi2"])
    c_ref, k_ref = float(rr["chi2"]), float(rr["kinchi2"])
    dk = k_new - k_ref
    dc = c_new - c_ref
    dm = dc - dk
    int_cpu_h = tm["chunk_wall_sum_s"] / 3600.0 if tm["chunk_wall_sum_s"] else None
    nnls_min = (tm["nnls_end_s"] - tm["nnls_start_s"]) / 60.0 if (tm["nnls_end_s"] and tm["nnls_start_s"]) else None
    int_wall_min = (tm["int_end_s"] - tm["int_start_s"]) / 60.0 if (tm["int_end_s"] and tm["int_start_s"]) else None
    merge_min = (tm["merge_end_s"] - tm["int_end_s"]) / 60.0 if (tm["merge_end_s"] and tm["int_end_s"]) else None

    qval = float(r["q-stars"])
    mbh = float(r["m-bh"])
    rec = {
        "model_idx": i,
        "src_dir": ref_dir,
        "which_iter_ref": int(rr["which_iter"]),
        "m_bh": mbh,
        "q": qval,
        "p": float(r["p-stars"]),
        "u": float(r["u-stars"]),
        "ml": float(r["ml"]),
        "all_done": bool(r["all_done"]),
        "chi2_ext_added": float(r["chi2_ext_added"]),
        "chi2_ref": c_ref,
        "kinchi2_ref": k_ref,
        "masschi2_ref": c_ref - k_ref,
        "chi2_v3": c_new,
        "kinchi2_v3": k_new,
        "masschi2_v3": c_new - k_new,
        "d_kin": dk,
        "d_mass": dm,
        "d_tot": dc,
        "d_kin_pct": 100.0 * dk / k_ref,
        "d_tot_pct": 100.0 * dc / c_ref,
        "w_box_ref": wb_ref,
        "w_box_v3": wb_cur,
        "dw_box": wb_cur - wb_ref,
        "w_inner20_ref": inner_ref,
        "w_inner20_v3": inner_cur,
        "shell_l1": sh_l1,
        "w_shell_ref": w_sh_ref.tolist(),
        "w_shell_v3": w_sh_cur.tolist(),
        "retries_T_v3": rt_c,
        "retries_B_v3": rb_c,
        "failed_T_v3": ft_c,
        "failed_B_v3": fb_c,
        "retries_T_ref": rt_r,
        "retries_B_ref": rb_r,
        "failed_T_ref": ft_r,
        "failed_B_ref": fb_r,
        "bz2_count": bz2_n,
        "raw_dat_remaining": raw_n,
        "int_cpu_h": int_cpu_h,
        "int_wall_min": int_wall_min,
        "merge_min": merge_min,
        "nnls_min": nnls_min,
        "ic_end_s": tm["ic_end_s"],
        "int_start_s": tm["int_start_s"],
        "int_end_s": tm["int_end_s"],
        "merge_end_s": tm["merge_end_s"],
        "nnls_start_s": tm["nnls_start_s"],
        "nnls_end_s": tm["nnls_end_s"],
    }
    rows.append(rec)
    print(
        f"  m{i:02d} ({ref_dir:22s}) q={qval:.3f} MBH={mbh:7.0f} | "
        f"d_kin={dk:+7.1f} d_mass={dm:+7.1f} d_tot={dc:+7.1f} | "
        f"fail={ft_c}/{fb_c} (ref {ft_r}/{fb_r}) | "
        f"CPU={int_cpu_h:5.2f}h NNLS={nnls_min:5.2f}m bz2={bz2_n} raw={raw_n} | "
        f"dw_box={wb_cur-wb_ref:+.4f} shL1={sh_l1:.4f}"
    )

dks = [x["d_kin"] for x in rows]
dms = [x["d_mass"] for x in rows]
dts = [x["d_tot"] for x in rows]
cpus = [x["int_cpu_h"] for x in rows]
nnls = [x["nnls_min"] for x in rows]
n_done = sum(x["all_done"] for x in rows)
ft_tot = sum(x["failed_T_v3"] for x in rows)
fb_tot = sum(x["failed_B_v3"] for x in rows)
rt_tot = sum(x["retries_T_v3"] for x in rows)
rb_tot = sum(x["retries_B_v3"] for x in rows)
rt_ref = sum(x["retries_T_ref"] for x in rows if x["retries_T_ref"] is not None)
rb_ref = sum(x["retries_B_ref"] for x in rows if x["retries_B_ref"] is not None)
print("\n=== 12-MODEL SUMMARY ===")
print(f"  all_done: {n_done}/12 | failed orbits V3: {ft_tot}/{fb_tot} | retries V3: T={rt_tot:,} B={rb_tot:,} (ref T={rt_ref:,} B={rb_ref:,})")
print(f"  d_kin : mean={np.mean(dks):+.1f}, std={np.std(dks):.1f}, min={np.min(dks):+.1f}, max={np.max(dks):+.1f}")
print(f"  d_mass: mean={np.mean(dms):+.1f}, std={np.std(dms):.1f}, min={np.min(dms):+.1f}, max={np.max(dms):+.1f}")
print(f"  d_tot : mean={np.mean(dts):+.1f}, std={np.std(dts):.1f}, min={np.min(dts):+.1f}, max={np.max(dts):+.1f}")
print(f"  int CPU-h: sum={np.sum(cpus):.2f}h, mean={np.mean(cpus):.2f}h, min={np.min(cpus):.2f}h, max={np.max(cpus):.2f}h")
print(f"  NNLS min : mean={np.mean(nnls):.2f}m, min={np.min(nnls):.2f}m, max={np.max(nnls):.2f}m")
rk_k = spearmanr([x["kinchi2_ref"] for x in rows], [x["kinchi2_v3"] for x in rows])
rk_t = spearmanr([x["chi2_ref"] for x in rows], [x["chi2_v3"] for x in rows])
print(f"  Spearman rank corr: kinchi2={rk_k.statistic:.6f}, chi2={rk_t.statistic:.6f}")

out_json = f"{W}/dr4std/inv/turbo_round_test/run12_v3_summary.json"
with open(out_json, "w") as f:
    json.dump({"total_wall_s": tw, "models": rows}, f, indent=2)
print("Saved:", out_json)
