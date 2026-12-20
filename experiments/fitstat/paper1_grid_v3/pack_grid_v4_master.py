import json
from pathlib import Path
import numpy as np
from astropy.table import Table
from scipy.optimize import minimize_scalar
import sys

sys.path.insert(0, "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid_v4_exact")
from solve_exact_ll_weights import load_star_meta

BASE = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid_v4_exact")
PACK = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/pack_v3_bright_core")
PC_PER_AS = 5494.0 / 206264.806247

def mge_total_mass(fn: str) -> float:
    t = Table.read(PACK / fn)
    I = np.asarray(t["I"], dtype=np.float64)
    s = np.asarray(t["sigma"], dtype=np.float64)
    q = np.asarray(t["q"], dtype=np.float64)
    return float(np.sum(2.0 * np.pi * I * (s * PC_PER_AS) ** 2 * q))

M0_CORED = mge_total_mass("mge_dark_cored.ecsv")
M0_COMPACT = mge_total_mass("mge_sbh_cmc5e3.ecsv")
L0_STARS = mge_total_mass("mge.ecsv")
print(f"M0_cored={M0_CORED:.1f}, M0_compact={M0_COMPACT:.1f}, L0_stars={L0_STARS:.1f}")

# 1. Exact kernel-deconvolved intrinsic data dispersion per radial shell (exact same star CSR kernels!)
meta = load_star_meta(PACK)
shells_core = [
    ("<3.5", 0.0, 3.5), ("3.5-6.5", 3.5, 6.5), ("6.5-10", 6.5, 10.0), ("10-15", 10.0, 15.0),
    ("15-30", 15.0, 30.0), ("30-100", 30.0, 100.0), ("100-300", 100.0, 300.0), (">300", 300.0, 1e6),
]
shells_tens = [
    ("<15", 0.0, 15.0), ("15-60", 15.0, 60.0), ("60-120", 60.0, 120.0),
    ("120-240", 120.0, 240.0), ("240-400", 240.0, 400.0), ("<60", 0.0, 60.0),
]

def _mle_pm_shells(kname: str, shells: list[tuple[str, float, float]]) -> dict:
    m = meta[kname]
    z = np.load(PACK / ("hst_veldist_pm_2dhist.npz" if kname == "hst_pm" else "gaia_veldist_pm_2dhist.npz"))
    h_shape = np.asarray(z["PM_2dhist"]).shape
    k0, k1 = (h_shape[1], h_shape[2]) if h_shape[0] == len(m["rbin"]) else (h_shape[0], h_shape[1])
    ex = np.linspace(-m["vxrange"], m["vxrange"], k0 + 1)
    ey = np.linspace(-m["vyrange"], m["vyrange"], k1 + 1)
    cx = 0.5 * (ex[:-1] + ex[1:])
    cy = 0.5 * (ey[:-1] + ey[1:])
    dvx, dvy = float(ex[1] - ex[0]), float(ey[1] - ey[0])
    # Per-star mean and variance from CSR kernel (exact!)
    indptr, cell, mass, ap_ptr = m["indptr"], m["cell"], m["mass"].astype(np.float64), m["ap_ptr"]
    n_ap = len(m["rbin"])
    n_stars = len(indptr) - 1
    star_ap = np.repeat(np.arange(n_ap, dtype=np.int64), np.diff(ap_ptr))
    # Vectorized per-star moments using np.add.reduceat
    starts = indptr[:-1]
    ix = cell // k1
    iy = cell % k1
    vx_c = cx[ix]
    vy_c = cy[iy]
    msum = np.add.reduceat(mass, starts)
    mx = np.add.reduceat(mass * vx_c, starts) / msum
    my = np.add.reduceat(mass * vy_c, starts) / msum
    ex2 = np.maximum(np.add.reduceat(mass * vx_c * vx_c, starts) / msum - mx * mx - dvx * dvx / 12.0, 0.0)
    ey2 = np.maximum(np.add.reduceat(mass * vy_c * vy_c, starts) / msum - my * my - dvy * dvy / 12.0, 0.0)
    # Remove per-aperture mean velocity (rotation) using aperture-weighted means
    ap_mx = np.zeros(n_ap)
    ap_my = np.zeros(n_ap)
    for a in range(n_ap):
        s0, s1 = ap_ptr[a], ap_ptr[a + 1]
        if s1 > s0:
            ap_mx[a] = np.mean(mx[s0:s1])
            ap_my[a] = np.mean(my[s0:s1])
    dx = mx - ap_mx[star_ap]
    dy = my - ap_my[star_ap]
    r_star = m["rbin"][star_ap]
    out = {}
    for lbl, r0, r1 in shells:
        sel = (r_star >= r0) & (r_star < r1)
        n_s = int(sel.sum())
        if n_s < 5:
            continue
        dx_s, dy_s, ex2_s, ey2_s = dx[sel], dy[sel], ex2[sel], ey2[sel]
        # Exact 1D Gaussian MLE with per-star heteroscedastic variance ex2_s, ey2_s
        v2_all = np.concatenate([dx_s * dx_s, dy_s * dy_s])
        e2_all = np.concatenate([ex2_s, ey2_s])
        def nll(sig: float) -> float:
            tot = sig * sig + e2_all
            return 0.5 * float(np.sum(np.log(tot) + v2_all / tot))
        res = minimize_scalar(nll, bounds=(1.0, 45.0), method="bounded")
        sig = float(res.x)
        # Exact Fisher curvature d2(nll)/dsig2
        tot = sig * sig + e2_all
        info = float(np.sum((2.0 * sig * sig) / (tot * tot)))
        err = 1.0 / np.sqrt(max(info, 1e-12))
        out[lbl] = {
            "r_med": round(float(np.median(r_star[sel])), 3),
            "r_mean": round(float(np.mean(r_star[sel])), 3),
            "n_stars": n_s,
            "sPM": round(sig, 4),
            "sPM_err": round(err, 4),
        }
    return out

def _mle_los_shells(kname: str, shells: list[tuple[str, float, float]]) -> dict:
    m = meta[kname]
    vcent = m["vcent"]
    dv = float(m["dv"])
    indptr, cell, mass, ap_ptr = m["indptr"], m["cell"], m["mass"].astype(np.float64), m["ap_ptr"]
    n_ap = len(m["rbin"])
    star_ap = np.repeat(np.arange(n_ap, dtype=np.int64), np.diff(ap_ptr))
    starts = indptr[:-1]
    vc = vcent[cell]
    msum = np.add.reduceat(mass, starts)
    mv = np.add.reduceat(mass * vc, starts) / msum
    ev2 = np.maximum(np.add.reduceat(mass * vc * vc, starts) / msum - mv * mv - dv * dv / 12.0, 0.0)
    ap_mv = np.zeros(n_ap)
    for a in range(n_ap):
        s0, s1 = ap_ptr[a], ap_ptr[a + 1]
        if s1 > s0:
            ap_mv[a] = np.mean(mv[s0:s1])
    dv_s = mv - ap_mv[star_ap]
    r_star = m["rbin"][star_ap]
    out = {}
    for lbl, r0, r1 in shells:
        sel = (r_star >= r0) & (r_star < r1)
        n_s = int(sel.sum())
        if n_s < 5:
            continue
        v2_all = dv_s[sel] ** 2
        e2_all = ev2[sel]
        def nll(sig: float) -> float:
            tot = sig * sig + e2_all
            return 0.5 * float(np.sum(np.log(tot) + v2_all / tot))
        res = minimize_scalar(nll, bounds=(1.0, 45.0), method="bounded")
        sig = float(res.x)
        tot = sig * sig + e2_all
        info = float(np.sum((2.0 * sig * sig) / (tot * tot)))
        err = 1.0 / np.sqrt(max(info, 1e-12))
        out[lbl] = {
            "r_med": round(float(np.median(r_star[sel])), 3),
            "r_mean": round(float(np.mean(r_star[sel])), 3),
            "n_stars": n_s,
            "sLOS": round(sig, 4),
            "sLOS_err": round(err, 4),
        }
    return out

data_moments = {
    "hst_pm": {"core": _mle_pm_shells("hst_pm", shells_core), "tension": _mle_pm_shells("hst_pm", shells_tens)},
    "gaia_pm": {"core": _mle_pm_shells("gaia_pm", shells_core), "tension": _mle_pm_shells("gaia_pm", shells_tens)},
    "veldist": {"core": _mle_los_shells("veldist", shells_core), "tension": _mle_los_shells("veldist", shells_tens)},
    "rvs": {"core": _mle_los_shells("rvs", shells_core), "tension": _mle_los_shells("rvs", shells_tens)},
}
print("DATA HST core:", {k: f"{v['sPM']:.2f}+/-{v['sPM_err']:.2f}" for k, v in data_moments["hst_pm"]["core"].items()})
print("DATA MUSE core:", {k: f"{v['sLOS']:.2f}+/-{v['sLOS_err']:.2f}" for k, v in data_moments["veldist"]["core"].items()})
print("DATA Gaia core:", {k: f"{v['sPM']:.2f}+/-{v['sPM_err']:.2f}" for k, v in data_moments["gaia_pm"]["core"].items()})

# 2. Collect ALL certified models from all waves
sources = [
    ("cored", "t1_w1_cored_4phi.json", BASE / "cored_output/models"),
    ("cored", "wave2_cored_4phi.json", BASE / "cored_output/models"),
    ("cored", "wave3_cored_profile_4phi.json", BASE / "cored_output/models"),
    ("cored", "wave4_closure_4phi.json", BASE / "cored_output/models"),
    ("cored", "wave4b_r19_spine_4phi.json", BASE / "cored_output/models"),
    ("cored", "wave4c_r18_spine_4phi.json", BASE / "cored_output/models"),
    ("compact", "wave2_compact_4phi_n13.json", BASE / "compact_output/models"),
    ("compact", "wave3_compact_profile_4phi.json", BASE / "compact_output/models"),
    ("compact", "wave5_cmc_p990_4phi.json", BASE / "compact_output/models"),
    ("compact", "wave5b_cmc_ridge_4phi.json", BASE / "compact_output/models"),
]
seen = {}
for fam, fn, mroot in sources:
    fp = BASE / fn
    if not fp.is_file():
        print(f"NOTE: {fn} not present yet, scanning individual model dirs if any")
        continue
    raw = json.loads(fp.read_text())
    for r0 in raw["models"]:
        # the per-model result is authoritative (re-certified in place); wave JSONs are sweep-time snapshots
        rf = mroot / r0["id"] / "exact_ll_result.json"
        r = json.loads(rf.read_text()) if rf.is_file() else r0
        r.setdefault("id", r0["id"])
        key = (fam, r["id"])
        wfile = mroot / r["id"] / "orbit_weights_exact_ll.ecsv"
        f_box = None
        if wfile.is_file():
            w = np.asarray(Table.read(wfile)["weights"], dtype=np.float64)
            f_box = round(float(w[30000:].sum()), 5)
        r_copy = dict(r)
        r_copy["family"] = fam
        r_copy["wave"] = fn
        r_copy["f_box"] = f_box
        m0 = M0_CORED if fam == "cored" else M0_COMPACT
        r_copy["m_dark_msun"] = round(float(r["spec"]["mscale_sbh"]) * m0, 1)
        seen[key] = r_copy

# Also pick up any finished wave4c individual models if wave4c json not written yet
w4c_spec = BASE / "spec_wave4c_r18_spine.json"
if w4c_spec.is_file() and not (BASE / "wave4c_r18_spine_4phi.json").is_file():
    for sp in json.loads(w4c_spec.read_text()):
        key = ("cored", sp["id"])
        rf = BASE / "cored_output/models" / sp["id"] / "exact_ll_result.json"
        if key not in seen and rf.is_file():
            r = json.loads(rf.read_text())
            w = np.asarray(Table.read(BASE / "cored_output/models" / sp["id"] / "orbit_weights_exact_ll.ecsv")["weights"], dtype=np.float64)
            r["id"] = sp["id"]
            r["spec"] = sp
            r["family"] = "cored"
            r["wave"] = "wave4c_r18_spine_4phi.json"
            r["f_box"] = round(float(w[30000:].sum()), 5)
            r["m_dark_msun"] = round(float(sp["mscale_sbh"]) * M0_CORED, 1)
            seen[key] = r

models = list(seen.values())
print(f"Total unique certified models packed: {len(models)} (cored={sum(m['family']=='cored' for m in models)}, compact={sum(m['family']=='compact' for m in models)})")

# Compute sigma_mc summary
by_id = {(m["family"], m["id"]): m for m in models}
sig10 = [by_id[("cored", k)]["total_m2lnL_ext"] for k in ("sigmc_s0042", "sigmc_s1337", "sigmc_s4242")]
sig22 = [by_id[("cored", k)]["total_m2lnL_ext"] for k in ("w3c_sp_bh22000", "w4c_sigmc22k_s0042", "w4c_sigmc22k_s1337")]
sigmc_summary = {
    "at_10k": {"ids": ["sigmc_s0042", "sigmc_s1337", "sigmc_s4242"], "values": sig10, "sd": round(float(np.std(sig10, ddof=1)), 4)},
    "at_22k": {"ids": ["w3c_sp_bh22000", "w4c_sigmc22k_s0042", "w4c_sigmc22k_s1337"], "values": sig22, "sd": round(float(np.std(sig22, ddof=1)), 4)},
    "pooled_sd": round(float(np.sqrt(0.5 * (np.var(sig10, ddof=1) + np.var(sig22, ddof=1)))), 4),
}
print("sigma_mc summary:", sigmc_summary)

bundle = {
    "meta": {
        "m0_cored_msun": M0_CORED,
        "m0_compact_msun": M0_COMPACT,
        "l0_stars_lsun": L0_STARS,
        "dist_pc": 5494.0,
        "n_models": len(models),
    },
    "sigma_mc": sigmc_summary,
    "data_moments": data_moments,
    "models": models,
}
out = BASE / "grid_v4_exact_master_bundle.json"
out.write_text(json.dumps(bundle, indent=1))
print(f"Wrote {out} ({out.stat().st_size / 1024:.1f} KB)")
