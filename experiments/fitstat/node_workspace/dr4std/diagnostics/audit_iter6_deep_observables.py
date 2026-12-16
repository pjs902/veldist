#!/usr/bin/env python3
"""Part 2 Deep Read-Only Scientific Audit of dr4grid iter 6 (dynamite-turbo v3)
vs Legacy iter 0..5 models.

Strictly ZERO writes inside $W/dr4std/grid/NGC5139_output/.
For each audited model, decompresses the 6 .dat.bz2 files in parallel into an
isolated temp dir ($W/turbo-v4-proto/audit_tmp/), runs a SINGLE pass of
construct_gram_and_rhs_blockwise(rhs_only=True, chi2_w=w) with an observer on
_prepare_kinematic_block to capture BOTH:
  - Exact per-dataset chi2 & constraint row counts (independent verification
    against all_models.ecsv to <0.1)
  - Exact data-vs-model observables & radial dispersion profiles across all 5
    datasets (MUSE veldist, HST PM, LVM, Gaia PM, Gaia RVS)
  - Intrinsic & projected mass residuals + orbit family composition
Then cleans up the temp dir immediately and generates diagnostic plots.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gc
import json
import logging
import os
import shutil
import subprocess
import sys
import time
import numpy as np
import yaml
from astropy.table import Table

W = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"
sys.path.insert(0, f"{W}/dynamite-turbo")

GRID = f"{W}/dr4std/grid"
OUT = f"{GRID}/NGC5139_output"
AUDIT_DIR = f"{W}/dr4std/inference/dr4grid_posterior/audit_iter6"
TMP_ROOT = f"{W}/turbo-v4-proto/audit_tmp"


def _moments_1d(v_centers: np.ndarray, hist: np.ndarray):
    h = np.clip(np.asarray(hist, dtype=np.float64), 0.0, None)
    s = h.sum(axis=1, keepdims=True)
    p = np.divide(h, s, out=np.zeros_like(h), where=s > 0)
    mu = np.sum(p * v_centers[None, :], axis=1)
    var = np.sum(p * (v_centers[None, :] - mu[:, None]) ** 2, axis=1)
    return mu, np.sqrt(np.clip(var, 0.0, None))


def _moments_2d(vx_c: np.ndarray, vy_c: np.ndarray, hist2d: np.ndarray):
    h = np.clip(np.asarray(hist2d, dtype=np.float64), 0.0, None)
    hx = h.sum(axis=2)
    hy = h.sum(axis=1)
    _, sx = _moments_1d(vx_c, hx)
    _, sy = _moments_1d(vy_c, hy)
    return sx, sy, np.sqrt(0.5 * (sx ** 2 + sy ** 2))


def _get_lvm_radii(input_dir: str, n_ap: int) -> np.ndarray:
    """Compute LVM bin centroid radii from lvm_aperture.dat + lvm_bins.dat."""
    ap_path = os.path.join(input_dir, "lvm_aperture.dat")
    bn_path = os.path.join(input_dir, "lvm_bins.dat")
    if not (os.path.exists(ap_path) and os.path.exists(bn_path)):
        return np.arange(1, n_ap + 1, dtype=float)
    try:
        # Parse boxed aperture grid: line 1 comment, line 2 x0 y0, line 3 dx dy, line 4 angle, line 5 nx ny
        lines = [l.strip() for l in open(ap_path) if l.strip() and not l.strip().startswith("#")]
        x0, y0 = map(float, lines[0].split()[:2])
        lx, ly = map(float, lines[1].split()[:2])
        ang = float(lines[2].split()[0])
        nx, ny = map(int, lines[3].split()[:2])
        blines = [l.strip() for l in open(bn_path) if l.strip() and not l.strip().startswith("#")]
        # First line is total pixel count nx*ny
        vals = []
        for ln in blines[1:]:
            vals.extend(int(x) for x in ln.split())
        bins = np.asarray(vals, dtype=int).reshape(ny, nx)
        dx, dy = lx / nx, ly / ny
        xs = x0 + (np.arange(nx) + 0.5) * dx
        ys = y0 + (np.arange(ny) + 0.5) * dy
        XX, YY = np.meshgrid(xs, ys)
        r_out = np.full(n_ap, np.nan)
        for bid in range(1, n_ap + 1):
            mk = bins == bid
            if np.any(mk):
                r_out[bid - 1] = np.hypot(np.mean(XX[mk]), np.mean(YY[mk]))
        return r_out
    except Exception:
        return np.arange(1, n_ap + 1, dtype=float)


def _stage_uncompressed_model(rel_dir: str, tag: str) -> tuple[str, str]:
    """Decompress the 6 .dat.bz2 files in parallel into TMP_ROOT/<tag>/ (zero writes to OUT)."""
    orb_name, ml_name = rel_dir.strip("/").split("/")
    src_orb = os.path.join(OUT, "models", orb_name)
    src_dat = os.path.join(src_orb, "datfil")

    stage_root = os.path.join(TMP_ROOT, tag)
    if os.path.exists(stage_root):
        shutil.rmtree(stage_root)
    dst_out = os.path.join(stage_root, "NGC5139_output")
    dst_orb = os.path.join(dst_out, "models", orb_name)
    dst_dat = os.path.join(dst_orb, "datfil")
    os.makedirs(dst_dat, exist_ok=True)
    os.makedirs(os.path.join(dst_orb, ml_name), exist_ok=True)

    # Copy all_models.ecsv & plots/metadata dir minimally
    shutil.copy2(os.path.join(OUT, "all_models.ecsv"), os.path.join(dst_out, "all_models.ecsv"))
    # Symlink infil and small metadata files
    if os.path.exists(os.path.join(src_orb, "infil")):
        os.symlink(os.path.join(src_orb, "infil"), os.path.join(dst_orb, "infil"))
    for fn in ("mass_qgrid.ecsv", "mass_radmass.ecsv", "orblib_parset.md5", "start_grid.json"):
        sp = os.path.join(src_dat, fn)
        if os.path.exists(sp):
            os.symlink(sp, os.path.join(dst_dat, fn))
    # Symlink orbit_weights.ecsv
    shutil.copy2(os.path.join(src_orb, ml_name, "orbit_weights.ecsv"), os.path.join(dst_orb, ml_name, "orbit_weights.ecsv"))

    # Decompress the 6 .dat.bz2 files in parallel (or symlink if already .dat)
    targets = [
        "orblib_qgrid.dat", "orblib_losvd_hist.dat", "orblib_pm_hist.dat",
        "orblibbox_qgrid.dat", "orblibbox_losvd_hist.dat", "orblibbox_pm_hist.dat",
    ]
    def _prep_one(fname: str):
        raw_p = os.path.join(src_dat, fname)
        bz_p = raw_p + ".bz2"
        dst_p = os.path.join(dst_dat, fname)
        if os.path.exists(raw_p):
            os.symlink(raw_p, dst_p)
        elif os.path.exists(bz_p):
            with open(dst_p, "wb") as fout:
                subprocess.run(["bzip2", "-dc", bz_p], stdout=fout, check=True)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(_prep_one, targets))

    # Write isolated config pointing to dst_out
    cfg = yaml.safe_load(open(f"{GRID}/config_turbo_v3.yaml"))
    cfg["io_settings"]["output_directory"] = dst_out + "/"
    cfg_path = os.path.join(stage_root, "config.yaml")
    with open(cfg_path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return stage_root, cfg_path, time.perf_counter() - t0


def _audit_single_model(idx_m: int, label: str, rel_dir: str) -> str:
    """Audit one model in an isolated process (zero writes to live NGC5139_output)."""
    logging.disable(logging.WARNING)
    import dynamite as dyn
    from dynamite import weight_solvers as ws_mod

    os.makedirs(AUDIT_DIR, exist_ok=True)
    os.makedirs(TMP_ROOT, exist_ok=True)

    tbl_full = Table.read(f"{OUT}/all_models.ecsv")
    dir_to_row = {str(r["directory"]).strip(): i for i, r in enumerate(tbl_full)}
    if rel_dir not in dir_to_row:
        raise KeyError(f"{rel_dir} not found in all_models.ecsv")
    row_idx = dir_to_row[rel_dir]
    row = tbl_full[row_idx]
    tag = f"m{idx_m}"
    print(f"\n--- AUDITING {label} ({rel_dir}) ---", flush=True)
    stage_root, cfg_path, dt_decomp = _stage_uncompressed_model(rel_dir, tag)
    print(f"  [{label}] Staged uncompressed orblib in {dt_decomp:.1f}s (zero writes to live grid)", flush=True)

    try:
        t0 = time.perf_counter()
        c = dyn.config_reader.Configuration(cfg_path, reset_logging=False, reset_existing_output=False)
        stars = c.system.get_unique_triaxial_visible_component()
        kin_list = stars.kinematic_data
        m = c.all_models.get_model_from_row(row_idx)
        wt = Table.read(os.path.join(OUT, "models", rel_dir, "orbit_weights.ecsv"))
        w = np.asarray(wt["weights"], dtype=np.float64)
        w_f32 = w.astype(np.float32)

        orblib = dyn.orblib.LegacyOrbitLibrary(config=c, mod_dir=m.directory_noml, parset=m.parset)
        ws = ws_mod.NNLS(config=c, model=m)

        captured_mod = {}
        captured_vgrid = {}
        orig_prep = ws._prepare_kinematic_block

        def _wrapped_prep(kins, orb_veldist, obs_tuple, prj_mass_slice, ap0=0):
            obs_k, err_k, orb_k = orig_prep(kins, orb_veldist, obs_tuple, prj_mass_slice, ap0=ap0)
            kname = kins.name
            if type(kins).__name__ == "ProperMotions":
                # Fast float32 BLAS sgemv: orb_veldist.y shape (n_orbs, n_vx, n_vy, n_ap_group)
                y_grp = np.asarray(orb_veldist.y, dtype=np.float32)
                n_o, n_vx, n_vy, n_ap_g = y_grp.shape
                mod_flat = w_f32 @ y_grp.reshape(n_o, -1)
                mod_grp = np.moveaxis(mod_flat.reshape(n_vx, n_vy, n_ap_g), 2, 0).astype(np.float64)
                captured_mod.setdefault(kname, []).append((ap0, mod_grp))
                if kname not in captured_vgrid:
                    vx = np.asarray(orb_veldist.x[0], dtype=float) if isinstance(orb_veldist.x, (list, tuple)) else np.asarray(orb_veldist.vx, dtype=float)
                    vy = np.asarray(orb_veldist.x[1], dtype=float) if isinstance(orb_veldist.x, (list, tuple)) else np.asarray(orb_veldist.vy, dtype=float)
                    captured_vgrid[kname] = (vx, vy)
            else:
                y_all = np.asarray(orb_veldist.y, dtype=np.float64)
                n_o, n_v, n_ap_g = y_all.shape
                mod_1d = (w @ y_all.reshape(n_o, -1)).reshape(n_v, n_ap_g).T
                captured_mod[kname] = mod_1d
                captured_vgrid[kname] = np.asarray(orb_veldist.x, dtype=float)
            return obs_k, err_k, orb_k

        ws._prepare_kinematic_block = _wrapped_prep
        gp = ws.construct_gram_and_rhs_blockwise(orblib, rhs_only=True, chi2_w=w)

        chi2_by_tag = {str(k): float(v) for k, v in (gp.chi2_by_tag or {}).items()}
        chi2_row0 = float((float(gp.row0_vec @ w) - float(gp.b0)) ** 2)
        chi2_by_tag["total_mass_row0"] = chi2_row0

        im_obs = np.asarray(ws.intrinsic_masses, dtype=np.float64).ravel()
        orb_im = np.reshape(orblib.intrinsic_masses, (orblib.n_orbs, -1))
        im_mod = w @ orb_im
        core_mask = im_obs > 1e-4 * im_obs.max()
        im_rel_core = np.abs(im_mod[core_mask] - im_obs[core_mask]) / im_obs[core_mask]
        im_rel_all = np.abs(im_mod - im_obs) / np.maximum(im_obs, 1e-30)

        n_int = im_obs.size
        pm_res_norm = gp.A_mass[n_int:] @ w - gp.b_mass[n_int:]
        pm_chi2_check = float(np.sum(pm_res_norm ** 2))
        pm_rel = np.abs(pm_res_norm) * float(ws.projected_mass_error)

        # Separate projected-mass chi2 out of set0/..set4/ so recomp_kin matches table kinchi2
        mass_tags = {k: v for k, v in chi2_by_tag.items() if any(s in k.lower() for s in ("int", "prj", "proj", "mass"))}
        kin_tags = {k: v for k, v in chi2_by_tag.items() if k not in mass_tags}
        recomp_tot = sum(chi2_by_tag.values())
        recomp_kin = sum(kin_tags.values()) - pm_chi2_check
        tbl_tot = float(row["chi2"])
        tbl_kin = float(row["kinchi2"])

        # DYNAMITE combine_and_mirror_orblibs interlaces +L/-L tubes as even/odd indices
        n3 = len(w) // 3
        orb_fracs = {
            "tube_pos": float(w[0:2*n3:2].sum()),
            "tube_neg": float(w[1:2*n3:2].sum()),
            "box": float(w[2*n3:].sum()),
        }

        mod_prof = {}
        data_prof = {}
        in_dir = c.settings.io_settings["input_directory"]
        for k in kin_list:
            kn = k.name
            if type(k).__name__ == "ProperMotions":
                chunks = sorted(captured_mod[kn], key=lambda z: z[0])
                mod_2d = np.concatenate([z[1] for z in chunks], axis=0)
                vx_c, vy_c = captured_vgrid[kn]
                sx_m, sy_m, s2d_m = _moments_2d(vx_c, vy_c, mod_2d)
                r_ap = np.hypot(np.asarray(k.data["xbin"], dtype=float), np.asarray(k.data["ybin"], dtype=float))
                mod_prof[kn] = {"r": r_ap.tolist(), "sx_m": sx_m.tolist(), "sy_m": sy_m.tolist(), "s2d_m": s2d_m.tolist()}
                obs_2d = np.asarray(k.data["PM_2dhist"], dtype=np.float64)
                if obs_2d.shape[0] != len(r_ap) and obs_2d.shape[-1] == len(r_ap):
                    obs_2d = np.moveaxis(obs_2d, -1, 0)
                vxr = float(np.asarray(k.data["vxrange"]).ravel()[0])
                vyr = float(np.asarray(k.data["vyrange"]).ravel()[0])
                vx_e = np.linspace(-vxr, vxr, obs_2d.shape[1] + 1)
                vy_e = np.linspace(-vyr, vyr, obs_2d.shape[2] + 1)
                vx_d = 0.5 * (vx_e[:-1] + vx_e[1:])
                vy_d = 0.5 * (vy_e[:-1] + vy_e[1:])
                sx_d, sy_d, s2d_d = _moments_2d(vx_d, vy_d, obs_2d)
                data_prof[kn] = {
                    "r": r_ap.tolist(), "sx_d": sx_d.tolist(), "sy_d": sy_d.tolist(),
                    "s2d_d": s2d_d.tolist(), "n_ap": int(len(r_ap)),
                }
            elif type(k).__name__ == "BayesLOSVD":
                v_c = captured_vgrid[kn]
                mu_m, sig_m = _moments_1d(v_c, captured_mod[kn])
                r_ap = np.hypot(np.asarray(k.data["xbin"], dtype=float), np.asarray(k.data["ybin"], dtype=float))
                mod_prof[kn] = {"r": r_ap.tolist(), "mu_m": mu_m.tolist(), "sig_m": sig_m.tolist()}
                obs_losvd = np.asarray(k.data["losvd"], dtype=np.float64)
                v_d = v_c if len(v_c) == obs_losvd.shape[1] else np.linspace(v_c[0], v_c[-1], obs_losvd.shape[1])
                mu_d, sig_d = _moments_1d(v_d, obs_losvd)
                sig_tbl = np.asarray(k.data["sigma"], dtype=float) if "sigma" in k.data.colnames else sig_d
                data_prof[kn] = {
                    "r": r_ap.tolist(), "mu_d": mu_d.tolist(), "sig_d": sig_d.tolist(),
                    "sig_tbl": sig_tbl.tolist(), "n_ap": int(len(r_ap)),
                }
            elif type(k).__name__ == "GaussHermite":
                v_c = captured_vgrid[kn]
                mu_m, sig_m = _moments_1d(v_c, captured_mod[kn])
                r_ap = _get_lvm_radii(in_dir, len(k.data))
                mod_prof[kn] = {"r": r_ap.tolist(), "mu_m": mu_m.tolist(), "sig_m": sig_m.tolist()}
                data_prof[kn] = {
                    "r": r_ap.tolist(),
                    "mu_d": np.asarray(k.data["v"], dtype=float).tolist(),
                    "sig_d": np.asarray(k.data["sigma"], dtype=float).tolist(),
                    "dsig_d": np.asarray(k.data["dsigma"], dtype=float).tolist(),
                    "n_ap": int(len(k.data)),
                }

        dt_eval = time.perf_counter() - t0
        summary = {
            "label": label,
            "directory": rel_dir,
            "table_kinchi2": tbl_kin,
            "recomp_kinchi2": recomp_kin,
            "delta_recomp_kin": recomp_kin - tbl_kin,
            "table_chi2": tbl_tot,
            "recomp_chi2": recomp_tot,
            "delta_recomp_tot": recomp_tot - tbl_tot,
            "chi2_by_tag": chi2_by_tag,
            "im_core_med_rel": float(np.median(im_rel_core)),
            "im_core_p95_rel": float(np.percentile(im_rel_core, 95)),
            "im_all_p95_rel": float(np.percentile(im_rel_all, 95)),
            "pm_chi2_check": pm_chi2_check,
            "pm_med_rel": float(np.median(pm_rel)),
            "pm_p95_rel": float(np.percentile(pm_rel, 95)),
            "orb_fracs": orb_fracs,
            "eval_s": round(dt_eval, 1),
        }
        out_p = f"{AUDIT_DIR}/part2_{tag}.json"
        with open(out_p, "w") as f:
            json.dump({"summary": summary, "profiles_data": data_prof, "profiles_mod": mod_prof}, f)
        print(
            f"  [{label}] RECOMP CHECK: table_kin={tbl_kin:.2f} vs recomp={recomp_kin:.2f} (diff={recomp_kin-tbl_kin:+.3f}) | "
            f"table_tot={tbl_tot:.2f} vs recomp={recomp_tot:.2f} (diff={recomp_tot-tbl_tot:+.3f}) | eval={dt_eval:.1f}s",
            flush=True,
        )
        print(f"  [{label}] PER-TAG CHI2: {json.dumps({k: round(v, 1) for k, v in chi2_by_tag.items()})}", flush=True)
        return out_p
    finally:
        shutil.rmtree(stage_root, ignore_errors=True)
        gc.collect()


def audit_models():
    os.makedirs(AUDIT_DIR, exist_ok=True)
    os.makedirs(TMP_ROOT, exist_ok=True)

    target_dirs = [
        ("Turbo#1 006_007", "orblib_006_007/ml02.95/"),
        ("Turbo#2 006_008", "orblib_006_008/ml02.86/"),
        ("Turbo#3 006_010", "orblib_006_010/ml02.82/"),
        ("Legacy#1 005_004", "orblib_005_004/ml02.82/"),
        ("Legacy#2 005_003", "orblib_005_003/ml03.02/"),
    ]

    # Single-model worker mode when invoked with --worker <idx>
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        idx_m = int(sys.argv[2])
        label, rel_dir = target_dirs[idx_m]
        _audit_single_model(idx_m, label, rel_dir)
        return

    # Coordinator: run all 5 models in parallel subprocesses (each isolated, 4 threads)
    t_all = time.perf_counter()
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "4"
    env["MKL_NUM_THREADS"] = "4"
    env["OPENBLAS_NUM_THREADS"] = "1"
    for bad in ("KMP_INIT_AT_FORK", "KMP_AFFINITY", "OMP_PROC_BIND"):
        env.pop(bad, None)

    procs = []
    for idx_m in range(len(target_dirs)):
        p = subprocess.Popen([sys.executable, "-u", __file__, "--worker", str(idx_m)], env=env)
        procs.append((idx_m, p))
    for idx_m, p in procs:
        rc = p.wait()
        if rc != 0:
            raise RuntimeError(f"Worker {idx_m} ({target_dirs[idx_m][0]}) failed with rc={rc}")

    all_summaries = {}
    profiles_data = {}
    profiles_mod = {}
    for idx_m, (label, _rel_dir) in enumerate(target_dirs):
        d = json.load(open(f"{AUDIT_DIR}/part2_m{idx_m}.json"))
        all_summaries[label] = d["summary"]
        profiles_mod[label] = d["profiles_mod"]
        if not profiles_data:
            profiles_data = d["profiles_data"]

    shutil.rmtree(TMP_ROOT, ignore_errors=True)
    with open(f"{AUDIT_DIR}/part2_deep_audit.json", "w") as f:
        json.dump({"summaries": all_summaries, "profiles_data": profiles_data, "profiles_mod": profiles_mod}, f, indent=2)

    ref = all_summaries["Legacy#1 005_004"]
    print(f"\n=== ALL 5 MODELS AUDITED IN {time.perf_counter() - t_all:.1f}s ===", flush=True)
    print("\n=== PER-DATASET DELTA CHI2 vs Legacy#1 (orblib_005_004) ===", flush=True)
    tags = sorted(ref["chi2_by_tag"].keys())
    hdr = f"{'Model':18s} | {'kinchi2':>9s} | " + " | ".join(f"{tg:>12s}" for tg in tags)
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for label, s in all_summaries.items():
        vals = " | ".join(f"{s['chi2_by_tag'].get(tg, 0.0) - ref['chi2_by_tag'].get(tg, 0.0):+12.1f}" for tg in tags)
        print(f"{label:18s} | {s['recomp_kinchi2']:9.1f} | {vals}", flush=True)

    make_plots(all_summaries, profiles_data, profiles_mod)


def make_plots(all_summaries, profiles_data, profiles_mod, out_dir: str = AUDIT_DIR):
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["text.usetex"] = False
    matplotlib.rcParams["font.size"] = 10
    matplotlib.rcParams["axes.titlesize"] = 11
    matplotlib.rcParams["axes.labelsize"] = 10
    matplotlib.rcParams["xtick.labelsize"] = 9
    matplotlib.rcParams["ytick.labelsize"] = 9
    import matplotlib.pyplot as plt

    # --- Plot 1: Per-dataset Delta chi2, mass residuals, orbit family fractions ---
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2), dpi=150)
    ref = all_summaries["Legacy#1 005_004"]
    kin_tags = [t for t in sorted(ref["chi2_by_tag"].keys()) if not any(w in t.lower() for w in ("int", "prj", "proj", "mass"))]
    tag_labels = {"set0/": "MUSE", "set1/": "HST PM", "set2/": "LVM", "set3/": "Gaia PM", "set4/": "Gaia RVS"}
    models = list(all_summaries.keys())
    x = np.arange(len(kin_tags))
    width = 0.19
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#444444", "#9467bd"]

    ax = axes[0]
    plot_models = [m for m in models if m != "Legacy#1 005_004"]
    for mi, mname in enumerate(plot_models):
        deltas = [all_summaries[mname]["chi2_by_tag"].get(t, 0.0) - ref["chi2_by_tag"].get(t, 0.0) for t in kin_tags]
        ax.bar(x + (mi - 1.5) * width, deltas, width=width, label=mname, color=colors[mi % len(colors)])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([tag_labels.get(t, t) for t in kin_tags], rotation=20, ha="right")
    ax.set_ylabel(r"$\Delta \chi^2$ vs Legacy #1 (005_004)")
    ax.set_title(r"Per-Dataset $\Delta\chi^2$ (neg. = better)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[1]
    xm = np.arange(len(models))
    im_med = [100 * all_summaries[m]["im_core_med_rel"] for m in models]
    im_p95 = [100 * all_summaries[m]["im_core_p95_rel"] for m in models]
    pm_p95 = [100 * all_summaries[m]["pm_p95_rel"] for m in models]
    ax.bar(xm - 0.25, im_med, width=0.25, label="Intr. core median %", color="#2ca02c")
    ax.bar(xm, im_p95, width=0.25, label="Intr. core p95 %", color="#1f77b4")
    ax.bar(xm + 0.25, pm_p95, width=0.25, label="Proj. mass p95 %", color="#ff7f0e")
    ax.set_xticks(xm)
    ax.set_xticklabels([m.replace(" ", "\n") for m in models], fontsize=8)
    ax.set_ylabel("Relative mass residual (%)")
    ax.set_title("3D Intrinsic & 2D Projected Mass Fidelity")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[2]
    tp = [100 * all_summaries[m]["orb_fracs"]["tube_pos"] for m in models]
    tn = [100 * all_summaries[m]["orb_fracs"]["tube_neg"] for m in models]
    bx = [100 * all_summaries[m]["orb_fracs"]["box"] for m in models]
    ax.bar(xm, tp, label="Slot 0..15k", color="#1f77b4")
    ax.bar(xm, tn, bottom=tp, label="Slot 15k..30k", color="#aec7e8")
    ax.bar(xm, bx, bottom=np.array(tp) + np.array(tn), label="Slot 30k..45k", color="#ff7f0e")
    ax.set_xticks(xm)
    ax.set_xticklabels([m.replace(" ", "\n") for m in models], fontsize=8)
    ax.set_ylabel("Orbit weight fraction (%)")
    ax.set_title("Orbit Weight Split (sum = 100%)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    fig.tight_layout(w_pad=2.2)
    p1 = f"{out_dir}/audit_iter6_chi2_and_mass.png"
    plt.savefig(p1)
    plt.close(fig)

    # --- Plot 2: 5-dataset radial dispersion profiles (Data vs Legacy#1 vs Turbo#1/#2/#3) ---
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 9.6), dpi=150)
    axes_flat = axes.ravel()
    show_models = [
        ("Legacy#1 005_004", "k--", 2.0),
        ("Turbo#1 006_007", "#1f77b4", 1.9),
        ("Turbo#2 006_008", "#d62728", 1.6),
        ("Turbo#3 006_010", "#2ca02c", 1.4),
    ]
    ds_order = ["veldist", "hst_pm", "lvm", "gaia_pm", "rvs"]
    ds_titles = {
        "veldist": "MUSE LOSVD (veldist)",
        "hst_pm": "HST Proper Motions (2D σ)",
        "lvm": "LVM Gauss-Hermite (σ)",
        "gaia_pm": "Gaia DR4 PM (2D σ)",
        "rvs": "Gaia DR4 RVS (LOSVD σ)",
    }

    for idx, dname in enumerate(ds_order):
        ax = axes_flat[idx]
        if dname not in profiles_data:
            ax.set_visible(False)
            continue
        pd = profiles_data[dname]
        r = np.asarray(pd["r"], dtype=float)
        if dname in ("hst_pm", "gaia_pm"):
            y_d = np.asarray(pd["s2d_d"], dtype=float)
            mkey = "s2d_m"
            ylabel = r"$\sigma_{\rm PM, 2D}$ [km s$^{-1}$]"
        else:
            y_d = np.asarray(pd.get("sig_tbl", pd["sig_d"]), dtype=float)
            mkey = "sig_m"
            ylabel = r"$\sigma_{\rm LOS}$ [km s$^{-1}$]"

        order = np.argsort(r)
        r_s, y_ds = r[order], y_d[order]
        pos_r = r_s[np.isfinite(r_s) & (r_s > 0)]
        use_log = len(pos_r) > 0 and (np.nanmax(pos_r) / np.nanmin(pos_r) > 8)
        if len(r_s) >= 20:
            if use_log:
                edges = np.geomspace(np.nanmin(pos_r) * 0.999, np.nanmax(pos_r) * 1.001, 14)
            else:
                edges = np.linspace(np.nanmin(r_s) * 0.999, np.nanmax(r_s) * 1.001, 13)
        else:
            edges = None

        if np.any(np.isfinite(y_ds)):
            ax.scatter(r_s, y_ds, s=9, alpha=0.28, color="gray", label="Data (per bin)")
            if edges is not None:
                rc, yc = [], []
                for e0, e1 in zip(edges[:-1], edges[1:]):
                    mk = (r_s >= e0) & (r_s <= e1) & np.isfinite(y_ds)
                    if np.sum(mk) > 0:
                        rc.append(np.median(r_s[mk])); yc.append(np.median(y_ds[mk]))
                ax.plot(rc, yc, "o-", color="#222222", lw=2.0, ms=4, label="Data (radial med.)")
        for mname, sty, lw in show_models:
            if mname not in profiles_mod or dname not in profiles_mod[mname]:
                continue
            ym = np.asarray(profiles_mod[mname][dname][mkey], dtype=float)[order]
            if edges is not None:
                rc, mc = [], []
                for e0, e1 in zip(edges[:-1], edges[1:]):
                    mk = (r_s >= e0) & (r_s <= e1) & np.isfinite(ym)
                    if np.sum(mk) > 0:
                        rc.append(np.median(r_s[mk])); mc.append(np.median(ym[mk]))
                ax.plot(rc, mc, sty, lw=lw, label=mname)
            else:
                ax.plot(r_s, ym, sty, lw=lw, label=mname)

        if use_log:
            ax.set_xscale("log")
        ax.set_xlabel("Projected Radius [arcsec]")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ds_titles[dname]} (N_ap={pd['n_ap']})")
        ax.grid(alpha=0.25)
        if idx == 0:
            ax.legend(fontsize=7.5, loc="upper right")

    ax = axes_flat[5]
    for dname, col in [("veldist", "#1f77b4"), ("hst_pm", "#ff7f0e"), ("lvm", "#2ca02c"), ("gaia_pm", "#d62728"), ("rvs", "#9467bd")]:
        if dname not in profiles_data:
            continue
        r = np.asarray(profiles_data[dname]["r"], dtype=float)
        mkey = "s2d_m" if dname in ("hst_pm", "gaia_pm") else "sig_m"
        order = np.argsort(r)
        r_s = r[order]
        for mname, alpha, ls in [("Turbo#1 006_007", 0.95, "-"), ("Legacy#1 005_004", 0.75, "--")]:
            ym = np.asarray(profiles_mod[mname][dname][mkey], dtype=float)[order]
            if len(r_s) >= 16:
                edges = np.unique(np.quantile(r_s[np.isfinite(r_s)], np.linspace(0, 1, 10)))
                rc, mc = [], []
                for e0, e1 in zip(edges[:-1], edges[1:]):
                    msk = (r_s >= e0) & (r_s <= e1) & np.isfinite(ym)
                    if np.sum(msk) > 0:
                        rc.append(np.median(r_s[msk])); mc.append(np.median(ym[msk]))
                ax.plot(rc, mc, ls=ls, color=col, alpha=alpha, lw=1.7, label=dname if ls == "-" else None)
            else:
                ax.plot(r_s, ym, ls=ls, color=col, alpha=alpha, lw=1.7, label=dname if ls == "-" else None)
    ax.set_xscale("log")
    ax.set_xlabel("Projected Radius [arcsec]")
    ax.set_ylabel(r"Model $\sigma(R)$ [km s$^{-1}$]")
    ax.set_title("Global Profile Stitch (solid=Turbo#1, dash=Legacy#1)")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.25)

    fig.tight_layout(w_pad=2.2, h_pad=2.0)
    p2 = f"{out_dir}/audit_iter6_kinematic_profiles.png"
    plt.savefig(p2)
    plt.close(fig)
    print(f"\nSaved plots:\n  {p1}\n  {p2}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--plot-only":
        jp = sys.argv[2]
        d = json.load(open(jp))
        make_plots(d["summaries"], d["profiles_data"], d["profiles_mod"], out_dir=os.path.dirname(os.path.abspath(jp)))
    else:
        audit_models()
