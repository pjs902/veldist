#!/usr/bin/env python3
"""IMBH diagnosis, option 2 ("core_tail"): a central HST proper-motion set that keeps the high-velocity tail.

Design (docs/imbh-diagnosis-2026-12-20/11-core-tail-set.md):
- Core region C = the 7 innermost production HST apertures (0-based 9, 4, 67, 24, 254, 30, 199; 31 pixels of 5",
  775 arcsec^2, equivalent radius 15.7"). Using whole production apertures means the main HST set only loses
  those 7 apertures; the other 1,399 keep their pixels, stars and histograms bit for bit.
- Sample inside C: every star passing EITHER the oMEGACat hq-astrometry flag (Test-3 "quality" mask, no CMD/
  membership cut) OR the Haeberle+24 fast-star astrometric cuts ("qa", forecast/prep_stars.py). One rule for all
  velocities: all 7 Haeberle fast stars pass qa, so they enter without a velocity-dependent exception.
- Bins: 0.5" pixels inside C, grouped into equal-count annuli about AvdM10 (or the HB26 position, --centre hb26),
  the first annulus one bin, later annuli split into equal-count angular sectors; ~TARGET stars per bin.
- veldist: gg_core + multinomial floor, production NUTS settings, but K = 41 cells of 7.20 km/s (+-147.6 km/s),
  and a field-star mixture folded into the design matrix (exact because the cell masses sum to 1):
      M'_ik = (1 - eps_b) M_ik + eps_b h^2 f_field(v_i),  eps_b = Sigma_field * Area_b / N_b
  with the field PM Gaussian and surface density from t3_pack_nomember/field_contamination.json.
- Output pack = production pack_v2_gg_floor with the 7 core apertures removed from hst_veldist_* (renumbered) plus
  hst_core_{aperture,bins}.dat / hst_core_pm_2dhist.npz, all x-East (dynamite_frame helpers).

Subcommands (node, PYTHONPATH as run_core_tail.sh):
  design            sample, region, bins, star tables, checks -> work/design.json, work/bins.pkl (seconds)
  smoke             fit the innermost bin once, timed (1 core)
  fit [--n-jobs]    veldist fits with checkpoints work/ckpt/bin_XXX.pkl
  assemble          write x-West core files, convert to x-East, trim main HST, build pack/, run checks
  inject            injection-recovery of wings on the innermost bin's real errors (gg_core, K = 41)
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import pickle
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import numpy as np
from astropy.table import Table

import build_t3_pack as T3  # Test-3 star loader (same arithmetic as the production builder)
import rebuild_hst_pm_gg as R0  # production builder constants/helpers

W = R0.W_ROOT
HERE = W / "dr4std/imbh_diag/core_tail"
PROD_PACK = W / "dr4std/pack_v2_gg_floor"
FIELD_JSON = W / "dr4std/imbh_diag/t3_pack_nomember/field_contamination.json"
R_IN = 3.0  # arcsec: inside, q | qa (Haeberle+24 cuts, all 7 fast stars); outside, q only (see doc 11 section 1)
CORE_APS = (9, 4, 67, 24, 254, 30, 199)  # 0-based production HST apertures, centroids 5.3-14.3"
SUB = 10  # fine pixels per 5" production pixel -> 0.5"
CENTRES = {"avdm10": (0.0, 0.0), "hb26": (-0.05, 0.44)}  # x-West, North arcsec; HB26 = (+0.05" E, +0.44" N)
H = R0.GRID_KWARGS["width"][0] / R0.GRID_KWARGS["n_bins"]  # 7.2006 km/s, production cell
K = 41
GRID = {"center": (0.0, 0.0), "width": (K * H, K * H), "n_bins": K}
RUN_KWARGS = dict(T3.RUN_KWARGS)
SEED, THIN, FLOOR, MIN_STARS = R0.DEFAULT_SEED, 10, True, R0.MIN_STARS
KMS = 4.74047 * 5.494  # km/s per mas/yr at 5.494 kpc (as forecast/prep_stars.py)


def qa_mask(a) -> np.ndarray:
    """Haeberle+24 fast-star astrometric cuts (no CMD); identical to forecast/prep_stars.py."""
    col = lambda c: np.asarray(a[c], dtype=np.float64)  # noqa: E731
    nf, nu_ = col("nfound"), col("nused")
    with np.errstate(invalid="ignore", divide="ignore"):
        return (
            (nu_ >= 20)
            & (col("baseline") >= 20)
            & ((nf - nu_) / nf < 0.15)
            & (col("pmra_err") < 0.194)
            & (col("pmdec_err") < 0.194)
            & (col("chi2x") < 10)
            & (col("chi2y") < 10)
            & np.isfinite(col("pmra"))
            & np.isfinite(col("pmdec"))
        )


def core_geometry():
    """Production pixel map and the fine (0.5") grid covering the 7 core apertures, x-West frame."""
    meta, pix, x0, y0, xs, ys, nx, ny = R0.load_xwest_template(T3.REF)
    ps = xs / nx
    assert abs(ps - ys / ny) < 1e-9 and abs(ps - 5.0) < 1e-9
    core_pix = np.isin(pix - 1, CORE_APS)
    iy, ix = np.nonzero(core_pix)
    ix0, ix1, iy0, iy1 = ix.min(), ix.max(), iy.min(), iy.max()
    fx0, fy0, fps = x0 + ix0 * ps, y0 + iy0 * ps, ps / SUB
    fnx, fny = (ix1 - ix0 + 1) * SUB, (iy1 - iy0 + 1) * SUB
    jy, jx = np.indices((fny, fnx))
    in_core = core_pix[iy0 + jy // SUB, ix0 + jx // SUB]
    return dict(
        meta=meta,
        pix=pix,
        x0=x0,
        y0=y0,
        ps=ps,
        nx=nx,
        ny=ny,
        fx0=fx0,
        fy0=fy0,
        fps=fps,
        fnx=fnx,
        fny=fny,
        in_core=in_core,
        fcx=fx0 + (jx + 0.5) * fps,
        fcy=fy0 + (jy + 0.5) * fps,
    )


def load_core_stars(g, sample: str = "hybrid", centre: str = "avdm10"):
    """Selected stars in the core region: positions, pm1/pm2 km/s, cov, IDs, fine pixel indices.
    sample 'union': q | qa everywhere; 'hybrid': q | qa where the star's fine-pixel centre is within R_IN of the
    centre, q outside. Both rules are blind to velocity within any one position."""
    a = Table.read(T3.ASTRO, memmap=True)
    q = np.load(T3.MASKS["quality"])
    qa = qa_mask(a)
    sel = q | qa
    st = T3.load_hst_stars(sel)
    ids = np.asarray(a["ID"])[sel]
    ix = np.floor((st["x"] - g["x0"]) / g["ps"]).astype(int)
    iy = np.floor((st["y"] - g["y0"]) / g["ps"]).astype(int)
    ok = (ix >= 0) & (ix < g["nx"]) & (iy >= 0) & (iy < g["ny"])
    ap = np.full(len(ix), -1)
    ap[ok] = g["pix"][iy[ok], ix[ok]] - 1
    m = np.isin(ap, CORE_APS)
    if sample == "hybrid":
        cx, cy = CENTRES[centre]
        fx = g["fx0"] + (np.floor((st["x"] - g["fx0"]) / g["fps"]) + 0.5) * g["fps"]
        fy = g["fy0"] + (np.floor((st["y"] - g["fy0"]) / g["fps"]) + 0.5) * g["fps"]
        m &= q[sel] | (np.hypot(fx - cx, fy - cy) < R_IN)
    jx = np.floor((st["x"][m] - g["fx0"]) / g["fps"]).astype(int)
    jy = np.floor((st["y"][m] - g["fy0"]) / g["fps"]).astype(int)
    assert np.all(g["in_core"][jy, jx]), "core star outside the fine core mask"
    extra = {
        c: np.asarray(a[c], float)[sel][m]
        for c in ("chi2x", "chi2y", "pmra_err", "pmdec_err", "nused", "ra_err_measured", "dec_err_measured", "baseline")
    }
    return dict(
        x=st["x"][m],
        y=st["y"][m],
        pm1=st["pm1"][m],
        pm2=st["pm2"][m],
        cov=st["cov"][m],
        ids=ids[m],
        q=q[sel][m],
        qa=qa[sel][m],
        ap=ap[m],
        jx=jx,
        jy=jy,
        **extra,
    )


def make_bins(g, s, centre: str, target: int):
    """Equal-count annuli (first = one bin), later annuli split into equal-count sectors; pixel based."""
    cx, cy = CENTRES[centre]
    pr = np.hypot(g["fcx"] - cx, g["fcy"] - cy)
    pa = np.arctan2(g["fcy"] - cy, g["fcx"] - cx)
    sr, sa = pr[s["jy"], s["jx"]], pa[s["jy"], s["jx"]]  # star -> its pixel's radius/angle
    order = np.sort(sr)
    n = len(order)
    sizes, used = [target], target  # stars per annulus: T, 2T, then 4T
    while used < n:
        sizes.append(min(4 * target, 2 * target * len(sizes)))
        used += sizes[-1]
    edges = [0.0]
    cum = np.cumsum(sizes)
    for c in cum[:-1]:
        edges.append(0.5 * (order[min(c, n) - 1] + order[min(c, n - 1)]))
    edges.append(np.inf)
    if (sr >= edges[-2]).sum() < target:  # merge a thin last annulus into the previous one
        edges.pop(-2)
    pix_bin = np.zeros(pr.shape, int)
    k = 0
    for r0, r1 in zip(edges[:-1], edges[1:]):
        in_ann = (sr >= r0) & (sr < r1)
        nsec = max(1, int(round(in_ann.sum() / target)))
        cuts = np.quantile(sa[in_ann], np.linspace(0, 1, nsec + 1)[1:-1]) if nsec > 1 else np.array([])
        pann = g["in_core"] & (pr >= r0) & (pr < r1)
        sec = np.searchsorted(cuts, pa)
        for j in range(nsec):
            k += 1
            pix_bin[pann & (sec == j)] = k
    assert np.all((pix_bin > 0) == g["in_core"]), "some core pixel has no bin"
    sb = pix_bin[s["jy"], s["jx"]] - 1
    return pix_bin, sb, edges


def field_model(pm_frame_pa=R0.PA_KIN):
    """Field PM Gaussian mapped to the (pm1, pm2) km/s frame of load_hst_stars, and its surface density."""
    fc = json.loads(FIELD_JSON.read_text())
    fg = fc["field_pm_gauss"]
    sig_tot = fc["field_density_obs_4p5_15"] / fg["P_obs_4p5_15"]  # all PMs, arcsec^-2 (R 60-300", Q sample)
    c, sn = np.cos(fg["theta"]), np.sin(fg["theta"])
    rot = np.array([[c, sn], [-sn, c]])
    c_en = rot.T @ np.diag(np.square(fg["sig"])) @ rot  # (E, N) mas/yr^2, same convention as field_contamination.dens
    pa = np.radians(pm_frame_pa)
    ux, uy = -np.sin(pa), np.cos(pa)
    a = KMS * np.array([[-ux, uy], [uy, ux]])  # pm1 = ux*(-E) + uy*N ; pm2 = -uy*(-E) + ux*N  (x-West frame)
    return a @ np.asarray(fg["mean_E_N"]), a @ c_en @ a.T, sig_tot


def gauss2(v, mu, cov):
    d = v - mu
    inv = np.linalg.inv(cov)
    q = np.einsum("...i,...ij,...j->...", d, inv, d)
    return np.exp(-0.5 * q) / (2 * np.pi * np.sqrt(np.linalg.det(cov)))


def fit_one(i, pm1, pm2, cov, eps, seed, run_kwargs=None):
    """_fit_one_bin_2d with the field mixture folded into the design matrix. Returns (i, solver, keep_mask)."""
    from veldist.veldist2d import KinematicSolver2D, precompute_design_matrix_2d

    mu_f, c_f, _ = field_model()
    s = KinematicSolver2D()
    s.setup_grid(**GRID)
    m = np.asarray(precompute_design_matrix_2d(pm1, pm2, cov, s.grid), np.float64)
    keep = m.sum(1) >= 1e-3  # same rule as veldist._drop_off_grid_stars
    v = np.c_[pm1, pm2][keep]
    f = gauss2(v, mu_f, c_f[None] + cov[keep])  # field density at the observed PM, per (km/s)^2
    # shortcut: f is not renormalised to the +-147.6 km/s box (P_box ~ 0.3 of the field); eps ~ 1e-4, so the
    # difference is < 1e-4 of the likelihood. Upgrade if eps is ever > 1e-2.
    s.matrix = ((1.0 - eps) * m[keep] + eps * H * H * f[:, None]).astype(np.float32)
    s.n_stars = int(keep.sum())
    with contextlib.redirect_stdout(io.StringIO()):
        s.run(seed=seed, **(run_kwargs or RUN_KWARGS))
    s.clip_uncertainties(multinomial_floor=FLOOR)
    if THIN and s.samples is not None:
        s.samples = {"intrinsic_pdf": np.asarray(s.samples["intrinsic_pdf"][::THIN], dtype=np.float32)}
    s.matrix = s.Q = s.Q_reg = s.L = s._B_proj = s._B_raw = None
    return i, s, keep


def accel_chi2_bound(s):
    """Max increase of the reduced chi2 of a linear fit from an acceleration of 3 sigma_a (uniform epochs).
    sigma_a ~ 2 sqrt(15) sigma_pm / T (doc 08); residual rms of a t^2 term after a linear fit = a T^2 / sqrt(720)
    (a/2 * T^2/sqrt(180)); per-epoch error = ra_err_measured * sqrt(nused) (position error of the mean)."""
    out = {}
    for c, pe, pos in (("x", "pmra_err", "ra_err_measured"), ("y", "pmdec_err", "dec_err_measured")):
        t = s["baseline"]
        sig_a = 2 * np.sqrt(15) * s[pe] / t
        rms = 3 * sig_a * t**2 / np.sqrt(720)
        out[c] = (rms / (s[pos] * np.sqrt(s["nused"]))) ** 2
    return out


def cmd_design(a):
    g = core_geometry()
    s = load_core_stars(g, a.sample, a.centre)
    pix_bin, sb, edges = make_bins(g, s, a.centre, a.target)
    nb = pix_bin.max()
    mu_f, c_f, sig_f = field_model()
    area = np.array([(pix_bin == k + 1).sum() * g["fps"] ** 2 for k in range(nb)])
    nstar = np.bincount(sb, minlength=nb)
    eps = sig_f * area / nstar
    rc = np.array([[g["fcx"][pix_bin == k + 1].mean(), g["fcy"][pix_bin == k + 1].mean()] for k in range(nb)])
    speed = np.hypot(s["pm1"], s["pm2"])
    r = np.hypot(s["x"], s["y"])
    fast = np.isin(s["ids"], T3.FAST_IDS)
    dchi = accel_chi2_bound(s)
    fs = {}
    for name, fid in zip("ABCDEFG", T3.FAST_IDS):
        j = np.flatnonzero(s["ids"] == fid)
        assert len(j) == 1, f"fast star {name} not in the core sample"
        j = int(j[0])
        fs[name] = dict(
            R=round(float(r[j]), 2),
            bin=int(sb[j]),
            v2d=round(float(speed[j]), 1),
            pm1=round(float(s["pm1"][j]), 1),
            pm2=round(float(s["pm2"][j]), 1),
            q=bool(s["q"][j]),
            qa=bool(s["qa"][j]),
            chi2x=float(s["chi2x"][j]),
            chi2y=float(s["chi2y"][j]),
            max_dchi2_red_from_3sig_accel=[round(float(dchi["x"][j]), 4), round(float(dchi["y"][j]), 4)],
        )
    # production region check: union of core fine pixels == the 7 apertures' pixels, nothing else
    prod_core = int(np.isin(g["pix"] - 1, CORE_APS).sum())
    pcx = g["x0"] + (np.indices(g["pix"].shape)[1] + 0.5) * g["ps"]
    pcy = g["y0"] + (np.indices(g["pix"].shape)[0] + 0.5) * g["ps"]
    prc = np.hypot(pcx, pcy)
    inc = np.isin(g["pix"] - 1, CORE_APS)
    halo = np.abs(s["pm1"]).max(), np.abs(s["pm2"]).max()
    rep = dict(
        centre=a.centre,
        sample=a.sample,
        r_in=R_IN,
        target=a.target,
        n_stars=int(len(r)),
        n_q=int(s["q"].sum()),
        n_qa=int(s["qa"].sum()),
        n_q_or_qa=int(len(r)),
        n_qa_not_q=int((s["qa"] & ~s["q"]).sum()),
        n_bins=int(nb),
        stars_per_bin=nstar.tolist(),
        bin_centroid_R=np.hypot(rc[:, 0], rc[:, 1]).round(2).tolist(),
        bin_area_arcsec2=area.round(2).tolist(),
        eps_field=eps.tolist(),
        annulus_edges=[float(e) for e in edges],
        field=dict(
            mu_pm1_pm2=mu_f.tolist(),
            cov=c_f.tolist(),
            sigma_tot_arcsec2=sig_f,
            expected_field_stars_in_core=float(sig_f * area.sum()),
        ),
        region=dict(
            core_prod_pixels=prod_core,
            fine_pixels=int(g["in_core"].sum()),
            area_arcsec2=float(area.sum()),
            R_eq=float(np.sqrt(area.sum() / np.pi)),
            max_R_pixcentre_in=float(prc[inc].max()),
            min_R_pixcentre_out=float(prc[~inc].min()),
        ),
        grid=dict(
            K=K,
            h=H,
            half_width=K * H / 2,
            max_abs_pm1=float(halo[0]),
            max_abs_pm2=float(halo[1]),
            n_off_grid=int(((np.abs(s["pm1"]) > K * H / 2) | (np.abs(s["pm2"]) > K * H / 2)).sum()),
        ),
        tail={
            f"R<{lim}": {f"v>{v}": int(((r < lim) & (speed > v)).sum()) for v in (50, 60, 70, 80)}
            | {"N": int((r < lim).sum())}
            for lim in (1, 2, 3, 5, 10, 15, 25)
        },
        fast_stars=fs,
        n_fast_in_core=int(fast.sum()),
        accel_bound_all_core=dict(p99_x=float(np.percentile(dchi["x"], 99)), p99_y=float(np.percentile(dchi["y"], 99))),
        chi2_vs_speed={
            f"{lo}-{hi}": dict(
                N=int(((speed >= lo) & (speed < hi)).sum()),
                med_chi2=float(np.median(np.maximum(s["chi2x"], s["chi2y"])[(speed >= lo) & (speed < hi)])),
            )
            for lo, hi in ((0, 30), (30, 60), (60, 200))
            if ((speed >= lo) & (speed < hi)).sum()
        },
    )
    work = _work(a, design=True)
    bins = [
        {
            "pm1": s["pm1"][sb == k].copy(),
            "pm2": s["pm2"][sb == k].copy(),
            "cov": np.ascontiguousarray(s["cov"][sb == k]),
            "ids": s["ids"][sb == k].copy(),
        }
        for k in range(nb)
    ]
    with (work / "bins.pkl").open("wb") as f:
        pickle.dump(
            dict(
                bins=bins,
                eps=eps,
                pix_bin=pix_bin,
                rc=rc,
                geom={k: g[k] for k in ("fx0", "fy0", "fps", "fnx", "fny")},
                angle=g["meta"]["aperture"]["angle_deg"],
            ),
            f,
        )
    (work / "design.json").write_text(json.dumps(rep, indent=1))
    print(
        json.dumps(
            {k: v for k, v in rep.items() if k not in ("stars_per_bin", "bin_area_arcsec2", "eps_field")}, indent=1
        )
    )
    print("stars/bin:", nstar.tolist())


def _work(a, design: bool = False) -> Path:
    """work_<centre>[_union][_<suffix>]; a suffixed (e.g. smoke) dir starts from the base dir's bins.pkl."""
    base = HERE / (f"work_{a.centre}" + ("" if a.sample == "hybrid" else f"_{a.sample}"))
    if design or not a.suffix:
        base.mkdir(parents=True, exist_ok=True)
        return base
    w = Path(f"{base}_{a.suffix}")
    w.mkdir(exist_ok=True)
    if not (w / "bins.pkl").exists():
        shutil.copy2(base / "bins.pkl", w / "bins.pkl")
    return w


def _load(a):
    with (_work(a) / "bins.pkl").open("rb") as f:
        return pickle.load(f)


def cmd_smoke(a):
    d = _load(a)
    b = d["bins"][0]
    rk = dict(RUN_KWARGS, num_warmup=a.warmup, num_samples=a.samples)
    t0 = time.perf_counter()
    _, s, keep = fit_one(0, b["pm1"], b["pm2"], b["cov"], float(d["eps"][0]), SEED, rk)
    dt = time.perf_counter() - t0
    h = np.median(np.asarray(s.samples["intrinsic_pdf"]), 0).reshape(K, K)
    print(f"smoke warmup={a.warmup} samples={a.samples}: {dt:.1f}s")
    print(
        json.dumps(
            dict(
                n=int(keep.sum()),
                dropped=int((~keep).sum()),
                seconds=round(time.perf_counter() - t0, 1),
                mass_sum=float(h.sum()),
            ),
            indent=1,
        )
    )


def cmd_fit(a):
    d = _load(a)
    ck = _work(a) / "ckpt"
    rk = dict(RUN_KWARGS, num_warmup=a.warmup, num_samples=a.samples)
    ck.mkdir(exist_ok=True)
    todo = [i for i in range(len(d["bins"])) if not (ck / f"bin_{i:03d}.pkl").exists()]
    print(f"fit: {len(todo)} of {len(d['bins'])} bins, n_jobs={a.n_jobs}", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=a.n_jobs, mp_context=mp.get_context("spawn")) as ex:
        futs = [
            ex.submit(
                fit_one,
                i,
                d["bins"][i]["pm1"],
                d["bins"][i]["pm2"],
                d["bins"][i]["cov"],
                float(d["eps"][i]),
                SEED + i,
                rk,
            )
            for i in todo
        ]
        for fut in as_completed(futs):
            i, s, keep = fut.result()
            tmp = ck / f"bin_{i:03d}.pkl.tmp"
            with tmp.open("wb") as f:
                pickle.dump({"solver": s, "keep": keep}, f)
            os.replace(tmp, ck / f"bin_{i:03d}.pkl")
            print(f"  bin {i} done ({time.perf_counter() - t0:.0f}s, kept {int(keep.sum())}/{len(keep)})", flush=True)


def trim_main_hst(src: Path, dst: Path):
    """Copy the x-East production HST set without the 7 core apertures; bins renumbered 1..1399 in order."""
    drop = np.array(CORE_APS)
    z = dict(np.load(src / "hst_veldist_pm_2dhist.npz"))
    n_ap = len(z["xbin"])
    keep = np.setdiff1d(np.arange(n_ap), drop)
    new_id = np.zeros(n_ap + 1, int)
    new_id[keep + 1] = np.arange(1, len(keep) + 1)
    out = {k: z[k] for k in ("vxrange", "vyrange", "PM_star_sharpened")}
    for k in ("PM_2dhist", "PM_2dhist_sigma", "nstarbin", "xbin", "ybin", "PM_lap_h0"):
        out[k] = z[k][keep]
    out["binID_dynamite"] = np.arange(1, len(keep) + 1, dtype=z["binID_dynamite"].dtype)
    ap, ptr = z["PM_star_aperture"], z["PM_star_indptr"]
    ks = ~np.isin(ap, drop)
    cnt = np.diff(ptr)[ks]
    out["PM_star_indptr"] = np.r_[0, np.cumsum(cnt)].astype(ptr.dtype)
    rows = np.repeat(ks, np.diff(ptr))
    out["PM_star_cell"], out["PM_star_mass"] = z["PM_star_cell"][rows], z["PM_star_mass"][rows]
    out["PM_star_aperture"] = (new_id[ap[ks] + 1] - 1).astype(ap.dtype)
    np.savez(dst / "hst_veldist_pm_2dhist.npz", **out)
    shutil.copy2(src / "hst_veldist_aperture.dat", dst / "hst_veldist_aperture.dat")
    tok = (src / "hst_veldist_bins.dat").read_text().split("\n")
    n_total = int(tok[1].split()[0])
    ids = np.array([int(t) for ln in tok[2:] for t in ln.split()])
    assert ids.size == n_total
    new = new_id[ids]
    with open(dst / "hst_veldist_bins.dat", "w") as f:
        f.write(tok[0] + "\n" + f"{n_total}\n")
        f.writelines("\t" + "\t".join(str(v) for v in new[st : st + 10]) + "\n" for st in range(0, n_total, 10))
    # checks: every kept aperture identical, the dropped pixels are exactly the core ones
    z2 = np.load(dst / "hst_veldist_pm_2dhist.npz")
    for k in ("PM_2dhist", "PM_2dhist_sigma", "nstarbin", "xbin", "ybin", "PM_lap_h0"):
        assert np.array_equal(z2[k], z[k][keep]), k
    assert np.array_equal(new[ids > 0] > 0, ~np.isin(ids[ids > 0] - 1, drop))
    assert np.array_equal(np.unique(new[new > 0]), np.arange(1, len(keep) + 1))
    for j in (0, 500, len(keep) - 1):  # per-star CSR rows of a few kept apertures unchanged
        o, nn = keep[j], j
        a_old = np.flatnonzero(ap == o)
        a_new = np.flatnonzero(z2["PM_star_aperture"] == nn)
        assert len(a_old) == len(a_new)
        for r_o, r_n in zip(a_old[:3], a_new[:3]):
            assert np.array_equal(
                z["PM_star_cell"][ptr[r_o] : ptr[r_o + 1]],
                z2["PM_star_cell"][z2["PM_star_indptr"][r_n] : z2["PM_star_indptr"][r_n + 1]],
            )
    return dict(
        n_kept=int(len(keep)),
        dropped=[int(x) for x in drop],
        dropped_stars=int((~ks).sum()),
        dropped_pixels=int(((ids > 0) & (new == 0)).sum()),
        mask_pixels=int((ids > 0).sum()),
    )


def cmd_assemble(a):
    from veldist.dynamite2d import write_dynamite_kinematics_2d

    sys.path.insert(0, str(T3.REF))
    import dynamite_frame as dfm

    work = _work(a)
    d = _load(a)
    sol, star_data = [], []
    for i, b in enumerate(d["bins"]):
        with (work / "ckpt" / f"bin_{i:03d}.pkl").open("rb") as f:
            rec = pickle.load(f)
        sol.append(rec["solver"])
        kp = rec["keep"]
        star_data.append({"pm1": b["pm1"][kp], "pm2": b["pm2"][kp], "cov": b["cov"][kp]})
    g = d["geom"]
    meta = {
        "bins": [{"xbin": float(x), "ybin": float(y)} for x, y in d["rc"]],
        "aperture": {
            "x_start": g["fx0"],
            "y_start": g["fy0"],
            "x_size": g["fnx"] * g["fps"],
            "y_size": g["fny"] * g["fps"],
            "angle_deg": d["angle"],
            "nx": g["fnx"],
            "ny": g["fny"],
        },
        "pixel_bin_ids": d["pix_bin"],
        "psf": {"sigma": [0.0], "weight": [1.0]},
    }
    xw, xe = work / "xwest", work / "xeast"
    names = ("hst_core_aperture.dat", "hst_core_bins.dat", "hst_core_pm_2dhist.npz")
    write_dynamite_kinematics_2d(
        solvers=sol,
        output_dir=xw,
        voronoi_bin_metadata=meta,
        npz_filename=names[2],
        aperture_filename=names[0],
        bins_filename=names[1],
        star_data=star_data,
        sharpen=True,
        multinomial_floor=FLOOR,
    )
    xe.mkdir(exist_ok=True)
    geom = dfm._rewrite_aperture(xw / names[0], xe / names[0], dfm.aperture_angle_deg())
    dfm._rewrite_bins(xw / names[1], xe / names[1], geom["nx"], geom["ny"])
    dfm._convert_pm(xw / names[2], xe / names[2])
    pack = work / "pack"
    pack.mkdir(exist_ok=True)
    for p in PROD_PACK.iterdir():
        if p.is_file() and not p.name.startswith("hst_veldist_") and p.name != "MANIFEST.ecsv":
            shutil.copy2(p, pack / p.name)
    trim = trim_main_hst(PROD_PACK, pack)
    for n in names:
        shutil.copy2(xe / n, pack / n)
    chk = consistency(pack)
    rep = {
        "trim": trim,
        "consistency": chk,
        "core_parity": R0.check_perstar_parity_and_floor.__name__ + " skipped (outer-rotation assert needs R>150)",
    }
    (work / "assemble.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


def _read_ap(p):
    b = [ln.split() for ln in p.read_text().splitlines() if ln.strip() and not ln.strip().startswith("#")]
    return float(b[0][0]), float(b[0][1]), float(b[1][0]), float(b[1][1]), float(b[2][0]), int(b[3][0]), int(b[3][1])


def _read_bins(p, nx, ny):
    t = p.read_text().split("\n")
    return np.array([int(v) for ln in t[2:] for v in ln.split()]).reshape(ny, nx)


def consistency(pack: Path):
    """x-East check: every core fine pixel lies in a production pixel that the trimmed HST set no longer uses, and
    every production pixel the trimmed set dropped is fully covered by core fine pixels. Also histogram/grid checks."""
    hx, hy, hsx, hsy, hang, hnx, hny = _read_ap(pack / "hst_veldist_aperture.dat")
    cx, cy, csx, csy, cang, cnx, cny = _read_ap(pack / "hst_core_aperture.dat")
    assert hang == cang, (hang, cang)
    hb = _read_bins(pack / "hst_veldist_bins.dat", hnx, hny)
    cb = _read_bins(pack / "hst_core_bins.dat", cnx, cny)
    orig = _read_bins(PROD_PACK / "hst_veldist_bins.dat", hnx, hny)
    jy, jx = np.nonzero(cb > 0)
    px = cx + (jx + 0.5) * csx / cnx
    py = cy + (jy + 0.5) * csy / cny
    ix = np.floor((px - hx) / (hsx / hnx)).astype(int)
    iy = np.floor((py - hy) / (hsy / hny)).astype(int)
    assert np.all(hb[iy, ix] == 0) and np.all(orig[iy, ix] > 0), "core pixel overlaps a kept HST aperture"
    dropped = (orig > 0) & (hb == 0)
    cover = np.zeros_like(dropped, int)
    np.add.at(cover, (iy, ix), 1)
    assert np.all(cover[dropped] == SUB * SUB) and not np.any(cover[~dropped]), "core does not tile the dropped pixels"
    z = np.load(pack / "hst_core_pm_2dhist.npz")
    return dict(
        core_fine_pixels=int(len(px)),
        dropped_prod_pixels=int(dropped.sum()),
        angle=hang,
        core_K=int(z["PM_2dhist"].shape[1]),
        core_vxrange=float(z["vxrange"]),
        core_n_ap=int(len(z["xbin"])),
        core_nstar=z["nstarbin"].tolist(),
    )


def cmd_inject(a):
    """Wings recovery on the innermost bin's real errors: truth = 2D isotropic scale mixture
    (1-f) N(0, 21^2) + f N(0, s_t^2); compare posterior P(speed > 60/70) with the cell-integrated truth."""
    d = _load(a)
    b = d["bins"][0]
    rng = np.random.default_rng(a.seed)
    n = len(b["pm1"])
    cases = {"gauss": (0.0, 21.0), "tail3pct_s55": (0.03, 55.0), "tail6pct_s45": (0.06, 45.0)}
    edges = np.linspace(-K * H / 2, K * H / 2, K + 1)
    cc = 0.5 * (edges[1:] + edges[:-1])
    sp = np.hypot(cc[:, None], cc[None, :])
    out = {}
    for name, (f, st) in cases.items():

        def draw(m, f=f, st=st):
            s = np.where(rng.random(m) < f, st, 21.0)
            return rng.normal(size=(m, 2)) * s[:, None]

        big = draw(4_000_000)  # truth cell masses by Monte Carlo (cell-integrated, not centre-sampled)
        hist, _, _ = np.histogram2d(big[:, 0], big[:, 1], bins=[edges, edges])
        hist /= hist.sum()
        res = []
        for rep in range(a.reps):
            v = draw(n)
            ch = np.linalg.cholesky(b["cov"])
            obs = v + np.einsum("nij,nj->ni", ch, rng.normal(size=(n, 2)))
            _, s, keep = fit_one(
                0,
                obs[:, 0],
                obs[:, 1],
                b["cov"],
                float(d["eps"][0]),
                SEED + 1000 + rep,
                dict(RUN_KWARGS, num_warmup=a.warmup, num_samples=a.samples),
            )
            p = np.asarray(s.samples["intrinsic_pdf"]).reshape(-1, K, K)
            raw = np.hypot(v[:, 0], v[:, 1])
            res.append(
                {
                    lab: dict(
                        post_mean=float((p[:, sp > thr]).sum(1).mean()),
                        post_sd=float((p[:, sp > thr]).sum(1).std()),
                        raw_frac=float((raw > thr).mean()),
                    )
                    for lab, thr in (("v>60", 60.0), ("v>70", 70.0), ("v>90", 90.0))
                }
            )
        out[name] = dict(
            truth={lab: float(hist[sp > thr].sum()) for lab, thr in (("v>60", 60.0), ("v>70", 70.0), ("v>90", 90.0))},
            n=n,
            reps=res,
        )
        print(name, json.dumps(out[name]), flush=True)
    (_work(a) / f"inject{'_' + a.suffix if a.suffix else ''}.json").write_text(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("design", "smoke", "fit", "assemble", "inject"))
    ap.add_argument("--centre", choices=tuple(CENTRES), default="avdm10")
    ap.add_argument("--target", type=int, default=150)
    ap.add_argument("--sample", choices=("hybrid", "union"), default="hybrid")
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--warmup", type=int, default=RUN_KWARGS["num_warmup"])  # smoke / quick test packs only
    ap.add_argument("--samples", type=int, default=RUN_KWARGS["num_samples"])  # smoke / quick test packs only
    ap.add_argument("--suffix", default="", help="work dir suffix (e.g. smoke: a throwaway pack from short chains)")
    a = ap.parse_args()
    {"design": cmd_design, "smoke": cmd_smoke, "fit": cmd_fit, "assemble": cmd_assemble, "inject": cmd_inject}[a.cmd](a)


if __name__ == "__main__":
    main()
