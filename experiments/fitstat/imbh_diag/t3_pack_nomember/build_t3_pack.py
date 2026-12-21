#!/usr/bin/env python3
"""IMBH diagnosis Test 3: rebuild the HST PM pack of pack_v2_gg_floor from a different star selection.

Same apertures/bins, same veldist settings (gg_core, 300/1000 NUTS, target 0.92, pad_bucket 256, thin 10,
seed 5567 + bin, multinomial floor) and same elliptical DR4 add-back as the production builder
dr4std/pack_v2_scripts/rebuild_hst_pm_gg.py, whose helpers are imported (that file is not modified).

Selections (--selection):
  prod        selection_hq_astrometry_and_membership (= addback_ell/data/hst_hq_mask.npy); reproduces production
  quality     selection_hq_astrometry only (drops the CMD + |PM| < 4.5 mas/yr membership cut)
  prod_fast   prod plus the 7 Haeberle+24 fast stars (B, E, G are on the PM grid; A, C fall off it, D, F already in)
  bright18          prod AND F814W_corrected_mag < 18.0 (merged.parquet column; masks/hst_f814w.npz via make_f814w_mag.py;
                    stars with no F814W photometry are dropped)
  bright18_quality  quality AND F814W_corrected_mag < 18.0
  faint<X>          prod AND F814W >= X (doc 20 test T4, dose-response; same fallback and parity rules as cut<X>)
  nmatch<X>_s<k>    prod stars randomly subsampled, per aperture, to the star count of cut<X> (doc 20 test T5; seed k)
  rescale           prod with each star's pm and error scaled by (m/m_ref)^eta(R) (doc 20 test T6; isochrone masses and
                    eta(R) from equipartition/equip_results.json); a test, not a baseline
  cut<X>[_quality]  prod (or quality) AND F814W < X from the oMEGACat F814W photometry file (hybrid/phot_qual.npz,
                    row-aligned with astrometry.fits); e.g. cut19.5. Doc 20 (equipartition) chooses X. Stars with no
                    F814W are dropped. Same < MIN_STARS fallback as bright18.

Star -> pack is split into clean functions so injection-recovery can call stars_to_bins(x, y, pm1, pm2, cov)
with mock velocities and the real positions/errors, then fit_bins + assemble.

Checkpoints: a bin whose (data, settings, seed) key equals a production checkpoint is identical by construction
(NUTS is deterministic for fixed inputs and seed; --self-test checks this by refitting), so --seed-from-prod
copies those checkpoints and only changed bins are refitted.

Run with PYTHONPATH="$W/veldist/src:$W/pylib:$W/dr4std/pack_v2_scripts" and ENV_mkl python (see run_t3.sh).
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import numpy as np
from astropy.table import Table

import rebuild_hst_pm_gg as R0  # production builder (helpers, constants)

W = R0.W_ROOT
HERE = W / "dr4std/imbh_diag/t3_pack_nomember"
PROD_PACK = W / "dr4std/pack_v2_gg_floor"
PROD_CKPT = W / "dr4std/pack_v2_gg_work/hst_ckpt"
ASTRO = W / "addback_ell/data/astrometry.fits"
ADDBACK = W / "addback_ell/out/addback_ell_dr4.fits"
REF = W / "addback_ell/ref_xwest"
MASKS = {"prod": W / "addback_ell/data/hst_hq_mask.npy", "quality": HERE / "masks/hst_q_mask.npy"}
FAST_IDS = (532867, 475236, 1422379, 476492, 509644, 476467, 510061)  # Haeberle+24 A..G
RUN_KWARGS: dict[str, Any] = {"prior": "gg_core", "num_warmup": 300, "num_samples": 1000, "target_accept_prob": 0.92,
                              "dense_mass": False, "gpu": False, "pad_bucket": 256}
SEED, THIN, FLOOR = R0.DEFAULT_SEED, 10, True
PARITY_MARGIN = 2.0  # allowed (1 - r) is PARITY_MARGIN x the finite-N expectation of the variant


F814W_NPZ = HERE / "masks/hst_f814w.npz"
BRIGHT_MAG = 18.0
PHOT_NPZ = W / "dr4std/imbh_diag/hybrid/phot_qual.npz"


def cut_spec(name: str) -> tuple[float, str] | None:
    """'cut19.5' -> (19.5, 'prod'), 'cut19.5_quality' -> (19.5, 'quality'), 'faint19.5' -> (-19.5, 'prod')
    (negative = keep F814W >= |X|); None for other names."""
    for pre, sgn in (("cut", 1.0), ("faint", -1.0)):
        if name.startswith(pre):
            mag, _, base = name[len(pre):].partition("_")
            assert base in ("", "quality"), name
            return sgn * float(mag), base or "prod"
    return None


def is_mag_cut(name: str) -> bool:
    return name.startswith(("bright18", "cut", "faint"))


def nmatch_spec(name: str) -> tuple[str, int] | None:
    """'nmatch18.5_s1' -> ('cut18.5', 1)."""
    if not name.startswith("nmatch"):
        return None
    mag, _, seed = name[6:].partition("_s")
    return f"cut{mag}", int(seed)


def known_selection(s: str) -> bool:
    return s in ("prod", "quality", "prod_fast", "bright18", "bright18_quality", "rescale") or bool(
        cut_spec(s) or nmatch_spec(s))


def rescale_factors(st: dict[str, np.ndarray], mask: np.ndarray) -> np.ndarray:
    """(m/m_ref)^eta(R) per star (<= 1; 1 for stars above the reference mass or without a mass), doc 20 T6."""
    import measure_equipartition as ME  # PYTHONPATH must include equipartition/, core_tail/, hybrid/

    ph = np.load(PHOT_NPZ)
    rows = np.flatnonzero(mask)
    r = np.hypot(st["x"], st["y"])
    mass, _ = ME.mass_model(ph["mag606"][rows], ph["mag814"][rows], r)
    e = json.loads((ME.HERE / "equip_results.json").read_text())["eta_prod"]["eta_R_RT"]
    m_ref = float(mass(ME.REF_MAG))
    m = mass(ph["mag814"][rows])
    with np.errstate(invalid="ignore"):
        s = (np.minimum(m, m_ref) / m_ref) ** ME.eta_of_r(r, e["e0"], e["e1"])
    return np.where(np.isfinite(s), s, 1.0)


def selection_mask(name: str) -> np.ndarray:
    spec = cut_spec(name)
    if spec is not None:
        z = np.load(PHOT_NPZ)
        ids = np.asarray(Table.read(ASTRO, memmap=True)["ID"])
        real = ids < 999999
        assert np.array_equal(z["ID"][real], ids[real]), "phot_qual.npz rows are not aligned with astrometry.fits"
        with np.errstate(invalid="ignore"):  # NaN (no F814W photometry) compares False -> dropped
            keep = (z["mag814"] < spec[0]) if spec[0] > 0 else (z["mag814"] >= -spec[0])
            return np.load(MASKS[spec[1]]) & keep
    if name == "rescale" or nmatch_spec(name):
        return np.load(MASKS["prod"])
    if name in ("bright18", "bright18_quality"):
        z = np.load(F814W_NPZ)
        base = np.load(MASKS["prod" if name == "bright18" else "quality"])
        ids = np.asarray(Table.read(ASTRO, memmap=True)["ID"])
        assert np.array_equal(z["ID"][base], ids[base]), "F814W table rows are not aligned with astrometry.fits"
        with np.errstate(invalid="ignore"):  # NaN (no F814W photometry) compares False -> dropped
            return base & (z["mag"] < BRIGHT_MAG)
    if name == "prod_fast":
        m = np.load(MASKS["prod"]).copy()
        ids = np.asarray(Table.read(ASTRO, memmap=True)["ID"])
        m |= np.isin(ids, FAST_IDS)
        return m
    return np.load(MASKS[name])


def load_hst_stars(sel: np.ndarray) -> dict[str, np.ndarray]:
    """Selected stars as x-West/North arcsec positions and pm1/pm2 (km/s, kinematic-PA frame) + 2x2 covariance.
    Same arithmetic, in the same order, as R0.build_hst_bin_data."""
    from veldist.calibration2d import KMS_PER_MASYR

    t_ast = Table.read(ASTRO, memmap=True)
    t_rot = Table.read(ADDBACK, memmap=True)
    assert len(t_ast) == len(sel) == len(t_rot)
    col = lambda t, c: np.asarray(t[c][sel], dtype=np.float64)  # noqa: E731
    ra, dec = col(t_ast, "RA"), col(t_ast, "DEC")
    pmra_rot = -col(t_ast, "pmra_corrected") + col(t_rot, "d_pmx_west")
    pmdec_rot = col(t_ast, "pmdec_corrected") + col(t_rot, "d_pmy_north")
    e_pmra, e_pmdec = col(t_ast, "pmra_corrected_err"), col(t_ast, "pmdec_corrected_err")
    ra_r, de_r = np.radians(ra), np.radians(dec)
    r0_r, d0_r = np.radians(R0.RA0_DEG), np.radians(R0.DEC0_DEG)
    x = -np.cos(de_r) * np.sin(ra_r - r0_r) * 206264.806
    y = (np.sin(de_r) * np.cos(d0_r) - np.cos(de_r) * np.sin(d0_r) * np.cos(ra_r - r0_r)) * 206264.806
    pa = np.radians(R0.PA_KIN)
    ux, uy = -np.sin(pa), np.cos(pa)
    pm1 = (ux * pmra_rot + uy * pmdec_rot) * KMS_PER_MASYR
    pm2 = (-uy * pmra_rot + ux * pmdec_rot) * KMS_PER_MASYR
    c11, c22 = (e_pmra * KMS_PER_MASYR) ** 2, (e_pmdec * KMS_PER_MASYR) ** 2
    cov = np.zeros((len(pm1), 2, 2))
    cov[:, 0, 0] = ux**2 * c11 + uy**2 * c22
    cov[:, 1, 1] = uy**2 * c11 + ux**2 * c22
    cov[:, 0, 1] = cov[:, 1, 0] = ux * uy * (c22 - c11)
    return {"x": x, "y": y, "pm1": pm1, "pm2": pm2, "cov": cov}


def stars_to_bins(x, y, pm1, pm2, cov, ref_dir: Path = REF) -> tuple[list[dict[str, np.ndarray]], dict[str, Any]]:
    """Assign stars (x-West, North arcsec) to the production 1,406 HST apertures; returns veldist bin inputs + meta."""
    meta, pix, x0, y0, xs, ys, nx, ny = R0.load_xwest_template(ref_dir)
    ix = np.floor((x - x0) / (xs / nx)).astype(int)
    iy = np.floor((y - y0) / (ys / ny)).astype(int)
    inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    vbin = np.full(len(x), -1)
    vbin[inside] = pix[iy[inside], ix[inside]] - 1
    if np.any(vbin < 0):  # never for the production selection; new selections can reach pixels outside the footprint
        print(f"stars_to_bins: dropped {int(np.sum(vbin < 0))} stars outside the binned footprint", flush=True)
    bins = []
    for i in range(len(meta["bins"])):
        s = vbin == i
        bins.append({"pm1": pm1[s].copy(), "pm2": pm2[s].copy(), "cov": np.ascontiguousarray(cov[s])})
    return bins, meta


def _key(i: int, bd: dict[str, np.ndarray]) -> str:
    return R0._ckpt_key(i, bd, RUN_KWARGS, SEED + i, THIN, FLOOR)


def seed_from_prod(bins: list[dict[str, np.ndarray]], ckpt_dir: Path) -> list[int]:
    """Copy production checkpoints whose key (data hash + settings + seed) is identical; returns their indices."""
    reused = []
    for i, bd in enumerate(bins):
        dst, src = ckpt_dir / f"bin_{i:04d}.pkl", PROD_CKPT / f"bin_{i:04d}.pkl"
        if dst.exists() or not src.exists():
            continue
        with src.open("rb") as f:
            if pickle.load(f)["key"] == _key(i, bd):
                shutil.copy2(src, dst)
                reused.append(i)
    (ckpt_dir.parent / "reused_from_prod.json").write_text(json.dumps(reused))
    return reused


def fit_bins(bins, ckpt_dir: Path, indices, n_jobs: int) -> None:
    from veldist.veldist2d import _fit_one_bin_2d

    todo = [i for i in indices if not (ckpt_dir / f"bin_{i:04d}.pkl").exists()]
    print(f"fit: {len(indices)} bins in shard, {len(todo)} to fit, n_jobs={n_jobs}", flush=True)
    fail_log = ckpt_dir.parent / "fit_failures.jsonl"
    t0, done = time.perf_counter(), 0
    with ProcessPoolExecutor(max_workers=n_jobs, mp_context=mp.get_context("spawn")) as ex:
        futs = {ex.submit(_fit_one_bin_2d, i, bins[i]["pm1"], bins[i]["pm2"], bins[i]["cov"], R0.GRID_KWARGS,
                          RUN_KWARGS, SEED + i, R0.MIN_STARS, str(fail_log), THIN, FLOOR): i for i in todo}
        for fut in as_completed(futs):
            i = futs[fut]
            _, solver, skipped = fut.result()
            assert solver is not None or skipped, f"bin {i} failed (see {fail_log})"
            tmp = ckpt_dir / f"bin_{i:04d}.pkl.tmp.{os.getpid()}"
            with tmp.open("wb") as f:
                pickle.dump({"key": _key(i, bins[i]), "solver": solver, "skipped": skipped}, f)
            os.replace(tmp, ckpt_dir / f"bin_{i:04d}.pkl")
            done += 1
            if done % 50 == 0 or done == len(todo):
                print(f"  {done}/{len(todo)} ({time.perf_counter() - t0:.0f}s)", flush=True)


def assemble(bins, meta, ckpt_dir: Path, out_dir: Path, selection: str = "prod") -> dict[str, Any]:
    """Write x-West + x-East HST files exactly as the production builder does, and run its checks."""
    from veldist.dynamite2d import write_dynamite_kinematics_2d

    sys.path.insert(0, str(REF))
    import dynamite_frame as df_mod

    solvers = []
    for i, bd in enumerate(bins):
        with (ckpt_dir / f"bin_{i:04d}.pkl").open("rb") as f:
            rec = pickle.load(f)
        assert rec["key"] == _key(i, bd), f"checkpoint {i} key mismatch"
        solvers.append(rec["solver"])
    assert all(s is not None for s in solvers), "unsolved bins"
    xw, xe = out_dir / "xwest", out_dir / "xeast"
    write_dynamite_kinematics_2d(solvers=solvers, output_dir=xw, voronoi_bin_metadata=meta,
                                 npz_filename="hst_veldist_pm_2dhist.npz", aperture_filename="hst_veldist_aperture.dat",
                                 bins_filename="hst_veldist_bins.dat", star_data=bins, sharpen=True,
                                 multinomial_floor=FLOOR)
    df_mod.convert_datapack(xw, xe, partial=True)
    for fn, md5 in (("hst_veldist_aperture.dat", R0.PROD_APERTURE_MD5), ("hst_veldist_bins.dat", R0.PROD_BINS_MD5)):
        assert R0.md5_file(xe / fn) == md5, f"{fn} geometry changed"
    return check_pack(xe / "hst_veldist_pm_2dhist.npz", selection)


def parity_r(npz: Path) -> tuple[float, float]:
    """r1, r2 exactly as R0.check_perstar_parity_and_floor (histogram mean vs per-star-mass mean, over apertures)."""
    z = np.load(npz, allow_pickle=True)
    h = np.asarray(z["PM_2dhist"], float)
    k = h.shape[1]
    w, idx = h / h.sum(axis=(1, 2), keepdims=True), np.arange(k, dtype=float)
    ptr, cell, mass, ap = z["PM_star_indptr"], z["PM_star_cell"], z["PM_star_mass"].astype(float), z["PM_star_aperture"]
    sm = np.maximum(np.add.reduceat(mass, ptr[:-1]), 1e-12)
    cnt = np.maximum(np.bincount(ap, minlength=h.shape[0]), 1)
    out = []
    for hm, c in ((np.sum(w * idx[None, :, None], axis=(1, 2)), cell // k), (np.sum(w * idx[None, None, :], axis=(1, 2)), cell % k)):
        am = np.bincount(ap, weights=np.add.reduceat(mass * c, ptr[:-1]) / sm, minlength=h.shape[0]) / cnt
        out.append(float(np.corrcoef(hm, am)[0, 1]))
    return out[0], out[1]


def parity_threshold(selection: str) -> tuple[float, float | None]:
    """0.999 for production-size bins (>= 176 stars). For the small-bin variants the expected r comes from
    parity_subsample.py (production stars subsampled to this variant's per-bin N, same fitter), and the threshold is
    1 - PARITY_MARGIN * (1 - r_expected), min over the two axes."""
    if nmatch_spec(selection):  # same per-aperture N as cut<X>, so the same finite-N expectation
        selection = nmatch_spec(selection)[0]
    if not is_mag_cut(selection):
        return 0.999, None
    f = HERE / f"parity_subsample_{selection}.json"
    if not f.exists():
        raise SystemExit(f"{f} missing: run parity_subsample.py {selection} first (finite-N expected parity)")
    r_exp = min(json.loads(f.read_text())["r_pred_subsampled_prod"])
    return 1 - PARITY_MARGIN * (1 - r_exp), r_exp


def check_pack(npz: Path, selection: str) -> dict[str, Any]:
    """R0's floor / rotation-sign checks unchanged; only the parity threshold is per variant."""
    thr, r_exp = parity_threshold(selection)
    try:
        checks = R0.check_perstar_parity_and_floor(npz, expect_floor=FLOOR)
    except AssertionError as e:
        if thr >= 0.999 or "Per-star parity" not in str(e):
            raise
        # R0 asserts parity before the rotation-sign check, so repeat the floor + sign checks it skipped (cheap).
        z = np.load(npz, allow_pickle=True)
        h, s, n = np.asarray(z["PM_2dhist"], float), np.asarray(z["PM_2dhist_sigma"], float), np.asarray(z["nstarbin"], float)
        sc = h.sum(axis=(1, 2), keepdims=True)
        w, nb = h / sc, n[:, None, None]
        assert np.min(s / sc / np.sqrt(np.maximum(w, 1 / nb) / nb)) >= 0.9999, "Multinomial floor violated"
        k = h.shape[1]
        cx = np.linspace(-float(z["vxrange"]), float(z["vxrange"]), 2 * k + 1)[1::2]
        cy = np.linspace(-float(z["vyrange"]), float(z["vyrange"]), 2 * k + 1)[1::2]
        m1, m2 = np.sum(w * cx[None, :, None], axis=(1, 2)), np.sum(w * cy[None, None, :], axis=(1, 2))
        xb, yb = np.asarray(z["xbin"], float), np.asarray(z["ybin"], float)
        rb, pa = np.hypot(xb, yb), np.radians(R0.PA_KIN)
        vt = (xb * (m1 * np.cos(pa) + m2 * np.sin(pa)) - yb * (m1 * np.sin(pa) - m2 * np.cos(pa))) / np.maximum(rb, 1e-6)
        med = float(np.median(vt[rb > 150.0]))
        assert med < -5.0, f"Wrong x-East rotation sign: med v_T(R>150)={med:.2f}"
        checks = {"med_vT_outer_kms": med}
    r1, r2 = parity_r(npz)
    assert min(r1, r2) > thr, f"Per-star parity {r1:.5f}, {r2:.5f} below threshold {thr:.5f} (expected {r_exp})"
    return {**checks, "r1_parity": r1, "r2_parity": r2, "parity_threshold": thr, "parity_expected_finiteN": r_exp}


def make_pack(xeast: Path, pack_dir: Path) -> None:
    """New DYNAMITE input dir: production pack with only the three HST files replaced."""
    pack_dir.mkdir(parents=True, exist_ok=True)
    for p in PROD_PACK.iterdir():
        if p.is_file() and not p.name.startswith("hst_veldist_") and p.name != "MANIFEST.ecsv":
            shutil.copy2(p, pack_dir / p.name)
    for fn in ("hst_veldist_pm_2dhist.npz", "hst_veldist_aperture.dat", "hst_veldist_bins.dat"):
        shutil.copy2(xeast / fn, pack_dir / fn)


def self_test(n_jobs: int) -> dict[str, Any]:
    """(1) prod selection through load/stars_to_bins == production build_hst_bin_data, bit for bit, every bin;
    (2) refit 3 bins with production settings in a scratch ckpt dir == production checkpoints, bit for bit."""
    st = load_hst_stars(selection_mask("prod"))
    bins, _ = stars_to_bins(st["x"], st["y"], st["pm1"], st["pm2"], st["cov"])
    ref, _, _ = R0.build_hst_bin_data(ASTRO, MASKS["prod"], ADDBACK, REF)
    same = all(np.array_equal(a[k], b[k]) for a, b in zip(bins, ref, strict=True) for k in ("pm1", "pm2", "cov"))
    keys = all(_key(i, bins[i]) == _key(i, ref[i]) for i in range(len(bins)))
    scratch = HERE / "selftest_ckpt"
    shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir(parents=True)
    pick = sorted(range(len(bins)), key=lambda i: len(bins[i]["pm1"]))[200:203]  # three small (fast) bins
    fit_bins(bins, scratch, pick, n_jobs)
    refit = {}
    for i in pick:
        new = pickle.load((scratch / f"bin_{i:04d}.pkl").open("rb"))
        old = pickle.load((PROD_CKPT / f"bin_{i:04d}.pkl").open("rb"))
        a, b = new["solver"], old["solver"]
        refit[i] = {"n": len(bins[i]["pm1"]), "key_equal": new["key"] == old["key"],
                    "samples_bit_equal": bool(np.array_equal(np.asarray(a.samples["intrinsic_pdf"]),
                                                              np.asarray(b.samples["intrinsic_pdf"]))),
                    "max_abs_diff": float(np.max(np.abs(np.asarray(a.samples["intrinsic_pdf"])
                                                        - np.asarray(b.samples["intrinsic_pdf"]))))}
    out = {"bins_bit_identical": same, "keys_identical": keys, "refit": refit}
    (HERE / "selftest.json").write_text(json.dumps(out, indent=1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selection", type=lambda s: s if known_selection(s) else ap.error(f"unknown selection {s}"))
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=16)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--assemble-only", action="store_true")
    ap.add_argument("--seed-from-prod", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        print(json.dumps(self_test(a.n_jobs), indent=1))
        return
    work = HERE / a.selection
    ckpt = work / "ckpt"
    ckpt.mkdir(parents=True, exist_ok=True)
    mask = selection_mask(a.selection)
    st = load_hst_stars(mask)
    if a.selection == "rescale":
        s = rescale_factors(st, mask)
        st["pm1"], st["pm2"], st["cov"] = st["pm1"] * s, st["pm2"] * s, st["cov"] * (s * s)[:, None, None]
        print(f"rescale: factor quantiles 1/50/99% = {np.percentile(s, [1, 50, 99]).round(4).tolist()}", flush=True)
    bins, meta = stars_to_bins(st["x"], st["y"], st["pm1"], st["pm2"], st["cov"])
    if nmatch_spec(a.selection):
        ref, seed = nmatch_spec(a.selection)
        sr = load_hst_stars(selection_mask(ref))
        nref = [len(b["pm1"]) for b in stars_to_bins(sr["x"], sr["y"], sr["pm1"], sr["pm2"], sr["cov"])[0]]
        for i, bd in enumerate(bins):
            pick = np.sort(np.random.default_rng(1_000_003 * seed + i).choice(len(bd["pm1"]), nref[i], replace=False))
            bins[i] = {k: bd[k][pick].copy() for k in ("pm1", "pm2", "cov")}
        st = {"pm1": np.zeros(sum(nref)), "x": np.zeros(0), "y": np.zeros(0)}  # for the counts printed below
    print(f"{a.selection}: {len(st['pm1']):,} stars in {len(bins)} bins", flush=True)
    n = np.array([len(b["pm1"]) for b in bins])
    r = np.hypot(st["x"], st["y"])  # empty for nmatch (counts below then read 0)
    fallback: list[int] = []
    if is_mag_cut(a.selection):
        # shortcut: bins with < MIN_STARS bright stars (all at R > 220") take the non-magnitude-cut star list of the
        # same selection, because the writer cannot drop an aperture without changing the production geometry.
        base = "quality" if a.selection.endswith("_quality") else "prod"
        s0 = load_hst_stars(selection_mask(base))
        b0, _ = stars_to_bins(s0["x"], s0["y"], s0["pm1"], s0["pm2"], s0["cov"])
        fallback = [i for i in range(len(bins)) if n[i] < R0.MIN_STARS]
        for i in fallback:
            bins[i] = b0[i]
        (work / "fallback_bins.json").write_text(json.dumps(fallback))
    print("N per bin: min", n.min(), "bins <10:", int((n < R0.MIN_STARS).sum()), "<30:", int((n < 30).sum()),
          "| stars within 15/30/100/300 arcsec:", [int((r < k).sum()) for k in (15, 30, 100, 300)], flush=True)
    if not a.assemble_only:
        if a.seed_from_prod and a.shard == 0:
            print(f"copied {len(seed_from_prod(bins, ckpt))} identical production checkpoints", flush=True)
        fit_bins(bins, ckpt, list(range(a.shard, len(bins), a.n_shards)), a.n_jobs)
        if a.n_shards > 1:
            return
    checks = assemble(bins, meta, ckpt, work, a.selection)
    make_pack(work / "xeast", work / "pack")
    reused = work / "reused_from_prod.json"
    n_reused = len(json.loads(reused.read_text())) if reused.exists() else 0
    summary = {"selection": a.selection, "n_stars": int(len(st["pm1"])), "n_bins_reused_from_prod": n_reused,
               "n_fallback_bins": len(fallback), "checks": checks, "pack": str(work / "pack"),
               "npz_md5": R0.md5_file(work / "pack/hst_veldist_pm_2dhist.npz")}
    (work / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
