#!/usr/bin/env python3
"""Targeted 6-model 7-dataset DYNAMITE validation suite on pack_p1_7set.

Fits all 4 Paper I baseline datasets (MUSE, F814W<18.5 HST PM, Gaia DR4 PM, Gaia DR4 RVS) PLUS
the 3 outer HST/JWST PM fields with extended Gaia DR4 elliptical addback (Ziliotto+26, Scalco+21 F2/F3,
Bellini+18 F1 — 110 new bins, 23.9k stars, zero Gaia DR4 overlap).

Usage:
  python run_p1_7set_suite.py run <model_key> [--cores 16]
  python run_p1_7set_suite.py summary
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import os
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from astropy.table import Table

W = Path(os.environ.get("W", "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"))
PACK_7 = W / "dr4std/pack_p1_7set"
BASE_FLAT_CFG = W / "dr4std/p1_grid_final/flat_g1/config.yaml"
BASE_CMC_CFG = W / "dr4std/p1_grid_final/cmc_g1/config.yaml"
SUITE_ROOT = W / "dr4std/p1_7set_suite"

# Exact matched rows from flat_g1 (rows 0, 3, 5, 7, 19) and cmc_g1 (row 1)
MODELS: dict[str, dict[str, Any]] = {
    "flat_m30_ax": {
        "family": "flat",
        "m_bh": 30000.0,
        "mscale_sbh": 1.9761,
        "rscale_sbh": 0.8696,
        "q": 0.4477,
        "p": 0.998,
        "u": 0.999,
        "ml": 2.30,
        "full_moments": True,
        "ref_4set_chi2": 360802.7,
    },
    "flat_m20_ax": {
        "family": "flat",
        "m_bh": 20000.0,
        "mscale_sbh": 1.4724,
        "rscale_sbh": 0.5543,
        "q": 0.4477,
        "p": 0.998,
        "u": 0.999,
        "ml": 2.30,
        "full_moments": False,
        "ref_4set_chi2": 361006.6,
    },
    "flat_m50_ax": {
        "family": "flat",
        "m_bh": 50000.0,
        "mscale_sbh": 2.0955,
        "rscale_sbh": 1.0870,
        "q": 0.4477,
        "p": 0.998,
        "u": 0.999,
        "ml": 2.28,
        "full_moments": False,
        "ref_4set_chi2": 360836.2,
    },
    "flat_m0_ax": {
        "family": "flat",
        "m_bh": 165.0,
        "mscale_sbh": 1.5000,
        "rscale_sbh": 0.4348,
        "q": 0.4477,
        "p": 0.998,
        "u": 0.999,
        "ml": 2.30,
        "full_moments": False,
        "ref_4set_chi2": 361096.8,
    },
    "cmc_m0_ax": {
        "family": "cmc",
        "m_bh": 165.0,
        "mscale_sbh": 6.5231,
        "rscale_sbh": 1.4477,
        "q": 0.4477,
        "p": 0.998,
        "u": 0.999,
        "ml": 2.30,
        "full_moments": False,
        "ref_4set_chi2": 360808.8,
    },
    "flat_m30_tri": {
        "family": "flat",
        "m_bh": 30000.0,
        "mscale_sbh": 1.9761,
        "rscale_sbh": 0.8696,
        "q": 0.4477,
        "p": 0.9754,
        "u": 0.9880,
        "ml": 2.30,
        "full_moments": False,
        "ref_4set_chi2": 360912.0,
    },
}

OUTER_KINS: dict[str, dict[str, Any]] = {
    "ziliotto_pm": {
        "weight": 1.0,
        "type": "ProperMotions",
        "datafile": "ziliotto_veldist_pm_2dhist.npz",
        "aperturefile": "ziliotto_veldist_aperture.dat",
        "binfile": "ziliotto_veldist_bins.dat",
        "cov_file": "cov_ziliotto.npz",
    },
    "scalco_pm": {
        "weight": 1.0,
        "type": "ProperMotions",
        "datafile": "scalco_f2f3_veldist_pm_2dhist.npz",
        "aperturefile": "scalco_f2f3_veldist_aperture.dat",
        "binfile": "scalco_f2f3_veldist_bins.dat",
        "cov_file": "cov_scalco_f2f3.npz",
    },
    "bellini_pm": {
        "weight": 1.0,
        "type": "ProperMotions",
        "datafile": "bellini_f1_veldist_pm_2dhist.npz",
        "aperturefile": "bellini_f1_veldist_aperture.dat",
        "binfile": "bellini_f1_veldist_bins.dat",
        "cov_file": "cov_bellini_f1.npz",
    },
}

BOOK: dict[str, Any] = {
    "orblib_done": False,
    "weights_done": False,
    "all_done": False,
    "chi2": np.nan,
    "kinchi2": np.nan,
    "kinmapchi2": np.nan,
    "chi2_ext_added": 0.0,
    "directory": "",
    "time_modified": "",
    "which_iter": 0,
}


class _NoOpGen:
    status = {"stop": False}

    def generate(self, current_models=None):
        return


def _setup_env(cores: int) -> None:
    nt = str(max(1, int(cores)))
    for k, v in {
        "W": str(W),
        "OMP_PROC_BIND": "false",
        "GOMP_SPINCOUNT": "0",
        "OMP_WAIT_POLICY": "PASSIVE",
        "OMP_NUM_THREADS": nt,
        "MKL_NUM_THREADS": nt,
        "OPENBLAS_NUM_THREADS": "1",
        "DYNAMITE_PM_FLOAT32": "1",
        "MKL_ENABLE_INSTRUCTIONS": "AVX512_E4",
        "MKL_THREADING_LAYER": "GNU",
    }.items():
        os.environ[k] = v
    imbh_dir = W / "veldist/experiments/fitstat/imbh_diag"
    extras = [
        W / "dynamite-prod",
        W / "dynamite_analysis-prod",
        W / "veldist/src",
        imbh_dir,
    ]
    if imbh_dir.is_dir():
        extras.extend(sorted(p for p in imbh_dir.iterdir() if p.is_dir()))
    for p in extras:
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)


def run_one(key: str, cores: int) -> None:
    if key not in MODELS:
        raise SystemExit(f"Unknown model key {key}; choose from {list(MODELS)}")
    _setup_env(cores)
    import dynamite as dyn

    spec = MODELS[key]
    mdir = SUITE_ROOT / key
    out_dir = mdir / "NGC5139_output"
    mdir.mkdir(parents=True, exist_ok=True)

    base_cfg = yaml.safe_load((BASE_FLAT_CFG if spec["family"] == "flat" else BASE_CMC_CFG).read_text())
    cfg = yaml.safe_load(yaml.safe_dump(base_cfg, sort_keys=False))
    cfg["io_settings"]["input_directory"] = str(PACK_7) + "/"
    cfg["io_settings"]["output_directory"] = str(out_dir) + "/"
    cfg["system_components"]["stars"]["kinematics"].update(OUTER_KINS)

    # Pin single exact model parameters
    cfg["system_components"]["bh"]["parameters"]["m"]["value"] = float(np.log10(spec["m_bh"]))
    cfg["system_components"]["sbh"]["parameters"]["mscale"]["value"] = float(np.log10(spec["mscale_sbh"]))
    cfg["system_components"]["sbh"]["parameters"]["rscale"]["value"] = float(np.log10(spec["rscale_sbh"]))
    cfg["system_components"]["stars"]["parameters"]["q"]["value"] = float(spec["q"])
    cfg["system_components"]["stars"]["parameters"]["p"]["value"] = float(spec["p"])
    cfg["system_components"]["stars"]["parameters"]["u"]["value"] = float(spec["u"])
    cfg["system_parameters"]["ml"]["value"] = float(spec["ml"])

    cfg["parameter_space_settings"]["stopping_criteria"]["n_max_mods"] = 1
    cfg["parameter_space_settings"]["stopping_criteria"]["n_max_iter"] = 1

    cfg["multiprocessing_settings"]["total_cores"] = int(cores)
    cfg["multiprocessing_settings"]["orblib_workers"] = int(cores)
    cfg["multiprocessing_settings"]["orblib_mkl_threads"] = int(cores)
    cfg["multiprocessing_settings"]["ncpus"] = 1
    cfg["multiprocessing_settings"]["ncpus_weights"] = 1
    cfg["multiprocessing_settings"]["qgrid_light_only"] = not bool(spec["full_moments"])

    cfg_path = mdir / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))

    t0 = time.perf_counter()
    c = dyn.config_reader.Configuration(
        str(cfg_path), reset_logging=True, user_logfile=False, reset_existing_output=False
    )
    tbl = c.all_models.table
    params = {
        "m-bh": float(spec["m_bh"]),
        "a-bh": 0.01,
        "mscale-sbh": float(spec["mscale_sbh"]),
        "rscale-sbh": float(spec["rscale_sbh"]),
        "c-dh": 5.0,
        "f-dh": 1e-6,
        "q-stars": float(spec["q"]),
        "p-stars": float(spec["p"]),
        "u-stars": float(spec["u"]),
        "a-vesc": 0.0,
        "ml": float(spec["ml"]),
    }
    if len(tbl) == 0:
        row = {col: params[col] for col in tbl.colnames if col in params}
        row.update(BOOK)
        missing = set(tbl.colnames) - set(row)
        assert not missing, f"columns missing: {missing}"
        tbl.add_row(row)
        c.all_models.save()

    if not bool(np.all(np.asarray(c.all_models.table["all_done"], bool))):
        dyn.model_iterator.PooledModelIterator(
            config=c, par_generator=_NoOpGen(), do_dummy_run=False
        ).run_iteration()

    t_tbl = Table.read(out_dir / "all_models.ecsv")
    chi2 = float(t_tbl["kinchi2"][0])
    rel = str(t_tbl["directory"][0]).strip()
    wf = out_dir / "models" / rel / "orbit_weights.ecsv"
    cert = bool(Table.read(wf).meta.get("certified", False)) if wf.exists() else False
    print(
        f"DONE {key}: 7-set kinchi2={chi2:.2f} cert={cert} "
        f"(4-set ref={spec['ref_4set_chi2']:.1f}) in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )


def _extract_7set_orbits(mdir: Path, out_dir: Path) -> dict[str, Any]:
    """Extract 3D intrinsic beta_r(r) and orbit fractions from flat_m30_ax full 3D qgrid."""
    import dynamite as dyn
    from dynamite_analysis.diagnostics import orbit_rlz_from_orbclass

    cfg = yaml.safe_load((mdir / "config.yaml").read_text())
    orb_s = cfg["orblib_settings"]
    nE, nI2, nI3, dither = int(orb_s["nE"]), int(orb_s["nI2"]), int(orb_s["nI3"]), int(orb_s["dithering"])
    dist_mpc = float(cfg["system_attributes"]["distMPc"])

    c = dyn.config_reader.Configuration(
        str(mdir / "config.yaml"), reset_logging=True, user_logfile=False, reset_existing_output=False
    )
    model = c.all_models.get_model_from_row(0)
    mod_dir = Path(model.directory_noml)
    ml_dir = Path(model.directory)
    intmoms = mod_dir / "datfil/intmoms.npz"
    if not intmoms.exists():
        orblib = dyn.orblib.LegacyOrbitLibrary(config=c, mod_dir=model.directory_noml, parset=model.parset)
        m_int, _ = orblib.read_orbit_intrinsic_moments(cache=True)
        del m_int
    assert intmoms.exists(), f"Missing {intmoms}"

    w = np.asarray(Table.read(ml_dir / "orbit_weights.ecsv")["weights"], dtype=float)
    r_orb, lz_orb, _ = orbit_rlz_from_orbclass(str(mod_dir) + "/", w, nE, nI2, nI3, dither, dist_mpc, return_L=True)
    n_orb = len(w)
    is_box = np.zeros(n_orb, bool)
    is_box[2 * nE * nI2 * nI3 :] = True
    wn = w / w.sum()
    bulk = float(wn[(r_orb >= 180.0) & ~is_box] @ lz_orb[(r_orb >= 180.0) & ~is_box])
    bsign = 1.0 if bulk >= 0 else -1.0
    re = np.geomspace(0.2, 4000.0, 26)
    tube = ~is_box
    w_co = np.array([wn[tube & (r_orb >= a) & (r_orb < b) & (bsign * lz_orb > 0)].sum() for a, b in zip(re[:-1], re[1:])])
    w_ct = np.array([wn[tube & (r_orb >= a) & (r_orb < b) & (bsign * lz_orb < 0)].sum() for a, b in zip(re[:-1], re[1:])])
    w_bx = np.array([wn[is_box & (r_orb >= a) & (r_orb < b)].sum() for a, b in zip(re[:-1], re[1:])])
    with np.errstate(invalid="ignore", divide="ignore"):
        frac_tube = w_ct / (w_co + w_ct)

    np.savez(
        out_dir / "r4_lambdaz_7set.npz",
        weight=w,
        weight_norm=wn,
        lz=lz_orb,
        r_arcsec=r_orb,
        is_box=is_box,
        r_edges=re,
        w_co=w_co,
        w_counter=w_ct,
        w_box=w_bx,
        frac_counter_of_tubes=frac_tube,
        bulk_sign=bsign,
    )

    with zipfile.ZipFile(intmoms) as zf, zf.open("intmoms.npy") as fh:
        ver = np.lib.format.read_magic(fh)
        shape, fortran, dtype = np.lib.format._read_array_header(fh, ver)
        assert not fortran
        per = int(np.prod(shape[1:]))
        n_cells = int(np.prod(shape[1:4]))
        S = np.zeros((n_cells, 13), dtype=np.float64)
        for i0 in range(0, shape[0], 400):
            k = min(400, shape[0] - i0)
            buf = fh.read(k * per * dtype.itemsize)
            blk = np.frombuffer(buf, dtype=dtype).reshape((k,) + shape[1:])
            d = blk[..., 0].reshape(k, -1)
            m = blk[..., 1:13].reshape(k, -1, 12)
            wd = w[i0 : i0 + k, None] * d
            S[:, 0] += wd.sum(0)
            S[:, 1:] += np.einsum("kc,kcm->cm", wd, m)
    S = S.reshape(shape[1:4] + (13,))
    g = np.load(mod_dir / "datfil/int_grid.npz")

    d = S[..., 0]
    ok = d > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        m = S[..., 1:] / d[..., None]
    x, y, z = m[..., 0], m[..., 1], m[..., 2]
    v1 = m[..., 3:6]
    v2 = np.empty(d.shape + (3, 3))
    v2[..., 0, 0], v2[..., 1, 1], v2[..., 2, 2] = m[..., 6], m[..., 7], m[..., 8]
    v2[..., 0, 1] = v2[..., 1, 0] = m[..., 9]
    v2[..., 1, 2] = v2[..., 2, 1] = m[..., 10]
    v2[..., 2, 0] = v2[..., 0, 2] = m[..., 11]
    R = np.hypot(x, y)
    rr = np.sqrt(R**2 + z**2)
    with np.errstate(invalid="ignore", divide="ignore"):
        er = np.stack([x / rr, y / rr, z / rr], -1)
        et = np.stack([x * z / (R * rr), y * z / (R * rr), -R / rr], -1)
        ep = np.stack([-y / R, x / R, np.zeros_like(R)], -1)
    Nmat = np.stack([er, et, ep], -1)
    sig_c = v2 - v1[..., :, None] * v1[..., None, :]
    sig_s = np.einsum("...ia,...ij,...jb->...ab", Nmat, sig_c, Nmat)
    srr, sth, sph = sig_s[..., 0, 0], sig_s[..., 1, 1], sig_s[..., 2, 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        beta_cell = 1.0 - 0.5 * (sth + sph) / srr
    beta_cell[~ok] = np.nan
    mass = np.where(ok, d, 0.0)

    def shellsum(a: np.ndarray) -> np.ndarray:
        return np.nansum(np.where(ok, a, 0.0) * mass, axis=(1, 2))

    with np.errstate(invalid="ignore", divide="ignore"):
        beta_r = 1.0 - 0.5 * (shellsum(sth) + shellsum(sph)) / shellsum(srr)
        r_mass = shellsum(rr) / mass.sum((1, 2))
    fin = ok & np.isfinite(beta_cell)
    wb = np.where(fin, mass, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        beta_mer = np.where(wb.sum(2) > 0, (np.where(fin, beta_cell, 0.0) * wb).sum(2) / wb.sum(2), np.nan)

    np.savez(
        out_dir / "r5_beta_7set.npz",
        r_edges=g["r"],
        r_prof_mass=r_mass,
        beta_r=beta_r,
        shell_mass=mass.sum((1, 2)),
        R_mer=np.nanmean(R, axis=2),
        z_mer=np.nanmean(z, axis=2),
        beta_mer=beta_mer,
        mass_mer=mass.sum(2),
    )
    ok_r = np.isfinite(r_mass) & np.isfinite(beta_r)
    orb_summary = {
        "r_mass": [round(float(v), 2) for v in r_mass[ok_r]],
        "beta_r": [round(float(v), 4) for v in beta_r[ok_r]],
        "beta_r_at_3": float(np.interp(3.0, r_mass[ok_r], beta_r[ok_r])),
        "beta_r_at_10": float(np.interp(10.0, r_mass[ok_r], beta_r[ok_r])),
        "beta_r_at_50": float(np.interp(50.0, r_mass[ok_r], beta_r[ok_r])),
        "beta_r_at_150": float(np.interp(150.0, r_mass[ok_r], beta_r[ok_r])),
        "beta_r_at_287": float(np.interp(287.0, r_mass[ok_r], beta_r[ok_r])),
        "beta_r_at_600": float(np.interp(600.0, r_mass[ok_r], beta_r[ok_r])),
        "beta_r_at_1200": float(np.interp(1200.0, r_mass[ok_r], beta_r[ok_r])),
        "total_co_frac": float(w_co.sum()),
        "total_counter_frac": float(w_ct.sum()),
        "total_box_frac": float(w_bx.sum()),
    }
    (out_dir / "orbit_summary_7set.json").write_text(json.dumps(orb_summary, indent=2) + "\n")
    print(f"3D anisotropy summary: { {k: round(v, 4) for k, v in orb_summary.items() if isinstance(v, float)} }", flush=True)
    return orb_summary


def _extract_one_model(key: str) -> dict[str, Any]:
    """Extract per-dataset exact native Laplace Q and histograms for one completed model."""
    _setup_env(2)
    import dynamite as dyn

    spec = MODELS[key]
    mdir = SUITE_ROOT / key
    ecsv = mdir / "NGC5139_output/all_models.ecsv"
    if not ecsv.exists():
        return {"key": key, "skip": True}
    t = Table.read(ecsv)
    if not bool(t["all_done"][0]):
        return {"key": key, "skip": True}
    chi2 = float(t["kinchi2"][0])

    c = dyn.config_reader.Configuration(
        str(mdir / "config.yaml"), reset_logging=True, user_logfile=False, reset_existing_output=False
    )
    m = c.all_models.get_model_from_row(0)
    wf = Path(m.directory) / "orbit_weights.ecsv"
    wtbl = Table.read(wf)
    cert = bool(wtbl.meta.get("certified", False))
    w = np.asarray(wtbl["weights"], dtype=np.float64)
    lib = dyn.orblib.LegacyOrbitLibrary(config=c, mod_dir=m.directory_noml, parset=m.parset)
    lib.n_orbs = len(w)
    stars_comp = c.system.get_unique_triaxial_visible_component()
    kins = stars_comp.kinematic_data
    all_prj = np.asarray(stars_comp.mge_lum.get_projected_masses(nocalc=True), dtype=np.float64)
    ap_off = 0

    q_by_set: dict[str, float] = {}
    mod_hists: dict[str, np.ndarray] = {}
    with lib.hold_decompressed():
        for ki, kobj in enumerate(kins):
            kname = str(kobj.name)
            n_ap = int(kobj.n_spatial_bins)
            if kname in ("hst_pm", "gaia_pm", "ziliotto_pm", "scalco_pm", "bellini_pm"):
                chunks = []
                for g0 in range(0, n_ap, 64):
                    g1 = min(g0 + 64, n_ap)
                    lib.read_vel_histograms(kin_sets=[ki], skip_density=True, dtype=np.float32, ap_group=(g0, g1))
                    vh = lib.vel_histograms[ki]
                    ok = np.asarray(
                        kobj.transform_orblib_to_observables(vh, c.settings.weight_solver_settings), dtype=np.float32
                    )
                    flat = ok.reshape(ok.shape[0], -1)
                    mf = np.zeros(flat.shape[1], dtype=np.float64)
                    for o0 in range(0, ok.shape[0], 2048):
                        mf += w[o0 : o0 + 2048] @ np.asarray(flat[o0 : o0 + 2048], dtype=np.float64)
                    chunks.append(mf.reshape(g1 - g0, -1))
                    lib.vel_histograms[ki] = None
                mh_raw = np.vstack(chunks)
            else:
                lib.read_vel_histograms(kin_sets=[ki], skip_density=True, dtype=np.float32)
                vh = lib.vel_histograms[ki]
                if len(vh.y[0, ..., 0].shape) == 1:
                    vh.y[:, 0, :] = 0.0
                    vh.y[:, -1, :] = 0.0
                ok = np.asarray(
                    kobj.transform_orblib_to_observables(vh, c.settings.weight_solver_settings), dtype=np.float32
                )
                flat = ok.reshape(ok.shape[0], -1)
                mf = np.zeros(flat.shape[1], dtype=np.float64)
                for o0 in range(0, ok.shape[0], 2048):
                    mf += w[o0 : o0 + 2048] @ np.asarray(flat[o0 : o0 + 2048], dtype=np.float64)
                mh_raw = mf.reshape(n_ap, -1)
                lib.vel_histograms[ki] = None

            # Exact native full-covariance Laplace -2 ln L (matches weight_solvers.py)
            prj_mass = all_prj[ap_off : ap_off + n_ap]
            ap_off += n_ap
            cov_file = Path(c.settings.io_settings["input_directory"]) / str(kobj.cov_file)
            with np.load(cov_file) as cz:
                Lt = np.asarray(cz["Lt"], dtype=np.float64)
                tgt = np.asarray(cz["target"], dtype=np.float64).reshape(n_ap, -1)
            quad = 0.0
            for a in range(n_ap):
                if prj_mass[a] > 0.0:
                    res = (mh_raw[a] / float(prj_mass[a])) @ Lt[a].T - tgt[a]
                    quad += float(res @ res)
            q_by_set[kname] = round(quad, 2)

            mh_norm = np.maximum(mh_raw, 0.0)
            mh_norm /= np.maximum(mh_norm.sum(axis=1, keepdims=True), 1e-300)
            mod_hists[kname] = mh_norm.astype(np.float32)

    q_sum = round(float(sum(q_by_set.values())), 2)
    print(
        f"  {key:14s}: 7set={chi2:10.2f} recon={q_sum:10.2f} (diff={chi2 - q_sum:+.2f}) "
        f"cert={cert} (4set={spec['ref_4set_chi2']:9.1f})\n    Q_by_set={q_by_set}",
        flush=True,
    )
    return {
        "key": key,
        "skip": False,
        "kinchi2_7set": round(chi2, 2),
        "q_sum": q_sum,
        "ref_4set": spec["ref_4set_chi2"],
        "certified": cert,
        "q_by_set": q_by_set,
        "hst_central": mod_hists["hst_pm"][:260].astype(np.float64),
        "mod_hists": mod_hists if key in ("flat_m30_ax", "cmc_m0_ax", "flat_m30_tri") else None,
    }


def _load_pack_data_hists() -> dict[str, np.ndarray]:
    """Load data histograms for all 7 datasets from PACK_7."""
    out: dict[str, np.ndarray] = {}
    for kname, ecsv in (("veldist", "veldist_kinematics.ecsv"), ("rvs", "rvs_veldist_kinematics.ecsv")):
        tbl = Table.read(PACK_7 / ecsv)
        n_c = len(tbl.meta["vcent"])
        arr = np.column_stack([np.asarray(tbl[f"losvd_{j}"], float) for j in range(n_c)])
        out[f"{kname}|data"] = arr.astype(np.float32)
    for kname, stem in (
        ("hst_pm", "hst_veldist"),
        ("gaia_pm", "gaia_veldist"),
        ("ziliotto_pm", "ziliotto_veldist"),
        ("scalco_pm", "scalco_f2f3_veldist"),
        ("bellini_pm", "bellini_f1_veldist"),
    ):
        with np.load(PACK_7 / f"{stem}_pm_2dhist.npz") as z:
            n_ap = int(z["PM_2dhist"].shape[0])
            out[f"{kname}|data"] = np.asarray(z["PM_2dhist"], float).reshape(n_ap, -1).astype(np.float32)
    return out


def run_summary() -> None:
    """Summarize all completed 7-dataset suite models, central IMBH contrasts, and 3D anisotropy."""
    _setup_env(8)
    import score as sc

    out_dir = SUITE_ROOT / "extracted"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # Extract all 6 models in parallel (6 workers)
    with ProcessPoolExecutor(max_workers=len(MODELS)) as ex:
        results = list(ex.map(_extract_one_model, list(MODELS.keys())))

    rows = []
    hists_out = _load_pack_data_hists()
    hst_all: dict[str, np.ndarray] = {}
    tag_map = {"flat_m30_ax": "flat", "cmc_m0_ax": "cmc", "flat_m30_tri": "tri"}

    for res in results:
        if res.get("skip"):
            continue
        key = res["key"]
        rows.append(
            {
                "key": key,
                "kinchi2_7set": res["kinchi2_7set"],
                "q_sum": res["q_sum"],
                "ref_4set": res["ref_4set"],
                "certified": res["certified"],
                "q_by_set": res["q_by_set"],
            }
        )
        hst_all[key] = res["hst_central"]
        if res["mod_hists"] is not None:
            tag = tag_map[key]
            for kname, arr in res["mod_hists"].items():
                hists_out[f"{kname}|model|{tag}"] = arr

    # Central R<30" raw HST IMBH contrast D(M_IMBH) vs cmc_m0_ax
    central_d: dict[str, Any] = {}
    if "cmc_m0_ax" in hst_all:
        keys_order = ["cmc_m0_ax"] + [
            k for k in ("flat_m0_ax", "flat_m20_ax", "flat_m30_ax", "flat_m50_ax", "flat_m30_tri") if k in hst_all
        ]
        stars = sc.ring_stars(raw=True)
        mag = stars[3]
        hs = [hst_all[k] for k in keys_order]
        lnl = sc.star_lnl(stars, hs)
        for cut, ckey in ((18.5, "18.5_c0"), (19.5, "19.5_c0")):
            d_val, d_err, _ = sc.d_table(lnl, mag < cut, centre=-0.075)
            central_d[ckey] = {
                k: {"D": round(float(d_val[i]), 3), "err": round(float(d_err[i]), 3)}
                for i, k in enumerate(keys_order)
            }
        print(f"Central R<30\" raw HST D (<18.5): {central_d['18.5_c0']}", flush=True)
        print(f"Central R<30\" raw HST D (<19.5): {central_d['19.5_c0']}", flush=True)

    # Full 3D intrinsic beta_r(r) from flat_m30_ax
    orb_summary: dict[str, Any] = {}
    if (SUITE_ROOT / "flat_m30_ax/NGC5139_output/all_models.ecsv").exists():
        orb_summary = _extract_7set_orbits(SUITE_ROOT / "flat_m30_ax", out_dir)

    payload = {"models": rows, "central_D": central_d, "orbit_summary_flat_m30_ax": orb_summary}
    (out_dir / "suite_summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    np.savez_compressed(out_dir / "model_hists_7set.npz", **hists_out)
    print(f"Wrote {out_dir} in {time.perf_counter() - t0:.1f}s", flush=True)


def main() -> None:
    cmd = sys.argv[1]
    if cmd == "run":
        cores = 16
        if "--cores" in sys.argv:
            cores = int(sys.argv[sys.argv.index("--cores") + 1])
        run_one(sys.argv[2], cores=cores)
    elif cmd == "summary":
        run_summary()
    else:
        raise SystemExit(f"Unknown command: {cmd}")


if __name__ == "__main__":
    main()
