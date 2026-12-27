#!/usr/bin/env python3
"""Paired 7-dataset v2 mock-calibration refit on pack_p1_7set_v2.

Reuses the exact paired mock realizations (mock_<truth>_<idx>.npz, core_aps.npy)
so Monte Carlo sampling noise cancels identically between v1 and v2, while building
mock HST covariances about pack_p1_7set_v2's exact h0_expansion_model_v2.npz.

Usage:
  ENV_mkl python p1_mock_refit_v2.py prep
  ENV_mkl python p1_mock_refit_v2.py solve <truth_tag> <idx_start> <idx_end> [--cores 16]
  ENV_mkl python p1_mock_refit_v2.py score [--n-mocks 10]
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from astropy.table import Table

W = Path(os.environ.get("W", "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"))
P1V2 = W / "dr4std/p1_v2"
PACK = P1V2 / "pack_p1_7set_v2"
ROOT = P1V2 / "grid_7set_v2"
SRC_MOCKS = W / "dr4std/p1_grid_final/matched_mocks"
MOCK_DIR = P1V2 / "matched_mocks"
OUT_JSON = P1V2 / "extracted/r3_10_p1_v2.json"

FIT_LABELS: dict[str, tuple[str, str]] = {
    "0": ("cmc_g1", "cmc_bh000_m100_ml230"),
    "30000": ("flat_g1", "flat_bh300_ml230"),
    "50000": ("flat_g1", "flat_bh500_ml228"),
}


def _setup_imports(cores: int) -> None:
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
    imbh_root = W / "veldist/experiments/fitstat/imbh_diag"
    extra_paths = [
        str(W / "dynamite-prod"),
        str(W / "veldist/src"),
        str(imbh_root / "t4_injection"),
        str(imbh_root),
        *[str(d) for d in sorted(imbh_root.iterdir()) if d.is_dir()],
    ]
    for p in extra_paths:
        if p not in sys.path:
            sys.path.insert(0, p)


def _resolve_fit_spec() -> dict[str, tuple[str, int]]:
    out: dict[str, tuple[str, int]] = {}
    for fk, (batch, target_lbl) in FIT_LABELS.items():
        recs = json.loads((ROOT / batch / "rows.json").read_text())
        idx = next((i for i, r in enumerate(recs) if r["label"] == target_lbl), None)
        if idx is None:
            msg = f"Label {target_lbl} not found in {batch}/rows.json"
            raise RuntimeError(msg)
        out[fk] = (batch, idx)
    return out


def stage_prep() -> None:
    import dynamite as dyn

    MOCK_DIR.mkdir(parents=True, exist_ok=True)
    # Build v2 h0_hst.npy directly from pack_p1_7set_v2/h0_expansion_model_v2.npz with 5e-3 uniform floor
    with np.load(PACK / "h0_expansion_model_v2.npz") as hz:
        h0_raw = np.asarray(hz["hst_pm"], dtype=np.float64)
    h0_raw = np.maximum(h0_raw, 0.0)
    h0_raw /= np.maximum(h0_raw.sum(axis=1, keepdims=True), 1e-300)
    h0_v2 = (1.0 - 5e-3) * h0_raw + (5e-3 / h0_raw.shape[1])
    np.save(MOCK_DIR / "h0_hst.npy", h0_v2)

    dst_caps = MOCK_DIR / "core_aps.npy"
    if not dst_caps.exists():
        os.symlink(SRC_MOCKS / "core_aps.npy", dst_caps)
    for mnpz in sorted(SRC_MOCKS.glob("mock_*.npz")):
        dst = MOCK_DIR / mnpz.name
        if not dst.exists():
            os.symlink(mnpz, dst)

    fit_spec = _resolve_fit_spec()
    core_aps = np.load(MOCK_DIR / "core_aps.npy")
    g1_max = int(core_aps.max()) + 1
    for fk, (batch, row) in fit_spec.items():
        out_f = MOCK_DIR / f"orb_core_{fk}.npy"
        if out_f.exists():
            continue
        bdir = ROOT / batch
        cfg = dyn.config_reader.Configuration(
            str(bdir / "config.yaml"), reset_logging=True, user_logfile=False, reset_existing_output=False
        )
        m = cfg.all_models.get_model_from_row(row)
        w = np.asarray(Table.read(Path(m.directory) / "orbit_weights.ecsv")["weights"], dtype=np.float64)
        lib = dyn.orblib.LegacyOrbitLibrary(config=cfg, mod_dir=m.directory_noml, parset=m.parset)
        lib.n_orbs = len(w)
        kins = cfg.system.get_unique_triaxial_visible_component().kinematic_data
        ki = next(i for i, k in enumerate(kins) if str(k.name) == "hst_pm")
        kobj = kins[ki]
        chunks = []
        with lib.hold_decompressed():
            for g0 in range(0, g1_max, 64):
                g1 = min(g0 + 64, g1_max)
                lib.read_vel_histograms(kin_sets=[ki], skip_density=True, dtype=np.float32, ap_group=(g0, g1))
                vh = lib.vel_histograms[ki]
                ok = np.asarray(kobj.transform_orblib_to_observables(vh, cfg.settings.weight_solver_settings), dtype=np.float32)
                chunks.append(ok.reshape(ok.shape[0], g1 - g0, -1))
                lib.vel_histograms[ki] = None
        full_core = np.concatenate(chunks, axis=1)[:, core_aps, :]
        np.save(out_f, full_core.astype(np.float32))
        print(f"[v2 mock prep] Cached {out_f.name}: shape={full_core.shape}", flush=True)


def stage_solve(truth_mk: str, idx_start: int, idx_end: int, cores: int) -> None:
    import dynamite as dyn
    import p1_mock_refit as pm4

    pm4.PACK = PACK
    h0 = np.load(MOCK_DIR / "h0_hst.npy")
    fit_spec = _resolve_fit_spec()
    fit_handles: dict[str, tuple[Any, Path, dict[str, Any], Table, Path]] = {}
    for fk, (batch, row) in fit_spec.items():
        bdir = ROOT / batch
        cfg = dyn.config_reader.Configuration(
            str(bdir / "config.yaml"), reset_logging=True, user_logfile=False, reset_existing_output=False
        )
        m = cfg.all_models.get_model_from_row(row)
        orblib = dyn.orblib.LegacyOrbitLibrary(config=cfg, mod_dir=m.directory_noml, parset=m.parset)
        base_cfg = yaml.safe_load((bdir / "config.yaml").read_text())
        tbl_row = Table.read(bdir / "NGC5139_output/all_models.ecsv")[row : row + 1]
        fit_handles[fk] = (orblib, bdir, base_cfg, tbl_row, Path(m.directory_noml))

    wdir_out = MOCK_DIR / "weights"
    wdir_out.mkdir(parents=True, exist_ok=True)
    work_root = Path(os.environ.get("TMPDIR", str(MOCK_DIR))) / f"work_{truth_mk}_{idx_start}_{idx_end}"
    work_root.mkdir(parents=True, exist_ok=True)

    for idx in range(idx_start, idx_end):
        tag = f"{truth_mk}_{idx:02d}"
        needed = [fk for fk in ("0", "30000", "50000") if not (wdir_out / f"w_{tag}_fit{fk}.npy").exists()]
        if not needed:
            print(f"[v2 mock] {tag}: cached, skipping.", flush=True)
            continue
        t0 = time.time()
        with np.load(MOCK_DIR / f"mock_{tag}.npz") as mz:
            v_fit = np.asarray(mz["fit"], dtype=np.float64)
        cov_path = work_root / f"cov_hst_{tag}.npz"
        pm4._build_mock_cov_hst(v_fit, h0, cov_path)
        print(f"[v2 mock] {tag}: built cov_hst in {time.time() - t0:.1f}s", flush=True)

        for fk in needed:
            ts = time.time()
            orblib, bdir, base_cfg, tbl_row, mod_src = fit_handles[fk]
            vdir = work_root / f"{tag}_fit{fk}"
            if vdir.exists():
                shutil.rmtree(vdir)
            out_v = vdir / "NGC5139_output"
            mod_v = out_v / "models" / mod_src.name
            ml_name = Path(str(tbl_row["directory"][0]).rstrip("/")).name
            (mod_v / ml_name).mkdir(parents=True, exist_ok=True)
            ma_src = bdir / "NGC5139_output/mass_aper.ecsv"
            if ma_src.exists():
                os.symlink(ma_src, out_v / "mass_aper.ecsv")
            dat_v = mod_v / "datfil"
            dat_v.mkdir(parents=True, exist_ok=True)
            for mf in (mod_src / "datfil").glob("mass_*"):
                os.symlink(mf, dat_v / mf.name)

            vc = yaml.safe_load(yaml.safe_dump(base_cfg, sort_keys=False))
            vc["io_settings"]["output_directory"] = str(out_v) + "/"
            vc["multiprocessing_settings"]["orblib_mkl_threads"] = int(cores)
            vc["multiprocessing_settings"]["total_cores"] = int(cores)
            vc["system_components"]["stars"]["kinematics"]["hst_pm"]["cov_file"] = str(cov_path)
            vcfg = vdir / "config.yaml"
            vcfg.write_text(yaml.safe_dump(vc, sort_keys=False))

            t1 = tbl_row.copy()
            t1["orblib_done"] = False
            t1["weights_done"] = False
            t1["all_done"] = False
            t1.write(out_v / "all_models.ecsv", format="ascii.ecsv", overwrite=True)

            cv = dyn.config_reader.Configuration(
                str(vcfg), reset_logging=True, user_logfile=False, reset_existing_output=False
            )
            mv = cv.all_models.get_model_from_row(0)
            mv.get_weights(orblib=orblib)
            wv = np.asarray(mv.weights, dtype=np.float64)
            if not (np.isfinite(wv).all() and wv.sum() > 0.5):
                msg = f"Mock {tag} fit {fk} failed"
                raise RuntimeError(msg)
            np.save(wdir_out / f"w_{tag}_fit{fk}.npy", wv)
            shutil.rmtree(vdir, ignore_errors=True)
            print(f"[v2 mock] {tag} fit {fk}: kinchi2={mv.kinchi2:.1f} in {time.time() - ts:.1f}s", flush=True)
        cov_path.unlink(missing_ok=True)
    shutil.rmtree(work_root, ignore_errors=True)


def stage_score(n_mocks: int) -> None:
    import eta_groups as E
    from score import CUTS, K, d_table, ring_stars, star_lnl

    core_aps = np.load(MOCK_DIR / "core_aps.npy")
    orb_cores = {fk: np.load(MOCK_DIR / f"orb_core_{fk}.npy") for fk in ("0", "30000", "50000")}
    _, members, mag, _, _, _ = E.star_table()
    core_idx = np.concatenate([members[a][mag[members[a]] < CUTS[-1]] for a in core_aps])

    raw_d: dict[str, dict[str, dict[str, list[float]]]] = {
        "18.5_c0": {t: {"30000": [], "50000": []} for t in ("0", "30000", "50000")},
        "19.5_c0": {t: {"30000": [], "50000": []} for t in ("0", "30000", "50000")},
    }
    wdir_out = MOCK_DIR / "weights"
    for truth_mk in ("0", "30000", "50000"):
        for idx in range(n_mocks):
            tag = f"{truth_mk}_{idx:02d}"
            with np.load(MOCK_DIR / f"mock_{tag}.npz") as mz:
                true_v = np.asarray(mz["true"], dtype=np.float64)
                z_raw = np.asarray(mz["z_astrom"], dtype=np.float64)[core_idx]
            v, cov, ap, mg, eta, lnm, e = ring_stars(velocity=true_v)
            v = v + np.einsum("sij,sj->si", np.linalg.cholesky(cov), z_raw)
            hs = []
            for fk in ("0", "30000", "50000"):
                wv = np.load(wdir_out / f"w_{tag}_fit{fk}.npy")
                hc = np.tensordot(wv, orb_cores[fk].astype(np.float64), axes=([0], [0]))
                h_full = np.zeros((1406, K * K), dtype=np.float64)
                h_full[core_aps] = np.maximum(hc, 0.0)
                hs.append(h_full)
            lnl = star_lnl((v, cov, ap, mg, eta, lnm, e), hs)
            for cut_val, ckey in ((18.5, "18.5_c0"), (19.5, "19.5_c0")):
                d_vals = d_table(lnl, mg < cut_val, -0.075, n_boot=2)[0]
                raw_d[ckey][truth_mk]["30000"].append(float(d_vals[1]))
                raw_d[ckey][truth_mk]["50000"].append(float(d_vals[2]))

    ref_v1 = json.loads((W / "dr4std/p1_grid_7set/extracted/r3_10_p1_7set.json").read_text())
    p1_scores_f = P1V2 / "extracted/p1_v2_grid_scores.json"
    p1_scores = json.loads(p1_scores_f.read_text()) if p1_scores_f.exists() else {}
    out: dict[str, Any] = {
        "is_placeholder": False,
        "calibration_label": f"Paired 7-dataset v2 refitted mocks (N={n_mocks}/truth on pack_p1_7set_v2)",
        "n_mocks": n_mocks,
        "cuts": {},
        "paired_diff_vs_v1": {},
    }
    for ckey, lab in (("18.5_c0", "F814W < 18.5 (prior -0.075)"), ("19.5_c0", "F814W < 19.5 (prior -0.075)")):
        mocks_summary: dict[str, Any] = {}
        pdiff: dict[str, Any] = {}
        for mk in ("30000", "50000"):
            a0 = np.array(raw_d[ckey]["0"][mk], dtype=float)
            am = np.array(raw_d[ckey][mk][mk], dtype=float)
            r0 = np.array(ref_v1["cuts"][ckey]["mocks"][mk]["truth_0_vals"][:n_mocks], dtype=float)
            rm = np.array(ref_v1["cuts"][ckey]["mocks"][mk]["truth_m_vals"][:n_mocks], dtype=float)
            mocks_summary[mk] = {
                "truth_0": [round(float(a0.mean()), 2), round(float(a0.std(ddof=1)), 2)],
                "truth_m": [round(float(am.mean()), 2), round(float(am.std(ddof=1)), 2)],
                "truth_0_vals": [round(float(x), 3) for x in a0],
                "truth_m_vals": [round(float(x), 3) for x in am],
            }
            pdiff[mk] = {
                "mean_diff_truth0": round(float(np.mean(a0 - r0)), 3),
                "sd_diff_truth0": round(float(np.std(a0 - r0, ddof=1)), 3),
                "mean_diff_truthm": round(float(np.mean(am - rm)), 3),
                "sd_diff_truthm": round(float(np.std(am - rm, ddof=1)), 3),
            }
        out["cuts"][ckey] = {
            "label": lab,
            "observed_grid1": p1_scores.get(ckey, {}).get("grid1", {}),
            "observed_grid2": p1_scores.get(ckey, {}).get("grid2", {}),
            "mocks": mocks_summary,
        }
        out["paired_diff_vs_v1"][ckey] = pdiff
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(f"[v2 mock score] Wrote {OUT_JSON}", flush=True)
    print("Paired v2 minus v1 mock shifts:", json.dumps(out["paired_diff_vs_v1"], indent=2), flush=True)


def main() -> None:
    cmd = sys.argv[1]
    cores = 16
    if "--cores" in sys.argv:
        cores = int(sys.argv[sys.argv.index("--cores") + 1])
    n_mocks = 10
    if "--n-mocks" in sys.argv:
        n_mocks = int(sys.argv[sys.argv.index("--n-mocks") + 1])
    _setup_imports(cores)
    if cmd == "prep":
        stage_prep()
    elif cmd == "solve":
        stage_solve(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), cores=cores)
    elif cmd == "score":
        stage_score(n_mocks)
    else:
        msg = f"Unknown command: {cmd}"
        raise SystemExit(msg)


if __name__ == "__main__":
    main()
