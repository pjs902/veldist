#!/usr/bin/env python3
"""Test 2 (IMBH diagnosis 2026-12-20): build decoupled inner/outer sBH MGE variants + configs.

Base = best Grid v3 kinematics-only model (min kinchi2 in grid_v3/NGC5139_output/all_models.ecsv).
The CMC-5e3 sBH MGE is baked at the base (mscale, rscale): I -> I*ms/rs^2, sigma -> sigma*rs
(exactly StellarBlackHolesMGE.scaled_mge), split into inner (scaled sigma < R_SPLIT) and outer,
and the inner part is multiplied by f_in. Each variant is its own MGE file, used with
mscale = rscale = 1, so its potential equals outer_base + f_in * inner_base exactly.
Verifies that with DYNAMITE (scaled_mge) and with enclosed masses. Writes one config per f_in,
identical to grid_v3/config_draft.yaml except: input/output dirs, sbh mge_pot,
qgrid_light_only false (intrinsic moments for beta(r)), and per-process core budget.
Run on a node: python make_variants.py   (foreground, < 1 min)
"""
from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path

import numpy as np
import yaml
from astropy.table import Table
from scipy.special import erf

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
GV3 = W / "dr4std/grid_v3"
HERE = Path(__file__).resolve().parent
R_SPLIT = 15.0  # arcsec, on the SCALED sigma
F_IN = {"0": 0.0, "0p5": 0.5, "1": 1.0, "2": 2.0}
R_REPORT = [2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 50.0, 100.0, 300.0, 1.0e5]
CORES = {"total_cores": 38, "orblib_workers": 38, "ncpus": 4, "ncpus_weights": 2}  # x4 processes = 152


def mge_mass_within(r, I, sig, q, d_pc):  # noqa: E741
    """Sphericalised 3D M(<r) of an MGE [Msun]; same formula as grid_v3_driver._mge_enclosed_mass."""
    a2pc = d_pc / 206264.806247
    m_tot = 2.0 * np.pi * I * q * (sig * a2pc) ** 2
    s = sig * np.sqrt(q)
    x = np.asarray(r, float)[:, None] / s[None, :]
    frac = erf(x / np.sqrt(2.0)) - np.sqrt(2.0 / np.pi) * x * np.exp(-0.5 * x**2)
    return (m_tot[None, :] * frac).sum(1)


def main() -> None:
    cfg0 = yaml.safe_load((GV3 / "config_draft.yaml").read_text())
    pack = Path(cfg0["io_settings"]["input_directory"])
    d_pc = float(cfg0["system_attributes"]["distMPc"]) * 1e6
    am = Table.read(GV3 / "NGC5139_output/all_models.ecsv")
    ok = np.isfinite(am["kinchi2"]) & np.asarray(am["all_done"], bool)
    ib = int(np.flatnonzero(ok)[np.argmin(np.asarray(am["kinchi2"])[ok])])
    base = {c: (am[ib][c].item() if hasattr(am[ib][c], "item") else am[ib][c]) for c in am.colnames}
    ms, rs = float(base["mscale-sbh"]), float(base["rscale-sbh"])
    print(f"base row {ib}: {base['directory']} kinchi2={base['kinchi2']:.3f} mbh={base['m-bh']:.1f} "
          f"ms={ms:.5f} rs={rs:.5f} q={base['q-stars']:.5f} p={base['p-stars']:.5f} u={base['u-stars']:.5f} ml={base['ml']:.5f}")

    src = Table.read(pack / cfg0["system_components"]["sbh"]["mge_pot"])
    sc = src.copy()
    sc["I"] = sc["I"] * ms / rs**2
    sc["sigma"] = sc["sigma"] * rs
    inner = np.asarray(sc["sigma"]) < R_SPLIT
    print(f"scaled sigmas [arcsec]: {np.round(np.asarray(sc['sigma']), 3).tolist()}; inner = {np.flatnonzero(inner).tolist()}")

    inp = HERE / "input"
    inp.mkdir(exist_ok=True)
    for f in pack.iterdir():
        link = inp / f.name
        if not link.exists():
            link.symlink_to(f)
    r = np.array(R_REPORT)
    m_in = mge_mass_within(r, *(np.asarray(sc[k])[inner] for k in ("I", "sigma", "q")), d_pc)
    m_out = mge_mass_within(r, *(np.asarray(sc[k])[~inner] for k in ("I", "sigma", "q")), d_pc)
    report = {"base_row": ib, "base": base, "r_split": R_SPLIT, "inner_idx": np.flatnonzero(inner).tolist(),
              "r_arcsec": R_REPORT, "M_inner_base": m_in.tolist(), "M_outer_base": m_out.tolist(), "variants": {}}

    sys.path[:0] = [str(W / "dynamite-prod"), str(W / "dynamite_analysis-prod")]
    import dynamite as dyn  # noqa: PLC0415

    for tag, f in F_IN.items():
        t = sc.copy()
        t["I"][inner] = t["I"][inner] * f
        t = t[np.asarray(t["I"]) > 0.0]  # f_in = 0 drops the inner Gaussians
        t.meta["comments"] = [f"Test 2 decoupled sBH: CMC-5e3 MGE scaled at ms={ms!r}, rs={rs!r} (Grid v3 row {ib}),",
                              f"inner (scaled sigma < {R_SPLIT} arcsec) x f_in={f}. Use with mscale=rscale=1."]
        fn = f"mge_sbh_fin{tag}.ecsv"
        t.write(inp / fn, format="ascii.ecsv", overwrite=True)
        m_var = mge_mass_within(r, np.asarray(t["I"]), np.asarray(t["sigma"]), np.asarray(t["q"]), d_pc)
        assert np.allclose(m_var, m_out + f * m_in, rtol=1e-12, atol=1e-9), tag

        cfg = yaml.safe_load((GV3 / "config_draft.yaml").read_text())
        cfg["io_settings"]["input_directory"] = str(inp) + "/"
        cfg["io_settings"]["output_directory"] = str(HERE / f"out_fin{tag}") + "/"
        cfg["system_components"]["sbh"]["mge_pot"] = fn
        cfg["multiprocessing_settings"]["qgrid_light_only"] = False
        cfg["multiprocessing_settings"].update(CORES)
        cpath = HERE / f"config_fin{tag}.yaml"
        cpath.write_text(yaml.safe_dump(cfg, sort_keys=False))

        # DYNAMITE check: load config (no integration) and compare its sBH potential MGE with the intent
        c = dyn.config_reader.Configuration(str(cpath), reset_logging=False, reset_existing_output=False)
        sbh = c.system.get_sbh_component()
        got = sbh.scaled_mge({"mscale-sbh": 1.0, "rscale-sbh": 1.0}).data
        want_I = np.concatenate([np.asarray(sc["I"])[inner] * f, np.asarray(sc["I"])[~inner]])
        keep = want_I > 0
        want_s = np.concatenate([np.asarray(sc["sigma"])[inner], np.asarray(sc["sigma"])[~inner]])
        assert np.allclose(np.asarray(got["I"]), want_I[keep], rtol=1e-12), tag
        assert np.allclose(np.asarray(got["sigma"]), want_s[keep], rtol=1e-12), tag
        if f == 1.0:  # identical to Grid v3's own scaling of the original file at the base parameters
            sbh2 = copy.deepcopy(sbh)
            sbh2.mge_pot.data = Table.read(pack / cfg0["system_components"]["sbh"]["mge_pot"])
            g2 = sbh2.scaled_mge({"mscale-sbh": ms, "rscale-sbh": rs}).data
            assert np.allclose(np.asarray(g2["I"]), np.asarray(got["I"]), rtol=1e-12)
            assert np.allclose(np.asarray(g2["sigma"]), np.asarray(got["sigma"]), rtol=1e-12)
        mp = c.settings.multiprocessing_settings
        assert mp["qgrid_light_only"] is False and c.settings.parameter_space_settings["reuse_orblib_across_ml"] is False
        ws0 = cfg0["weight_solver_settings"]
        assert c.settings.weight_solver_settings == {**c.settings.weight_solver_settings, **ws0}
        assert cfg["orblib_settings"] == cfg0["orblib_settings"]
        report["variants"][tag] = {"f_in": f, "mge": fn, "config": cpath.name, "n_gauss": len(t),
                                   "M_sbh": m_var.tolist(), "M_sbh_total": float(m_var[-1])}
        print(f"f_in={f:3.1f}: {len(t)} Gaussians, M_sBH(<r) = "
              + " ".join(f"{x:.0f}" for x in m_var) + f"  [r = {R_REPORT}]  config OK", flush=True)
    (HERE / "base_and_masses.json").write_text(json.dumps(report, indent=1))
    print("wrote", HERE / "base_and_masses.json")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
