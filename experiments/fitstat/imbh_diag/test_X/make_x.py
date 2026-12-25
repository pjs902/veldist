#!/usr/bin/env python3
"""IMBH diagnosis Test X (axisymmetry): configs for the Test 2 models at near-axisymmetric geometry.

Same MGE files (decoupled_sbh/input/mge_sbh_fin{0,1}.ecsv), q, ml, seed, orbit grid and solver as Test 2; only
p-stars, u-stars change to P_AX, U_AX. DYNAMITE needs max(q/q'_obs, p) < u <= 1 strictly and snaps u to p when
np.isclose(u, p), so p = u = 0.9999 is rejected; (0.9999, 0.99995) is the closest valid choice.
Configs (each its own output dir; input dir = symlinks to decoupled_sbh/input, so nothing there is written):
  config_fin1.yaml  M_BH 100, 15000  (extended inner dark mass)     } axisymmetric, T = 200
  config_fin0.yaml  M_BH 15000, 30000 (inner dark mass -> point)     }
  config_fin1_t400.yaml / config_fin0_t400.yaml: optional, Test 2 triaxial geometry, M_BH 100 / 15000,
  orbital_periods 400, sampling 100000 (as CLAUDE.md control 2).
rows.json holds the per-config M_BH list and geometry for x_driver.py. Also prints viewing angles and the
deprojected intrinsic q_j, p_j of every MGE Gaussian for both geometries (checks that q is unchanged).
Run on a node (foreground, < 1 min): python make_x.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import yaml

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
DEC = W / "dr4std/imbh_diag/decoupled_sbh"
HERE = Path(__file__).resolve().parent
P_AX, U_AX = 0.9999, 0.99995
CORES = {"total_cores": 38, "orblib_workers": 38, "ncpus": 4, "ncpus_weights": 2}  # as Test 2, per process
RUNS = {  # config tag: (source f_in tag, M_BH list, geometry, T400?)
    "1": ("1", [100.0, 15000.0], "axisym", False),
    "0": ("0", [15000.0, 30000.0], "axisym", False),
    "1_t400": ("1", [100.0], "base", True),
    "0_t400": ("0", [15000.0], "base", True),
}


def main() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    base = json.loads((DEC / "base_and_masses.json").read_text())["base"]
    geo = {"base": (float(base["p-stars"]), float(base["u-stars"])), "axisym": (P_AX, U_AX)}
    inp = HERE / "input"
    inp.mkdir(exist_ok=True)
    for f in (DEC / "input").iterdir():
        if not (inp / f.name).exists():
            (inp / f.name).symlink_to(f.resolve())
    sys.path[:0] = [str(W / "dynamite-prod"), str(W / "dynamite_analysis-prod")]
    import dynamite as dyn  # noqa: PLC0415

    rows = {}
    for tag, (src, mbh, g, t400) in RUNS.items():
        cfg = yaml.safe_load((DEC / f"config_fin{src}.yaml").read_text())
        cfg["io_settings"]["input_directory"] = str(inp) + "/"
        cfg["io_settings"]["output_directory"] = str(HERE / f"out_fin{tag}") + "/"
        sp = cfg["system_components"]["stars"]["parameters"]
        sp["p"]["par_generator_settings"]["hi"] = 0.99999  # bounds only; rows are set explicitly
        sp["u"]["par_generator_settings"]["hi"] = 0.999999
        if t400:
            cfg["orblib_settings"]["orbital_periods"] = 400
            cfg["orblib_settings"]["sampling"] = 100000
        cfg["multiprocessing_settings"].update(CORES)
        assert cfg["multiprocessing_settings"]["qgrid_light_only"] is False
        assert cfg["parameter_space_settings"]["reuse_orblib_across_ml"] is False
        cp = HERE / f"config_fin{tag}.yaml"
        cp.write_text(yaml.safe_dump(cfg, sort_keys=False))
        p, u = geo[g]
        rows[tag] = {"config": cp.name, "m-bh": mbh, "p-stars": p, "u-stars": u, "geometry": g, "t400": t400}

    c = dyn.config_reader.Configuration(str(HERE / "config_fin1.yaml"), reset_logging=False, reset_existing_output=False)
    st = c.system.get_component_from_class(dyn.physical_system.TriaxialVisibleComponent)
    mg = st.mge_pot.data
    q = float(base["q-stars"])
    chk = {}
    for g, (p, u) in geo.items():
        assert st.validate_parset({"p": p, "q": q, "u": u}), (g, p, u)
        th, psi, phi = st.triax_pqu2tpp(p, q, u)
        pj, qj, _ = st.triax_tpp2pqu(th, phi, psi, np.asarray(mg["q"]), np.asarray(mg["PA_twist"]))
        chk[g] = {"p": p, "u": u, "q": q, "theta": th, "psi": psi, "phi": phi,
                  "triaxiality_T": (1 - p * p) / (1 - q * q), "q_j": np.round(qj, 5).tolist(), "p_j": np.round(pj, 6).tolist()}
        print(f"{g:7s} p={p:.6f} u={u:.6f} q={q:.5f}: theta={th:.3f} psi={psi:.3f} phi={phi:.3f} T={chk[g]['triaxiality_T']:.2e}")
        print(f"        q_j={chk[g]['q_j']}")
    assert abs(min(chk["axisym"]["q_j"]) - q) < 1e-4 and abs(min(chk["base"]["q_j"]) - q) < 1e-4
    (HERE / "rows.json").write_text(json.dumps({"rows": rows, "geometry_check": chk}, indent=1))
    print("wrote", HERE / "rows.json", "and configs", [r["config"] for r in rows.values()])


if __name__ == "__main__":
    main()
