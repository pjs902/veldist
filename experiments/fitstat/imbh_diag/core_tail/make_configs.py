#!/usr/bin/env python3
"""core_tail: DYNAMITE configs for the 8 test models (M_BH 100, 1.5e4, 3e4, 4.5e4 x dark profile CMC / cored).

Base = decoupled_sbh/config_fin1.yaml (Test 2: Grid v3 best kinematics-only model orblib_026_006, q, p, u, ml baked,
sBH = CMC-5e3 at mscale 6.52 / rscale 1.45 in mge_sbh_fin1.ecsv, rows use mscale = rscale = 1). Changes only:
  - input_directory = <pack> (production pack minus the 7 core HST apertures + hst_core set), output dir here;
  - new kinematic set hst_core (ProperMotions, appended LAST so the other sets keep their indices);
  - sbh mge_pot: CMC -> mge_sbh_fin1.ecsv (Test 2 file); cored -> mge_dark_plummer92.ecsv, the doc-09 Plummer
    (a = 92", mge_plummer_a92_unit1e5.ecsv) scaled to the CMC base's enclosed dark mass at 100" (1.239e5 Msun);
  - qgrid_light_only: true (no intrinsic moments needed), 38 cores per process (as Test 2).
Usage (node): python make_configs.py --pack work_avdm10/pack [--tag ""]   (seconds)
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml
from astropy.table import Table

HERE = Path(__file__).resolve().parent
W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
T2 = W / "dr4std/imbh_diag/decoupled_sbh"
sys.path.insert(0, str(T2))
from make_variants import mge_mass_within  # noqa: E402

CORE_SET = {
    "weight": 1.0,
    "type": "ProperMotions",
    "datafile": "hst_core_pm_2dhist.npz",
    "aperturefile": "hst_core_aperture.dat",
    "binfile": "hst_core_bins.dat",
}
R_MATCH = 100.0  # arcsec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", type=Path, default=HERE / "work_avdm10/pack")
    ap.add_argument("--tag", default="", help="suffix for config/output names (e.g. _smoke)")
    a = ap.parse_args()
    pack = a.pack.resolve()
    cfg0 = yaml.safe_load((T2 / "config_fin1.yaml").read_text())
    d_pc = float(cfg0["system_attributes"]["distMPc"]) * 1e6
    base = json.loads((T2 / "base_and_masses.json").read_text())
    i100 = base["r_arcsec"].index(R_MATCH)
    m_target = base["M_inner_base"][i100] + base["M_outer_base"][i100]
    shutil.copy2(T2 / "input/mge_sbh_fin1.ecsv", pack / "mge_sbh_fin1.ecsv")
    pl = Table.read(HERE / "mge_plummer_a92_unit1e5.ecsv")
    unit = float(
        mge_mass_within(np.array([R_MATCH]), *(np.asarray(pl[k], float) for k in ("I", "sigma", "q")), d_pc)[0]
    )
    pl["I"] = pl["I"] * (m_target / unit)
    pl.meta["comments"] = [
        f"doc-09 Plummer a=92 arcsec (mge_plummer_a92_unit1e5.ecsv) x {m_target / unit:.4f}: "
        f'M(<{R_MATCH:g}") = {m_target:.1f} Msun = CMC base (Test 2 fin1). Use mscale = rscale = 1.'
    ]
    pl.write(pack / "mge_dark_plummer92.ecsv", overwrite=True)
    sb = Table.read(pack / "mge_sbh_fin1.ecsv")
    r = np.array([2.0, 5.0, 10.0, 30.0, 100.0, 300.0, 1e5])
    rep = {
        "M_match_100": m_target,
        "scale": m_target / unit,
        "r": r.tolist(),
        "cmc": mge_mass_within(r, *(np.asarray(sb[k], float) for k in ("I", "sigma", "q")), d_pc).tolist(),
        "cored": mge_mass_within(r, *(np.asarray(pl[k], float) for k in ("I", "sigma", "q")), d_pc).tolist(),
    }
    for prof, mge in (("cmc", "mge_sbh_fin1.ecsv"), ("cored", "mge_dark_plummer92.ecsv")):
        c = copy.deepcopy(cfg0)
        c["system_components"]["sbh"]["mge_pot"] = mge
        kin = c["system_components"]["stars"]["kinematics"]
        assert "hst_core" not in kin
        kin["hst_core"] = dict(CORE_SET)
        c["io_settings"]["input_directory"] = str(pack) + "/"
        c["io_settings"]["output_directory"] = str(HERE / f"out_{prof}{a.tag}") + "/"
        c["multiprocessing_settings"]["qgrid_light_only"] = True
        (HERE / f"config_{prof}{a.tag}.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
    (HERE / f"mge_masses{a.tag}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
