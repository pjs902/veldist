#!/usr/bin/env python3
"""Paper 1 Grid v5: write one DYNAMITE config + input dir per (dark family, data pack, geometry).

Base = the Grid v3 node config ($W/dr4std/grid_v3/config_draft.yaml, read only). Changes, and nothing else:
  - sbh.mge_pot -> the family template (unit MGE; DYNAMITE scales mass by mscale and sigma by rscale);
  - mscale/rscale ranges per family; p upper edge 0.999 -> 0.9995 and u upper edge 0.9999 -> 0.99995;
  - geometry "axisym": p = 0.9999, u = 0.99995 fixed (Test X values; q, ml, M_BH, dark params free);
  - input_directory = input_<pack>_<family>/ (symlinks to the pack + the family MGE), output = out_<family>_<pack>_<geom>/;
  - pack "tail": the core_tail pack (doc 11) adds the hst_core ProperMotions set (appended last, as core_tail);
  - total_cores / orblib_workers / ncpus_weights from --cores (Grid v3 used 152 / 152 / 5).
Everything else (dprkn8, nE/nI2/nI3 30/25/20, 200 periods, seed 4242, mf_wseqp, pearson_kl_mrad lambda 0.5,
shell_plus_outer_polar, qgrid_light_only true, reuse_orblib_across_ml false) is inherited unchanged.
Usage (node): ENV_mkl python make_configs.py --family cmc|plummer|pfcusp|pfseq|pfseq46 [--pack prod|quality|tail] [--geom triax|axisym]
"""

from __future__ import annotations

import argparse
import copy
import os
import shutil
from pathlib import Path

import yaml

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
HERE = W / "dr4std/imbh_diag/paper1_grid_v5"
G3_CFG = W / "dr4std/grid_v3/config_draft.yaml"
PACKS = {
    "prod": W / "dr4std/pack_v2_gg_floor",
    "quality": W / "dr4std/imbh_diag/t3_pack_nomember/quality/pack",
    "tail": W / "dr4std/imbh_diag/core_tail/work_avdm10/pack",
}
# family: (MGE file, source dir, log10 mscale range, log10 rscale range)
FAMILIES = {
    "cmc": ("mge_sbh_cmc5e3.ecsv", W / "dr4std/pack_v2_gg_floor", (-0.3, 1.0), (-0.3, 0.5)),  # Grid v3, 4.68e4 x ms
    "plummer": ("mge_plummer_a92_unit1e5.ecsv", HERE / "dark_mge", (-0.3, 0.9), (-0.3, 0.3)),  # 1e5 x ms, a = 92" x rs
    "pfcusp": ("mge_pf_sbh_mbh20000_v5_unit1e5.ecsv", HERE / "dark_mge", (0.0, 0.9), (-0.2, 0.2)),  # 1e5 x ms
    # family C sequence (doc 19): the file is only the M_BH = 20k reference; v5_driver installs family_c/pfseq.py,
    # which rebuilds the NS+sBH shape at each model's M_BH. rscale is a narrow +-12% stretch nuisance.
    "pfseq": ("mge_pfseq_base_ref20k_unit1e5.ecsv", HERE / "family_c", (-0.3, 0.9), (-0.05, 0.05)),  # ref ms ~4.1
    "pfseq46": ("mge_pfseq_fsbh46_ref20k_unit1e5.ecsv", HERE / "family_c", (-0.3, 0.9), (-0.05, 0.05)),  # ref ~1.65
}
CORE_SET = {
    "weight": 1.0,
    "type": "ProperMotions",
    "datafile": "hst_core_pm_2dhist.npz",
    "aperturefile": "hst_core_aperture.dat",
    "binfile": "hst_core_bins.dat",
}
AXISYM_PU = (0.9999, 0.99995)


def make_input_dir(pack: Path, dst: Path, mge_src: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(pack.iterdir()):
        link = dst / f.name
        if not link.exists():
            os.symlink(f, link)
    if not (dst / mge_src.name).exists():
        shutil.copy2(mge_src, dst / mge_src.name)


def build(family: str, pack_key: str, geom: str, cores: int) -> Path:
    mge, src, ms_rng, rs_rng = FAMILIES[family]
    pack = PACKS[pack_key]
    assert pack.is_dir(), f"pack {pack_key} not built yet: {pack}"
    tag = f"{family}_{pack_key}_{geom}"
    c = copy.deepcopy(yaml.safe_load(G3_CFG.read_text()))
    sc = c["system_components"]
    sc["sbh"]["mge_pot"] = mge
    for name, rng in (("mscale", ms_rng), ("rscale", rs_rng)):
        g = sc["sbh"]["parameters"][name]["par_generator_settings"]
        g["lo"], g["hi"] = rng
        sc["sbh"]["parameters"][name]["value"] = 0.5 * (rng[0] + rng[1])
    st = sc["stars"]["parameters"]
    if geom == "axisym":
        for k, v in zip(("p", "u"), AXISYM_PU, strict=True):
            st[k]["fixed"], st[k]["value"] = True, v
    else:
        st["p"]["par_generator_settings"]["hi"] = 0.9995
        st["u"]["par_generator_settings"]["hi"] = 0.99995
    kin = sc["stars"]["kinematics"]
    if (pack / CORE_SET["datafile"]).exists():
        kin["hst_core"] = dict(CORE_SET)
    inp = HERE / f"input_{pack_key}_{family}"
    make_input_dir(pack, inp, src / mge)
    c["io_settings"]["input_directory"] = str(inp) + "/"
    c["io_settings"]["output_directory"] = str(HERE / f"out_{tag}") + "/"
    mp = c["multiprocessing_settings"]
    mp["total_cores"] = mp["orblib_workers"] = cores
    mp["ncpus_weights"] = max(1, min(5, cores // 30))
    assert mp["qgrid_light_only"] is True
    assert c["parameter_space_settings"]["reuse_orblib_across_ml"] is False
    out = HERE / f"config_{tag}.yaml"
    out.write_text(yaml.safe_dump(c, sort_keys=False))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=sorted(FAMILIES), required=True)
    ap.add_argument("--pack", choices=sorted(PACKS), default="prod")
    ap.add_argument("--geom", choices=["triax", "axisym"], default="triax")
    ap.add_argument("--cores", type=int, default=152)
    a = ap.parse_args()
    print(build(a.family, a.pack, a.geom, a.cores))


if __name__ == "__main__":
    main()
