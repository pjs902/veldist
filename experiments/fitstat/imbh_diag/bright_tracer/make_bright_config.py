#!/usr/bin/env python3
"""Doc 21, task 3: decouple tracer and potential in DYNAMITE (dynamite-prod) and verify it.

DYNAMITE's TriaxialVisibleComponent already reads two MGEs: mge_pot (potential, x ml; parameters_pot.in, the only file
the orbit integrator reads) and mge_lum (tracer: projected aperture masses mass_aper.ecsv, intrinsic masses
mass_qgrid/mass_radmass.ecsv, all normalised to the MGE total).  Grid v3 uses mge.ecsv for both.  The bright-tracer
configuration changes only stars.mge_lum -> mge_bright18.5.ecsv; mge_pot stays mge.ecsv, so orbits and potential are
unchanged by construction and existing orbit libraries stay valid.

This script builds input_cut18.5_btr/ (symlinks to the cut18.5 pack + the bright MGE) and verifies, for the two models
of doc 20's best pair, with DYNAMITE's own code:
  - parameters_pot.in byte-identical between the base (mge_lum = mge.ecsv) and bright configurations;
  - parameters_lum.in = the bright MGE;
  - enclosed potential mass identical (ml x mge_pot + scaled sBH + BH);
  - intrinsic tracer masses (mass_radmass) and aperture masses (mass_aper) differ as intended: ratio bright/base.
Writes verify/verify.json and verify/btr/NGC5139_output/mass_aper.ecsv (reused by resolve_bright.py).
Usage (node): run_bright_tracer.sh prep   (one process, ncpus 12 for the aperture-mass integrals, < 10 GB)
"""
from __future__ import annotations

import filecmp
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml
from astropy.table import Table

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
HERE = W / "dr4std/imbh_diag/bright_tracer"
T3D = W / "dr4std/imbh_diag/t3_pack_nomember"
G3_CFG = W / "dr4std/grid_v3/config_draft.yaml"
PACK = T3D / "cut18.5/pack"
CUT = os.environ.get("BTR_CUT", "18.5")
BRIGHT = f"mge_bright{CUT}.ecsv"
INPUT = HERE / f"input_cut18.5_btr{'' if CUT == '18.5' else CUT}"
MODELS = ("orblib_027_009", "orblib_022_002")  # best no-IMBH / IMBH of the cut18.5 re-solve


def make_input() -> Path:
    INPUT.mkdir(parents=True, exist_ok=True)
    for f in sorted(PACK.iterdir()):
        if not (INPUT / f.name).exists():
            os.symlink(f.resolve(), INPUT / f.name)
    shutil.copy2(HERE / "mge" / BRIGHT, INPUT / BRIGHT)
    return INPUT


def config(tag: str, mge_lum: str, inp: Path) -> Path:
    c = yaml.safe_load(G3_CFG.read_text())
    c["io_settings"]["input_directory"] = str(inp) + "/"
    out = HERE / "verify" / tag / "NGC5139_output"
    c["io_settings"]["output_directory"] = str(out) + "/"
    c["system_components"]["stars"]["mge_lum"] = mge_lum
    assert c["system_components"]["stars"]["mge_pot"] == "mge.ecsv"
    c["multiprocessing_settings"]["ncpus"] = 12
    c["multiprocessing_settings"]["ncpus_weights"] = 1
    shutil.rmtree(out.parent, ignore_errors=True)
    (out / "models").mkdir(parents=True)
    snap = Table.read(T3D / "grid_v3_selected_rows.ecsv")
    rows = [i for i in range(len(snap)) if str(snap["directory"][i]).split("/")[0] in MODELS]
    t = snap[rows]
    t.remove_column("grid_v3_row")
    t["weights_done"] = t["all_done"] = False
    t.write(out / "all_models.ecsv", format="ascii.ecsv", overwrite=True)
    p = out.parent / "config.yaml"
    p.write_text(yaml.safe_dump(c, sort_keys=False))
    return p


def m_pot(stars, sbh, row, r_arcsec, d_pc):
    """Sphericalised enclosed potential mass [Msun] from DYNAMITE's own component objects."""
    from scipy.special import erf

    def mw(data, scale):
        a2pc = d_pc / 206264.806
        L = 2 * np.pi * data["I"] * data["q"] * (data["sigma"] * a2pc) ** 2 * scale
        s = data["sigma"] * np.sqrt(data["q"])
        x = r_arcsec[:, None] / np.asarray(s)[None, :]
        return (np.asarray(L)[None, :] * (erf(x / np.sqrt(2)) - np.sqrt(2 / np.pi) * x * np.exp(-0.5 * x**2))).sum(1)

    return mw(stars.mge_pot.data, float(row["ml"])) + mw(sbh.scaled_mge(row).data, 1.0) + float(row["m-bh"])


def main() -> None:
    for p in (str(W / "dynamite_analysis-prod"), str(W / "dynamite-prod")):
        sys.path.insert(0, p)
    import dynamite as dyn

    make_input()
    res = {"bright_mge": BRIGHT, "input": str(INPUT)}
    cfgs = {"base": config("base", "mge.ecsv", PACK), "btr": config("btr", BRIGHT, INPUT)}
    rr = np.array([1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 3000.0])
    # One Configuration at a time: a second Configuration(reset_logging=True) replaces the loggers the first one's
    # parameter space holds, and its get_model_from_row (deepcopy) then fails with "logger cannot be pickled".
    per, files, pot_data, lum_data, ma, kin_sets = {}, {}, {}, {}, {}, []
    for k, p in cfgs.items():
        c = dyn.config_reader.Configuration(str(p), reset_logging=True, user_logfile=str(p.parent / "dynamite"),
                                            reset_existing_output=False)
        stars = c.system.get_unique_triaxial_visible_component()
        pot_data[k] = {c_: np.asarray(stars.mge_pot.data[c_], float) for c_ in ("I", "sigma", "q")}
        lum_data[k] = {c_: np.asarray(stars.mge_lum.data[c_], float) for c_ in ("I", "sigma", "q")}
        ma[k] = np.asarray(stars.mass_aper, float)
        if k == "btr":
            kin_sets = [(getattr(kd, "name", str(j)), int(max(kd.dp_args["idx_bin_to_pix"]) + 1))
                        for j, kd in enumerate(stars.kinematic_data)]
        d_pc = c.system.distMPc * 1e6
        for i in range(len(c.all_models.table)):
            rec = per.setdefault(i, {})
            model = c.all_models.get_model_from_row(i)
            infil = Path(model.directory_noml) / "infil"
            infil.mkdir(parents=True, exist_ok=True)
            orb = dyn.orblib.LegacyOrbitLibrary(config=c, mod_dir=model.directory_noml, parset=model.parset)
            try:
                orb.create_fortran_input_orblib(str(infil) + "/")
                files[(i, k)] = infil
            except Exception as exc:  # noqa: BLE001  # fall back to the MGE-array checks below, but say so
                rec[f"fortran_input_error_{k}"] = repr(exc)
            (Path(model.directory_noml) / "datfil").mkdir(exist_ok=True)
            radmass, qgrid = stars.mge_lum.get_intrinsic_masses(model, use_cache=False, parallel=False)
            rec[f"radmass_{k}"] = np.asarray(radmass).tolist()
            rec[f"qgrid_finite_{k}"] = bool(np.all(np.isfinite(qgrid)))
            rec[f"m_pot_{k}"] = m_pot(stars, c.system.get_sbh_component(), c.all_models.table[i], rr, d_pc).tolist()
            rec["directory"] = str(c.all_models.table["directory"][i])
        del c, stars
    res["models"] = {}
    for i, rec in per.items():
        if (i, "base") in files and (i, "btr") in files:
            fb, ft = files[(i, "base")], files[(i, "btr")]
            rec["parameters_pot_identical"] = filecmp.cmp(fb / "parameters_pot.in", ft / "parameters_pot.in", shallow=False)
            rec["parameters_lum_identical"] = filecmp.cmp(fb / "parameters_lum.in", ft / "parameters_lum.in", shallow=False)
            lum = np.loadtxt(ft / "parameters_lum.in", skiprows=1, max_rows=len(lum_data["btr"]["sigma"]))
            rec["parameters_lum_equals_bright_mge"] = bool(np.allclose(lum[:, 1], lum_data["btr"]["sigma"], atol=1e-4))
        else:  # no Fortran inputs: compare the MGE tables DYNAMITE would write
            rec["parameters_pot_identical"] = all(np.array_equal(pot_data["base"][c_], pot_data["btr"][c_]) for c_ in pot_data["base"])
            rec["parameters_lum_identical"] = len(lum_data["base"]["I"]) == len(lum_data["btr"]["I"]) and all(
                np.array_equal(lum_data["base"][c_], lum_data["btr"][c_]) for c_ in lum_data["base"])
        rec["m_pot_max_rel_diff"] = float(np.max(np.abs(np.array(rec["m_pot_btr"]) / np.array(rec["m_pot_base"]) - 1)))
        cb, cr = np.cumsum(rec["radmass_base"]), np.cumsum(rec["radmass_btr"])
        rec["cum_tracer_ratio_btr_over_base"] = (cr / np.maximum(cb, 1e-30)).tolist()
        assert rec["parameters_pot_identical"], "potential changed"
        assert not rec["parameters_lum_identical"], "tracer unchanged"
        assert rec["m_pot_max_rel_diff"] < 1e-12
        res["models"][rec["directory"]] = rec
        print(rec["directory"], "pot identical:", rec["parameters_pot_identical"], "lum differs:",
              not rec["parameters_lum_identical"], flush=True)
    ratio = ma["btr"] / ma["base"]
    res["mass_aper"] = {"n": int(len(ratio)), "sum_base": float(ma["base"].sum()), "sum_btr": float(ma["btr"].sum()),
                        "ratio_quantiles_1_16_50_84_99": np.percentile(ratio, [1, 16, 50, 84, 99]).tolist(), "per_set": {}}
    off = 0
    for name, nb in kin_sets:
        r = ratio[off: off + nb]
        res["mass_aper"]["per_set"][name] = {"n": nb, "ratio_min_median_max": [float(r.min()), float(np.median(r)), float(r.max())]}
        off += nb
    res["radii_arcsec_for_m_pot"] = rr.tolist()
    (HERE / "verify" / "verify.json").write_text(json.dumps(res, indent=1, default=float))
    src = HERE / "verify/btr/NGC5139_output/mass_aper.ecsv"
    assert src.exists(), "bright mass_aper.ecsv not written"
    print("=== PREP/VERIFY COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
