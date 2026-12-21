"""Doc 15: HB26 fast stars with an Eddington f(E) in the total potential.  ~minutes on 6 local cores."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from fast_star_lik import ROBUST, V_CUT, cusp_mge_log_nu, edd_tables, fast_star_m2lnl, radial_tables, stars_table
from run_validation import _MGES, BG, HB26_CENTRE, POINT, summary

HERE = Path(__file__).resolve().parent
M_SCAN = np.concatenate([[100.0], np.geomspace(5e3, 1e5, 25)])
BASE = {"centre": HB26_CENTRE, "centre_sigma": 0.0, "v_cut": V_CUT}
PT = {**BASE, "tracer": "cusp", "r_tidal": None}
CL = {**BASE, "tracer": "cusp_mge"}
VARIANTS = {  # name: (background row, vlos, cfg)
    "point_uniform_g1.5": (POINT, "muse", {**PT, "df": "uniform", "gamma": 1.5}),
    "point_edd_g1.5": (POINT, "muse", {**PT, "df": "eddington", "gamma": 1.5}),
    "point_edd_g1.75": (POINT, "muse", {**PT, "df": "eddington", "gamma": 1.75}),
    "point_edd_g1.5_nirspecE": (POINT, "nirspecE", {**PT, "df": "eddington", "gamma": 1.5}),
    "cored_uniform_cusp1.5": (BG["cored"], "muse", {**BASE, "tracer": "cusp", "gamma": 1.5, "df": "uniform"}),
    "cored_edd_g1.5": (BG["cored"], "muse", {**CL, "df": "eddington", "gamma": 1.5}),
    "cored_edd_g1.75": (BG["cored"], "muse", {**CL, "df": "eddington", "gamma": 1.75}),
    "cored_edd_g1.5_rb0.3": (BG["cored"], "muse", {**CL, "df": "eddington", "gamma": 1.5, "r_break_factor": 0.3}),
    "cored_edd_g0.5": (BG["cored"], "muse", {**CL, "df": "eddington", "gamma": 0.5}),
    "cored_edd_mge": (BG["cored"], "muse", {**BASE, "tracer": "mge", "df": "eddington"}),
    "cored_edd_g1.5_nirspecE": (BG["cored"], "nirspecE", {**CL, "df": "eddington", "gamma": 1.5}),
    "compact_uniform_cusp1.5": (BG["compact"], "muse", {**BASE, "tracer": "cusp", "gamma": 1.5, "df": "uniform"}),
    "compact_edd_g1.5": (BG["compact"], "muse", {**CL, "df": "eddington", "gamma": 1.5}),
    "compact_edd_g1.75": (BG["compact"], "muse", {**CL, "df": "eddington", "gamma": 1.75}),
    "compact_edd_g1.5_nirspecE": (BG["compact"], "nirspecE", {**CL, "df": "eddington", "gamma": 1.5}),
}


def stars(vlos: str) -> dict:
    s = stars_table(ROBUST, "muse")
    if vlos == "nirspecE":  # Goold+26 NIRSpec v_LOS for E only (A-D stay without v_LOS, F keeps MUSE)
        g = stars_table(ROBUST, "goold")
        i = int(np.flatnonzero(s["label"] == "E")[0])
        s["vlos"][i], s["elos"][i] = g["vlos"][i], g["elos"][i]
    return s


def _eval(job: tuple) -> dict:
    row, vlos, cfg = job
    r = fast_star_m2lnl(row, mges=_MGES, stars=stars(vlos), **cfg)
    return {"m_bh": row["m_bh"], **r["terms"]}


def df_diag(row: dict, cfg: dict) -> dict:
    """Negative-f fraction of the Eddington table (clipped to 0) and r_b at the given row."""
    if cfg.get("tracer") == "cusp_mge":
        ln, rb = cusp_mge_log_nu(row, _MGES, cfg["gamma"], cfg.get("r_break_factor", 1.0))
    else:
        from fast_star_lik import tracer_log_density

        ln, rb = tracer_log_density(cfg["tracer"], _MGES["stars"], cfg.get("gamma", 1.5)), None
    et = edd_tables(radial_tables(row, _MGES, ln, cfg.get("r_tidal", 2904.0)), None)
    return {"r_b_arcsec": rb, "neg_frac": et["df"]["neg_frac"], "min_rel": et["df"]["min_rel"]}


def main() -> None:
    js = [(n, ({**row, "m_bh": m}, v, c)) for n, (row, v, c) in VARIANTS.items() for m in M_SCAN]
    with ProcessPoolExecutor(6) as ex:
        res = list(ex.map(_eval, [j for _, j in js], chunksize=2))
    runs: dict = {}
    for (n, _), r in zip(js, res, strict=True):
        runs.setdefault(n, []).append(r)
    summ = {}
    for n, rows in runs.items():
        ms, y = np.array([r["m_bh"] for r in rows]), np.array([r["joint_sel"] for r in rows])
        summ[n] = summary(ms, y)
        row, _, cfg = VARIANTS[n]
        if cfg["df"] == "eddington":
            summ[n]["df_diag_4e4"] = df_diag({**row, "m_bh": 4e4}, cfg)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "eddington.json").write_text(json.dumps({"runs": runs, "summary": summ}, indent=1) + "\n")
    for n, s in summ.items():
        print(n, {k: (round(v) if isinstance(v, float) else v) for k, v in s.items()})


if __name__ == "__main__":
    main()
