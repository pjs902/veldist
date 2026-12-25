"""Validation runs for fast_star_lik (doc 10): grid rows, point-mass sanity, sensitivity.  ~2 min on 6 local cores."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from fast_star_lik import ROBUST, V_CUT, fast_star_m2lnl, load_inputs, stars_table

HERE = Path(__file__).resolve().parent
BUNDLE = HERE.parents[1] / "paper1_grid_v3" / "data" / "grid_v4_exact_master_bundle.json"
M_SCAN = np.concatenate([[100.0], np.geomspace(5e3, 1e5, 17)])
BG = {  # best no-IMBH (M_BH = 100) Grid v4 model of each family: dark profile held, M_BH scanned
    "cored": {"mscale_sbh": 2.6, "rscale_sbh": 1.8, "ml": 2.18, "q": 0.42, "p": 0.99, "family": "cored"},
    "compact": {"mscale_sbh": 6.5, "rscale_sbh": 1.0, "ml": 2.15, "q": 0.42, "p": 0.99, "family": "compact"},
}
POINT = {"ml": 0.0, "mscale_sbh": 0.0, "rscale_sbh": 1.0, "q": 0.42, "p": 0.99, "family": None}
HB26_CENTRE = (0.05, 0.44)
_MGES = load_inputs()[1]


def _eval(job: tuple) -> dict:
    row, labels, vlos, cfg = job
    r = fast_star_m2lnl(row, mges=_MGES, stars=stars_table(labels, vlos), **cfg)
    return {"m_bh": row["m_bh"], **r["terms"], "per_star": r["per_star_at_prior_mean"]}


def summary(ms: np.ndarray, y: np.ndarray) -> dict:
    """Best M and the posterior under p(M) ~ 1/M on the scanned range (HB26 prior), from -2 ln L interpolated in ln M."""
    lm = np.log(ms[1:])
    fine = np.linspace(lm[0], lm[-1], 600)
    yy = np.interp(fine, lm, y[1:])
    w = np.exp(-0.5 * (yy - yy.min()))
    c = np.cumsum(w) / w.sum()
    q = {f"q{int(p * 1000):03d}": float(np.exp(np.interp(p, c, fine))) for p in (0.01, 0.16, 0.5, 0.84)}
    return {"m_best": float(np.exp(fine[np.argmin(yy)])), **q, "delta_vs_m100": float(y[0] - y[1:].min())}


VARIANTS = {
    "default": (ROBUST, "muse", {}),
    "centre_0p25": (ROBUST, "muse", {"centre_sigma": 0.25}),
    "centre_1p0": (ROBUST, "muse", {"centre_sigma": 1.0}),
    "centre_flat2": (ROBUST, "muse", {"centre_sigma": None}),
    "centre_fixed_avdm": (ROBUST, "muse", {"centre_sigma": 0.0}),
    "centre_hb26_fixed": (ROBUST, "muse", {"centre": HB26_CENTRE, "centre_sigma": 0.0}),
    "tracer_cusp1p5": (ROBUST, "muse", {"tracer": "cusp", "gamma": 1.5}),
    "tracer_cusp1p75": (ROBUST, "muse", {"tracer": "cusp", "gamma": 1.75}),
    "tracer_gauss": (ROBUST, "muse", {"tracer": "gauss"}),
    "vz_2d_only": (ROBUST, "muse", {"vz": "2d"}),
    "vlos_goold_nirspec": (ROBUST, "goold", {}),
    "all7": (tuple("ABCDEFG"), "muse", {}),
    **{f"drop_{s}": (tuple(x for x in ROBUST if x != s), "muse", {}) for s in ROBUST},
}
CUSP = {"tracer": "cusp", "gamma": 1.5}
REC = {  # recommended configuration (df="uniform", selection on, cusp tracer around the IMBH) and its sensitivity
    "rec": (ROBUST, "muse", CUSP),
    "rec_centre_0p25": (ROBUST, "muse", {**CUSP, "centre_sigma": 0.25}),
    "rec_centre_1p0": (ROBUST, "muse", {**CUSP, "centre_sigma": 1.0}),
    "rec_centre_flat2": (ROBUST, "muse", {**CUSP, "centre_sigma": None}),
    "rec_centre_hb26_fixed": (ROBUST, "muse", {**CUSP, "centre": HB26_CENTRE, "centre_sigma": 0.0}),
    "rec_vlos_goold_nirspec": (ROBUST, "goold", CUSP),
    "rec_all7": (tuple("ABCDEFG"), "muse", CUSP),
    **{f"rec_drop_{s}": (tuple(x for x in ROBUST if x != s), "muse", CUSP) for s in ROBUST},
}
VARIANTS.update(REC)


def jobs() -> list[tuple[str, tuple]]:
    out = []
    for df in (None, "uniform"):
        out += scan_jobs(df)
    models = json.loads(BUNDLE.read_text())["models"]
    best = {}
    for m in models:
        k = (m["family"], m["spec"]["m_bh"])
        if k not in best or m["total_m2lnL_ext"] < best[k]["total_m2lnL_ext"]:
            best[k] = m
    for (fam, mbh), m in sorted(best.items()):
        row = {**m["spec"], "family": fam}
        for df in (None, "uniform"):
            out.append((f"grid/{df}/{fam}/{int(mbh)}/{m['id']}", (row, ROBUST, "muse", {"v_cut": V_CUT, "df": df})))
    return out


def scan_jobs(df: str | None) -> list[tuple[str, tuple]]:
    out = []
    for fam, bg in BG.items():
        for name, (labels, vlos, cfg) in VARIANTS.items():
            if name.startswith("rec") and df is None:
                continue
            if fam == "compact" and name not in (
                "default",
                "tracer_cusp1p5",
                "centre_flat2",
                "rec",
                "rec_centre_flat2",
            ):
                continue
            c = {**cfg, "v_cut": V_CUT, "df": df}
            out += [(f"scan/{df}/{fam}/{name}", ({**bg, "m_bh": m}, labels, vlos, c)) for m in M_SCAN]
    for name, cfg in {
        "hb26_centre_fixed": {"centre": HB26_CENTRE, "centre_sigma": 0.0},
        "centre_flat2": {"centre": HB26_CENTRE, "centre_sigma": None},
    }.items():
        base = {"tracer": "cusp", "gamma": 1.5, "r_tidal": None, "v_cut": V_CUT, "df": df, **cfg}
        out += [(f"point/{df}/{name}", ({**POINT, "m_bh": m}, ROBUST, "muse", base)) for m in M_SCAN]
    return out


def main() -> None:
    js = jobs()
    with ProcessPoolExecutor(6) as ex:
        res = list(ex.map(_eval, [j for _, j in js], chunksize=4))
    out: dict = {}
    for (key, _), r in zip(js, res, strict=True):
        out.setdefault(key, []).append(r)
    summ = {}
    for key, rows in out.items():
        if key.startswith("grid/"):
            continue
        ms = np.array([r["m_bh"] for r in rows])
        summ[key] = {
            t: summary(ms, np.array([r[t] for r in rows])) for t in ("joint", "joint_sel", "bound", "bound_sel")
        }
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "validation.json").write_text(json.dumps({"runs": out, "summary": summ}, indent=1) + "\n")
    for k, v in summ.items():
        print(
            k,
            {
                t: {a: round(b, 1) if a == "delta_vs_m100" else round(b) for a, b in s.items()}
                for t, s in v.items()
                if "joint" in t
            },
        )


if __name__ == "__main__":
    main()
