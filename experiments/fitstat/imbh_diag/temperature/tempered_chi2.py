"""Per-shell systematic temperature for the Paper 1 bulk kinematic chi2 (IMBH diagnosis, doc 12).

Tempered likelihood: -2 ln L = sum_s chi2_s / tau_s with tau_s = 1 + s_sys,s^2 / sigma_stat,s^2 (errors inflated
in quadrature per dataset x radial shell). tau_s is measured as the ratio of the systematic to the statistical
variance of the pairwise model difference Delta_ij,s = chi2_i,s - chi2_j,s, because Delta is what a model
comparison uses: under error inflation sigma^2 -> tau sigma^2 a Delta scales as 1/tau, and its total variance
(stat + sys) is tau times the statistical one.

  V_stat,s  sample variance over models of chi2_i,s(mock s0) - chi2_i,s(mock s1)  (Test 4: two noise draws of
            the same truth; equals the pair-averaged Var(Delta_ij,s)). Gaia PM and RVS are not redrawn in the
            mocks, so their V_stat is scaled from HST >300" and MUSE >300" by star count (INFERRED).
  f_data    data selection: quality-only vs production HST pack, same 20 models re-solved (Test 3);
            [s^2(chi2_Q - chi2_P) - V_stat (1 - N_P/N_Q) / 2] / V_stat (second term: nested-sample noise).
  f_mc      orbit-library seed noise sigma_mc = 2.08 per model (doc 04), 2 sigma_mc^2 spread over shells pro rata
            V_stat.
  f_twin    near-twin geometry (d psi ~1-1.4 deg, audit_summary.json): mean D_s^2 / V_stat (per-model jitter,
            assumed independent between models).
  f_geom    triaxial (Test 2) vs axisymmetric (Test X) shift of Delta(point - extended): mean G_s^2 / (2 V_stat).
  f_mock    pipeline bias in IMBH-truth mocks, Delta(truth - no-IMBH model), positive part only (the truth
            should win): [max(0, mean)^2 - V_pair / 2] / V_stat. Lower bound on the bias.

Run: uv run python tempered_chi2.py  (reads shells_extract.json, audit_summary.json, grid_v3_decomp.json;
writes tau_table.json and tempered_results.json next to this file).
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parents[1] / "node_workspace/dr4std/grid_v3/audit_diag"
SHELLS = {
    "hst_pm": ["<10", "10-30", "30-100", "100-300", ">300"],
    "veldist": ["10-30", "30-100", "100-300", ">300"],
    "gaia_pm": [">300"],
    "rvs": [">300"],
}
SIGMA_MC = 2.08
T3, T4 = "t3_pack_nomember/results/", "t4_injection/results/"
TRUTH, NULL = "orblib_025_011_ml02.52", "orblib_026_006_ml02.45"
GEOM_PAIRS = [("fin0_mbh15000", "fin1_mbh100"), ("fin1_mbh15000", "fin1_mbh100")]
COMPONENTS = ["f_data", "f_mc", "f_twin", "f_geom", "f_mock"]
VARIANTS = {  # "full" is the default; the others drop one debatable component each
    "full": COMPONENTS,
    "no_twin": ["f_data", "f_mc", "f_geom", "f_mock"],
    "no_geometry": ["f_data", "f_mc", "f_mock"],
    "no_mock": ["f_data", "f_mc", "f_twin", "f_geom"],  # for the mock closure test (f_mock is fitted on the mocks)
}

Chi2 = dict[str, dict[str, float]]


def tempered_m2lnl(chi2: Chi2, tau: Chi2) -> float:
    """Tempered -2 ln L = sum over datasets and shells of chi2_s / tau_s (missing tau -> 1)."""
    return sum(c / tau.get(ds, {}).get(sh, 1.0) for ds, shs in chi2.items() for sh, c in shs.items())


def tempered_delta(chi2_a: Chi2, chi2_b: Chi2, tau: Chi2) -> float:
    """Tempered Delta(-2 ln L) of model a minus model b."""
    return tempered_m2lnl(chi2_a, tau) - tempered_m2lnl(chi2_b, tau)


def shell_delta(chi2_a: Chi2, chi2_b: Chi2) -> Chi2:
    """Per-shell chi2_a - chi2_b on the SHELLS layout (absent shells count as 0)."""
    return {
        ds: {sh: chi2_a.get(ds, {}).get(sh, 0.0) - chi2_b.get(ds, {}).get(sh, 0.0) for sh in shs}
        for ds, shs in SHELLS.items()
    }


def _var_of_change(src: dict, a: str, b: str, models: list[str], ds: str, sh: str) -> float:
    return statistics.variance(
        [src[a][m]["shells"][ds].get(sh, 0.0) - src[b][m]["shells"][ds].get(sh, 0.0) for m in models]
    )


def _v_stat(ex: dict, models: list[str]) -> Chi2:
    v = {
        ds: {sh: _var_of_change(ex, T4 + "imbh_s0", T4 + "imbh_s1", models, ds, sh) for sh in shs}
        for ds, shs in SHELLS.items()
    }
    n = ex[T3 + "orig"][models[0]]["n_stars"]
    # shortcut: Gaia/RVS are copied, not redrawn, in the mocks; scale by star count until a Gaia/RVS mock exists
    v["gaia_pm"][">300"] = v["hst_pm"][">300"] * n["gaia_pm"][">300"] / n["hst_pm"][">300"]
    v["rvs"][">300"] = v["veldist"][">300"] * n["rvs"][">300"] / n["veldist"][">300"]
    return v


def _f_data(ex: dict, models: list[str], v: Chi2, ds: str, sh: str) -> float:
    n_p = ex[T3 + "orig"][models[0]]["n_stars"][ds][sh]
    n_q = ex[T3 + "quality"][models[0]]["n_stars"][ds][sh]
    vq = _var_of_change(ex, T3 + "quality", T3 + "orig", models, ds, sh)
    return max(0.0, vq - v[ds][sh] * (1.0 - n_p / n_q) / 2.0) / v[ds][sh]


def _f_mock(ex: dict, v: Chi2, ds: str, sh: str) -> float:
    if ds in ("gaia_pm", "rvs"):  # real data in the mocks: no pipeline-bias information
        return 0.0
    d = [shell_delta(ex[T4 + s][TRUTH]["shells"], ex[T4 + s][NULL]["shells"])[ds][sh] for s in ("imbh_s0", "imbh_s1")]
    # the truth should win (Delta <= 0); only a positive mean Delta is bias, and it is a lower bound on it
    mean, v_pair = max(0.0, (d[0] + d[1]) / 2.0), (d[0] - d[1]) ** 2 / 2.0
    return max(0.0, mean**2 - v_pair / 2.0) / v[ds][sh]


def _f_geom(ex: dict, v: Chi2, ds: str, sh: str) -> float:
    g2 = [
        (
            shell_delta(ex["testX"][a]["shells"], ex["testX"][b]["shells"])[ds][sh]
            - shell_delta(ex["test2"][a]["shells"], ex["test2"][b]["shells"])[ds][sh]
        )
        ** 2
        for a, b in GEOM_PAIRS
    ]
    return statistics.fmean(g2) / (2.0 * v[ds][sh])


def calibrate(ex: dict, audit: dict) -> dict:
    """Return {"tau": .., "tau_variants": .., "components": .., "V_stat": .., "models": ..}."""
    models = sorted(set(ex[T4 + "imbh_s0"]) & set(ex[T4 + "imbh_s1"]) & set(ex[T3 + "orig"]) & set(ex[T3 + "quality"]))
    v = _v_stat(ex, models)
    f_mc = 2.0 * SIGMA_MC**2 / sum(x for shs in v.values() for x in shs.values())
    twins = [t for t in audit["deliverable_1_decomp"]["twin_pairs"] if t["label"].startswith("twin_")]
    comp: dict = {}
    for ds, shs in SHELLS.items():
        for sh in shs:
            d2 = statistics.fmean(t["by_ds_shells_d_chi2"].get(ds, {}).get(sh, 0.0) ** 2 for t in twins)
            comp.setdefault(ds, {})[sh] = {
                "f_data": _f_data(ex, models, v, ds, sh),
                "f_mc": f_mc,
                "f_twin": d2 / v[ds][sh],
                "f_geom": _f_geom(ex, v, ds, sh),
                "f_mock": _f_mock(ex, v, ds, sh),
            }

    def tau(keys: list[str]) -> Chi2:
        return {ds: {sh: 1.0 + sum(c[k] for k in keys) for sh, c in shs.items()} for ds, shs in comp.items()}

    return {
        "tau": tau(COMPONENTS),
        "tau_variants": {name: tau(keys) for name, keys in VARIANTS.items()},
        "components": comp,
        "V_stat": v,
        "models": models,
        "twins": [t["label"] for t in twins],
    }


def _pair(chi_a: Chi2, chi_b: Chi2, cal: dict) -> dict:
    out = {name: tempered_delta(chi_a, chi_b, tau) for name, tau in _taus(cal).items()}
    return {**out, "raw_by_shell": shell_delta(chi_a, chi_b)}


def _taus(cal: dict) -> dict[str, Chi2]:
    return {"raw": {}, **cal["tau_variants"]}


def _profile(models: dict[str, dict], cal: dict) -> list[dict]:
    edges = [0, 1e3, 1e4, 2e4, 3e4, 5e4, 1e6]
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        sel = {k: m for k, m in models.items() if lo <= m["m_bh"] < hi}
        if not sel:
            continue
        row: dict = {"m_bh_bin": [lo, hi], "n": len(sel)}
        for name, tau in _taus(cal).items():
            best = min(sel, key=lambda k, tau=tau: tempered_m2lnl(sel[k]["shells"], tau))
            row[name] = [best, tempered_m2lnl(sel[best]["shells"], tau)]
        rows.append(row)
    for key in _taus(cal):  # [best model, -2lnL, Delta to the global minimum]
        lo = min(r[key][1] for r in rows)
        for r in rows:
            r[key].append(r[key][1] - lo)
    return rows


def apply_all(ex: dict, decomp: dict, cal: dict) -> dict:
    """Tempered deltas for Tests 1/2/3/X/L, the Test 4 mocks and an M_BH profile over all per-shell models."""
    sh = {src: {m: r["shells"] for m, r in ex[src].items()} for src in ex}
    out = {
        "test1_real_38.6k_vs_165": _pair(sh[T3 + "orig"][TRUTH], sh[T3 + "orig"][NULL], cal),
        "test3_best_real_20.7k_vs_165": _pair(sh[T3 + "orig"]["orblib_027_004_ml02.49"], sh[T3 + "orig"][NULL], cal),
        "test3_quality_38.6k_vs_165": _pair(sh[T3 + "quality"][TRUTH], sh[T3 + "quality"][NULL], cal),
        "test2_point15k_vs_ext": _pair(sh["test2"]["fin0_mbh15000"], sh["test2"]["fin1_mbh100"], cal),
        "testX_point15k_vs_ext": _pair(sh["testX"]["fin0_mbh15000"], sh["testX"]["fin1_mbh100"], cal),
    }
    for s in ("imbh_s0", "imbh_s1"):
        out[f"test4_mock_{s}_truth_vs_165"] = _pair(sh[T4 + s][TRUTH], sh[T4 + s][NULL], cal)
    for lam in ("off", "0p05", "0p5", "5"):
        a, b = f"lam{lam}__fin0_mbh15000", f"lam{lam}__fin1_mbh100"
        if a in sh["test_L"] and b in sh["test_L"]:
            out[f"testL_lam{lam}_point15k_vs_ext"] = _pair(sh["test_L"][a], sh["test_L"][b], cal)
    pool = {m: {"m_bh": r["m_bh"], "shells": r["shells"]} for m, r in ex[T3 + "orig"].items()}
    for k, m in decomp["models"].items():
        pool.setdefault(
            f"{k}_ml{m['params']['ml']:05.2f}",
            {
                "m_bh": m["params"]["m_bh"],
                "shells": {ds: {s: v["chi2_kin"] for s, v in d["shells"].items()} for ds, d in m["datasets"].items()},
            },
        )
    out["profile_mbh"] = _profile(pool, cal)
    return out


def main() -> None:
    ex = json.loads((HERE / "shells_extract.json").read_text())
    audit = json.loads((AUDIT / "audit_summary.json").read_text())
    decomp = json.loads((AUDIT / "grid_v3_decomp.json").read_text())
    cal = calibrate(ex, audit)
    cal["provenance"] = {
        "shells_extract": "node $W/dr4std/imbh_diag/temperature/extract_shells.py over t3_pack_nomember/results, "
        "t4_injection/results, decoupled_sbh/results.json, test_X/results.json, test_L/results",
        "audit_summary": str(AUDIT / "audit_summary.json"),
        "sigma_mc": "doc 04 (c), 2.08",
        "method": __doc__,
    }
    (HERE / "tau_table.json").write_text(json.dumps(cal, indent=1))
    (HERE / "tempered_results.json").write_text(json.dumps(apply_all(ex, decomp, cal), indent=1))


if __name__ == "__main__":
    main()
