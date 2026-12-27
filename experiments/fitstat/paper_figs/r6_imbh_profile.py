"""Paper figure r6: calibrated IMBH mass constraints from bulk kinematics and fast stars.

usage: python r6_imbh_profile.py R3_8_SUMMARY.json R3_10_FINAL.json [OUT_NAME] [P1_GRID_SCORES.json]
Matches specphot-models/scripts/figstyle.py personal styling via figstyle_ocen.py.
Panel (a): central HST binned likelihood contrast D(M_IMBH) for F814W < 18.5 across Grid 1 and Grid 2
           compared strictly against the matched F814W < 18.5 end-to-end refitted mock bands.
Panel (b): joint Delta(-2 ln L) combining calibrated bulk kinematics (F814W < 18.5 and < 19.5) via
           the strictly monotone pooled-variance calibrated Gaussian LLR (with MC propagation of N=10
           mock sampling uncertainty and Grid 1/Grid 2 orbit-library scatter) and the 12 central
           fast-moving stars (A-L) under both the cusp-DF full likelihood and the DF-free boundness
           floor in the exact oblate MGE potential (r_t = 2904"), pairing M = 0 consistently with
           the no-IMBH CMC model.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.special import logsumexp
from scipy.stats import norm, t as student_t

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle_ocen as fs  # noqa: E402

N_MC = 4000
MC_SEED = 20261225


def _load_obs_series(
    r310: dict, grid_scores: dict | None, cut_key: str
) -> tuple[dict[float, float], dict[float, float], dict[float, float]]:
    """Return ({M_BH: D} Grid 1, {M_BH: D} Grid 2, {M_BH: star_err})."""
    if grid_scores is not None and cut_key in grid_scores:
        g1 = {float(k): float(v) for k, v in grid_scores[cut_key].get("grid1", {}).items()}
        g2 = {float(k): float(v) for k, v in grid_scores[cut_key].get("grid2", {}).items()}
        ekey = cut_key.replace("_c0", "_err")
        err = {
            float(k): 0.5 * (float(grid_scores[ekey]["grid1"][k]) + float(grid_scores[ekey]["grid2"][k]))
            for k in grid_scores[cut_key].get("grid1", {})
            if ekey in grid_scores and k in grid_scores[ekey].get("grid1", {})
        }
        return g1, g2, err
    cut = r310["cuts"][cut_key]
    g1 = {float(k): float(v) for k, v in cut["observed_grid1"].items()}
    g2 = {float(k): float(v) for k, v in cut.get("observed_grid2", {}).items()}
    return g1, g2, {}


def _bulk_llr_monotone(
    ms: np.ndarray,
    d_vals: np.ndarray,
    mu0_3: float,
    sd0_3: float,
    mum_3: float,
    sdm_3: float,
    mu0_5: float,
    sd0_5: float,
    mum_5: float,
    sdm_5: float,
) -> np.ndarray:
    """Strictly monotone pooled-variance calibrated Gaussian LLR: (D - mu_mid(M)) / T_D(M).

    Because T_D(M) = 0.5*(sd0^2 + sdm^2) / [2*(mu0 - mum)] is strictly positive and invariant under
    the small-M Fisher scaling (mu ~ f^2, sd ~ f), this LLR:
      1. Eliminates the downward-opening quadratic inversion at D > D_turn when sd_M > sd_0;
      2. Eliminates 0/0 cancellation as M -> 0 while yielding LLR = 0 identically at (M=0, D=0);
      3. Agrees with the unequal-variance LLR to <= 0.03 across M <= 3e4 Msun.
    """
    out = np.zeros_like(ms, dtype=np.float64)
    dmu_3 = max(mu0_3 - mum_3, 1.0)
    dmu_5 = max(mu0_5 - mum_5, 1.0)
    td_3 = 0.5 * (sd0_3**2 + sdm_3**2) / (2.0 * dmu_3)
    td_5 = 0.5 * (sd0_5**2 + sdm_5**2) / (2.0 * dmu_5)
    mid_3 = 0.5 * (mu0_3 + mum_3)
    for i, m in enumerate(ms):
        if m <= 0.0:
            out[i] = 0.0
            continue
        if m <= 3e4:
            f = m / 3e4
            mu_mid = (f * f) * mid_3
            td = td_3
        else:
            t = np.clip((m - 3e4) / 2e4, 0.0, 1.0)
            s = t * t * (3.0 - 2.0 * t)
            mu0 = (1.0 - s) * mu0_3 + s * mu0_5
            mum = (1.0 - s) * mum_3 + s * mum_5
            sd0 = max((1.0 - s) * sd0_3 + s * sd0_5, 1e-3)
            sdm = max((1.0 - s) * sdm_3 + s * sdm_5, 1e-3)
            mu_mid = 0.5 * (mu0 + mum)
            td = max(0.5 * (sd0**2 + sdm**2) / (2.0 * max(mu0 - mum, 1.0)), min(td_3, td_5))
        diff = d_vals[i] - mu_mid
        td_hi = max(td, td_3)
        w_pos = 1.0 / (1.0 + np.exp(-np.clip(diff / 3.0, -30.0, 30.0)))
        out[i] = diff / (w_pos * td + (1.0 - w_pos) * td_hi)
    return out


def _interval_from_curve(xx: np.ndarray, yy: np.ndarray, level: float) -> tuple[float, float]:
    """Return (lo, hi) mass interval where curve yy <= level."""
    inside = np.flatnonzero(yy <= level)
    if len(inside) == 0:
        return float("nan"), float("nan")
    i0, i1 = int(inside[0]), int(inside[-1])
    if i0 == 0:
        lo = float(xx[0])
    else:
        lo = float(np.interp(level, [yy[i0], yy[i0 - 1]], [xx[i0], xx[i0 - 1]]))
    if i1 == len(xx) - 1:
        hi = float(xx[-1])
    else:
        hi = float(np.interp(level, [yy[i1], yy[i1 + 1]], [xx[i1], xx[i1 + 1]]))
    return lo, hi


def _joint_curve_mc(
    r38: dict,
    r310: dict,
    grid_scores: dict | None,
    cut_key: str,
    sample_key: str,
    *,
    mode: str = "full",
) -> dict:
    """Compute point-estimate and MC-marginalized joint curves with mock & library uncertainty."""
    g1, g2, _ = _load_obs_series(r310, grid_scores, cut_key)
    ms = np.array(sorted(g1), dtype=np.float64)
    d1 = np.array([g1[m] for m in ms], dtype=np.float64)
    d2 = np.array([g2.get(m, g1[m]) for m in ms], dtype=np.float64)
    d_mean = 0.5 * (d1 + d2)
    half_diff = 0.5 * np.abs(d1 - d2)
    pos = ms > 0.0
    lib_rms = float(np.sqrt(np.mean(half_diff[pos] ** 2))) if np.any(pos) else 0.0
    lib_sig = np.where(pos, np.maximum(half_diff, lib_rms), 0.0)

    mocks = r310["cuts"][cut_key]["mocks"]
    n_mock = int(r310.get("n_mocks", 10))
    nu = max(n_mock - 1, 1)
    m0_3, s0_3 = map(float, mocks["30000"]["truth_0"])
    mm_3, sm_3 = map(float, mocks["30000"]["truth_m"])
    m0_5, s0_5 = map(float, mocks["50000"]["truth_0"])
    mm_5, sm_5 = map(float, mocks["50000"]["truth_m"])

    sample_dict = r38["samples"][sample_key]
    mg = np.asarray(r38["mass_grid_msun"], dtype=np.float64)
    fast_flat = np.asarray(sample_dict[f"fast_flat_{mode}"], dtype=np.float64)
    fast_cmc = np.asarray(sample_dict[f"fast_cmc_{mode}"], dtype=np.float64)

    # Fine mass grid [0, 5e4] in steps of 100 Msun
    m_fine = np.linspace(0.0, 5.0e4, 501)
    f_fast_nodes = np.interp(ms, mg, fast_flat)
    f_fast_nodes[ms == 0.0] = float(fast_cmc[0])

    # Point-estimate curve
    l_bulk_pt = _bulk_llr_monotone(ms, d_mean, m0_3, s0_3, mm_3, sm_3, m0_5, s0_5, mm_5, sm_5)
    j_pt_nodes = l_bulk_pt + f_fast_nodes
    j_pt_nodes -= j_pt_nodes.min()

    # Smooth monotone PCHIP interpolation across the exact evaluated mass nodes ms
    rng = np.random.default_rng(MC_SEED)
    draws_fine = np.empty((N_MC, len(m_fine)), dtype=np.float64)
    draws_nodes = np.empty((N_MC, len(ms)), dtype=np.float64)
    for k in range(N_MC):
        # Conjugate Jeffreys posterior for (mu, sigma^2) from n_mock independent draws
        def _draw_ms(mu_hat: float, s_hat: float) -> tuple[float, float]:
            var = nu * (s_hat**2) / rng.chisquare(nu)
            sd = float(np.sqrt(var))
            mu = float(rng.normal(mu_hat, sd / np.sqrt(n_mock)))
            return mu, sd

        dm0_3, ds0_3 = _draw_ms(m0_3, s0_3)
        dmm_3, dsm_3 = _draw_ms(mm_3, sm_3)
        dm0_5, ds0_5 = _draw_ms(m0_5, s0_5)
        dmm_5, dsm_5 = _draw_ms(mm_5, sm_5)
        d_obs = d_mean + rng.normal(0.0, lib_sig)
        lb = _bulk_llr_monotone(ms, d_obs, dm0_3, ds0_3, dmm_3, dsm_3, dm0_5, ds0_5, dmm_5, dsm_5)
        tot_nodes = lb + f_fast_nodes
        tot_fine = PchipInterpolator(ms, tot_nodes)(m_fine)
        m_min = min(float(tot_nodes.min()), float(tot_fine.min()))
        draws_nodes[k] = tot_nodes - m_min
        draws_fine[k] = tot_fine - m_min

    # Likelihood-averaged (marginalized) effective Delta(-2 ln L)
    marg_fine = -2.0 * (logsumexp(-0.5 * draws_fine, axis=0) - np.log(N_MC))
    marg_fine -= marg_fine.min()
    marg_nodes = -2.0 * (logsumexp(-0.5 * draws_nodes, axis=0) - np.log(N_MC))
    marg_nodes -= marg_nodes.min()

    i_best = int(np.argmin(marg_fine))
    m_best = float(m_fine[i_best]) / 1e4
    lo1, hi1 = _interval_from_curve(m_fine / 1e4, marg_fine, 1.0)
    lo95, hi95 = _interval_from_curve(m_fine / 1e4, marg_fine, 3.8415)
    lo2s, hi2s = _interval_from_curve(m_fine / 1e4, marg_fine, 4.0)
    return {
        "ms_1e4": ms / 1e4,
        "m_fine_1e4": m_fine / 1e4,
        "pt_nodes": j_pt_nodes,
        "marg_nodes": marg_nodes,
        "marg_fine": marg_fine,
        "m_best": m_best,
        "ci68": (lo1, hi1),
        "ci95": (lo95, hi95),
        "ci2s": (lo2s, hi2s),
        "pen_0": float(marg_fine[0]),
        "pen_5": float(marg_fine[-1]),
        "pt_pen_0": float(j_pt_nodes[0]),
        "pt_pen_5": float(j_pt_nodes[-1]),
    }


def _print_student_t(r310: dict, grid_scores: dict | None) -> None:
    n_mock = int(r310.get("n_mocks", 10))
    df = n_mock - 1
    print("=== One-sided prediction-interval Student-t tests (matched mocks) ===")
    for ckey in ("18.5_c0", "19.5_c0"):
        g1, g2, _ = _load_obs_series(r310, grid_scores, ckey)
        mocks = r310["cuts"][ckey]["mocks"]
        for mk in ("30000", "50000"):
            d_obs = 0.5 * (g1[float(mk)] + g2.get(float(mk), g1[float(mk)]))
            m0, s0 = mocks[mk]["truth_0"]
            mm, sm = mocks[mk]["truth_m"]
            t_m = (d_obs - mm) / (sm * np.sqrt(1.0 + 1.0 / n_mock))
            p_m = float(student_t.sf(t_m, df))
            z_eq = float(norm.isf(p_m)) if p_m > 0 else float("inf")
            z_g = (d_obs - mm) / sm
            vals_m = mocks[mk].get("truth_m_vals", [])
            n_exc = sum(v >= d_obs for v in vals_m)
            t_0 = (m0 - d_obs) / (s0 * np.sqrt(1.0 + 1.0 / n_mock))
            p_0 = float(student_t.sf(t_0, df))
            print(
                f"  {ckey} M={mk}: D_obs={d_obs:+.2f} | truth_0={m0:+.2f}+/-{s0:.2f} (t_0={t_0:+.2f}, p={p_0:.4g}) | "
                f"truth_m={mm:+.2f}+/-{sm:.2f} | n_exc={n_exc}/{len(vals_m)} | "
                f"t_{df}={t_m:.2f}, p={p_m:.3e} ({z_eq:.2f}sig eq; Gauss {z_g:.2f}sig)"
            )


def main() -> None:
    r38_path = Path(sys.argv[1])
    r310_path = Path(sys.argv[2])
    out_name = sys.argv[3] if len(sys.argv) > 3 else "r6_imbh_profile"
    grid_path = Path(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] != "-" else None

    fs.reset_inputs()
    r38 = json.loads(fs.uses(r38_path).read_text())
    r310 = json.loads(fs.uses(r310_path).read_text())
    grid_scores = json.loads(fs.uses(grid_path).read_text()) if grid_path is not None and grid_path.exists() else None

    _print_student_t(r310, grid_scores)

    fig, ax = plt.subplots(1, 2, figsize=(fs.WIDE, 5.4), layout="constrained")

    # --- Panel (a): Central HST binned contrast D(M_IMBH) for F814W < 18.5 vs matched 18.5 mocks ---
    a0 = ax[0]
    g1_185, g2_185, err_185 = _load_obs_series(r310, grid_scores, "18.5_c0")
    mocks_185 = r310["cuts"]["18.5_c0"]["mocks"]

    xm_mock = np.array([0.0, 3.0, 5.0])
    mu0 = np.array([0.0, mocks_185["30000"]["truth_0"][0], mocks_185["50000"]["truth_0"][0]])
    sd0 = np.array([0.0, mocks_185["30000"]["truth_0"][1], mocks_185["50000"]["truth_0"][1]])
    mum = np.array([0.0, mocks_185["30000"]["truth_m"][0], mocks_185["50000"]["truth_m"][0]])
    sdm = np.array([0.0, mocks_185["30000"]["truth_m"][1], mocks_185["50000"]["truth_m"][1]])

    a0.fill_between(xm_mock, mu0 - sd0, mu0 + sd0, color=fs.PALETTE["rose"], alpha=fs.BAND, lw=0)
    a0.plot(xm_mock, mu0, color=fs.PALETTE["rose"], ls="--", lw=1.7, label=r"Mocks ($\pm 1\sigma$): truth $M_{\rm IMBH}=0$ (Cluster Monte Carlo)")
    a0.fill_between(xm_mock, mum - sdm, mum + sdm, color=fs.PALETTE["teal"], alpha=fs.BAND, lw=0)
    a0.plot(xm_mock, mum, color=fs.PALETTE["teal"], ls="-.", lw=1.7, label=r"Mocks ($\pm 1\sigma$): truth $=M_{\rm IMBH}$")

    for gdict, filled, tag in ((g1_185, True, "Orbit Grid 1"), (g2_185, False, "Orbit Grid 2")):
        xs = np.array(sorted(gdict)) / 1e4
        ys = np.array([gdict[m] for m in sorted(gdict)])
        ye = np.array([err_185.get(m, np.nan) for m in sorted(gdict)]) if filled else None
        a0.errorbar(
            xs,
            ys,
            yerr=ye,
            color=fs.PALETTE["blue"],
            ls="-" if filled else ":",
            marker="o",
            mec="k",
            mfc=fs.PALETTE["blue"] if filled else "w",
            capsize=0,
            lw=1.7 if filled else 1.2,
            zorder=5 if filled else 6,
            label=rf"Observed $F814W<18.5$ ({tag})",
        )

    a0.axhline(0.0, color="k", lw=0.9)
    a0.text(
        0.04, 0.035,
        r"$D = \Delta(-2\ln\mathcal{L})_{R<30''}$ vs.\ no-IMBH CMC (lower = better)" + "\n"
        + r"Central bulk allows CMC $M=0$, caps $M<4\times 10^4\,M_\odot$ (flat-core $M=0$: $D\approx +50$)",
        transform=a0.transAxes, ha="left", va="bottom", fontsize=9.8, color="0.18",
        bbox={"fc": "white", "ec": "none", "alpha": 0.94, "pad": 1.8},
    )
    a0.set_xlim(-0.25, 5.35)
    ylo = min(-34.0, float(np.min(mum - sdm)) - 8.0)
    yhi = max(48.0, float(np.max(mu0 + sd0)) + 8.0)
    a0.set_ylim(ylo, yhi)
    a0.set_xticks([0, 1, 2, 3, 4, 5])
    a0.set_xlabel(r"$M_{\rm IMBH}$ ($10^4\,M_\odot$)")
    a0.set_ylabel(r"Central $R<30''$ $\Delta(-2\ln\mathcal{L})$ contrast $D$")
    a0.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.01, 0.90), fontsize=9.0)

    # --- Panel (b): Joint bulk + 12 fast-star likelihood (cusp-DF full vs DF-free boundness floor) ---
    a1 = ax[1]
    x_grid = np.asarray(r38["mass_grid_msun"], float) / 1e4
    s_al = r38["samples"]["AL"]

    a1.fill_between(
        x_grid, s_al["fast_band_lo"], s_al["fast_band_hi"], color=fs.PALETTE["ochre"], alpha=fs.BAND, lw=0,
        label=r"Fast-star cusp-DF $\pm 1\sigma$ band",
    )
    a1.plot(x_grid, s_al["fast_flat_full"], color=fs.PALETTE["ochre"], ls="--", lw=1.7, label="12 fast stars A--L (Bahcall--Wolf cusp DF)")
    a1.plot(x_grid, s_al["fast_flat_floor"], color=fs.PALETTE["grey"], ls=":", lw=1.6, label=r"12 fast stars A--L (DF-free $v<v_{\rm esc}$ floor)")

    joint_specs = (
        ("18.5_c0", "AL", "full", fs.PALETTE["blue"], "-", "o", r"Bulk + A--L cusp DF ($F814W<18.5$)"),
        ("18.5_c0", "AL", "floor", fs.PALETTE["teal"], "-.", "D", r"Bulk + A--L DF-free floor ($F814W<18.5$)"),
        ("19.5_c0", "AL", "full", fs.PALETTE["orange"], "-", "s", r"Bulk + A--L cusp DF ($F814W<19.5$)"),
    )
    print("\n=== Joint MC-marginalized constraints (Eq. 6 + N=10 mock + Grid1/2 scatter) ===")
    for ckey, skey, mode, col, ls, mk, lab in joint_specs:
        res = _joint_curve_mc(r38, r310, grid_scores, ckey, skey, mode=mode)
        a1.plot(
            res["m_fine_1e4"],
            res["marg_fine"],
            color=col,
            ls=ls,
            lw=2.0 if col == fs.PALETTE["blue"] else 1.6,
            zorder=4,
        )
        a1.plot(
            res["ms_1e4"],
            res["marg_nodes"],
            ls=ls,
            lw=0.0,
            marker=mk,
            color=col,
            mec="k",
            mfc=col,
            ms=6.5,
            zorder=5,
        )
        a1.plot([], [], color=col, ls=ls, lw=1.8, marker=mk, mec="k", mfc=col, ms=6.2, label=lab)
        lo1, hi1 = res["ci68"]
        lo95, hi95 = res["ci95"]
        lo2s, hi2s = res["ci2s"]
        print(
            f"  {ckey} {skey} {mode:5s}: best={res['m_best']:.2f} "
            f"1sig=[{lo1:.2f}, {hi1:.2f}] (+{hi1-res['m_best']:.2f}/-{res['m_best']-lo1:.2f}) | "
            f"95%=[{lo95:.2f}, {hi95:.2f}] (2sig=[{lo2s:.2f}, {hi2s:.2f}]) | "
            f"pen(0)={res['pen_0']:.1f} (pt {res['pt_pen_0']:.1f}), pen(5)={res['pen_5']:.1f} (pt {res['pt_pen_5']:.1f})"
        )

    # Also print 19.5 floor for manuscript text completeness
    res_195_fl = _joint_curve_mc(r38, r310, grid_scores, "19.5_c0", "AL", mode="floor")
    lo1, hi1 = res_195_fl["ci68"]
    lo95, hi95 = res_195_fl["ci95"]
    print(
        f"  19.5_c0 AL floor: best={res_195_fl['m_best']:.2f} "
        f"1sig=[{lo1:.2f}, {hi1:.2f}] | 95%=[{lo95:.2f}, {hi95:.2f}] | "
        f"pen(0)={res_195_fl['pen_0']:.1f}, pen(5)={res_195_fl['pen_5']:.1f}"
    )

    for lvl, txt in ((1.0, r"$1\sigma$"), (4.0, r"$2\sigma$"), (9.0, r"$3\sigma$")):
        a1.axhline(lvl, color="0.5", ls=":", lw=0.95)
        a1.text(5.40, lvl + 0.55, txt, ha="right", va="bottom", color="0.35", fontsize=10.0)

    a1.set_xlim(-0.62, 5.5)
    a1.set_ylim(-1.8, 44.0)
    a1.set_xticks([0, 1, 2, 3, 4, 5])
    a1.set_yticks([0, 10, 20, 30, 40])
    a1.set_xlabel(r"$M_{\rm IMBH}$ ($10^4\,M_\odot$)")
    a1.set_ylabel(r"Profile $\Delta(-2\ln\mathcal{L})$")
    a1.legend(frameon=False, loc="upper right", fontsize=8.8)

    fs.letters([ax[0]])
    fs.letters([a1], start=1)
    pdf = fs.save(fig, out_name)
    plt.close(fig)
    print(f"saved {pdf}")


if __name__ == "__main__":
    main()
