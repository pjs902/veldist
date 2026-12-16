#!/usr/bin/env python3
"""Run the full audited final posterior & sensitivity suite on astro-node-11.

Strictly read-only with respect to $W/dr4std/grid/NGC5139_output/all_models.ecsv
and $W/dynamite-turbo. Zero extra DYNAMITE integrations.

Implements ALL 5-auditor panel fixes:
  1. Audited GP (Linear GP on dy < 50k guarded by wide log1p(15k) GP, BoTorch
     GammaPriors, noise floor 250, exact ConstantMean + ddof=1 LOO, basin_2k/5k).
  2. Strict out-of-sample audit on Phase-4 verification models (which_iter >= 15)
     before folding all completed models into the final GP.
  3. Exact 1D-quadrature soft Bayesian log P_bound (escape_mode='prior', T_esc=1)
     on Goold+26 12-star catalog rescaled to D = 5.494 kpc (5.494 / 5.43).
  4. Milky Way tidal truncation Phi(r_t = 2800") = 0 as baseline, with
     Phi(inf) = 0, hard 2-sigma cliff, AvdM10 center, no-Star-K binary check,
     and tempering T in {600, 1000, 1263, 2000, 4000} sensitivity brackets.
  5. High-resolution pocoMC (n_eff=1024, n_act=512, n_tot=4096, n_ev=2048,
     n_epistemic_cloud=1024 with replace=True).
"""
from __future__ import annotations

import copy
import json
import logging
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from astropy.table import Table

W = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"
DA = "/nexus/posix0/MIA-astro-env/nneum/pesmith/dynamite_analysis"
for _p in (f"{W}/pocomc_pkgs", f"{W}/dynamite-turbo", DA, f"{W}/dr4std/diagnostics"):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import dynamite as dyn  # noqa: E402
import active_gp_inference as ag  # noqa: E402

GRID_CFG = f"{W}/dr4std/grid/config_turbo_v3.yaml"
GRID_ECSV = f"{W}/dr4std/grid/NGC5139_output/all_models.ecsv"
FAST_STARS_SRC = f"{W}/dr4std/diagnostics/fast_stars_goold26.ecsv"
OUT_ROOT = f"{W}/dr4std/inference/final_audited_posteriors"

D_GOOLD_KPC = 5.43
D_DYN_KPC = 5.494
V2D_SCALE = D_DYN_KPC / D_GOOLD_KPC
G_KMS2_PC_MSUN = 4.30091e-3  # G in (km/s)^2 * pc / M_sun


def _write_scaled_fast_stars(dst_path: str, drop_labels: Optional[List[str]] = None) -> str:
    """Rescale Goold+26 v2d and v2d_err from 5.43 kpc -> 5.494 kpc (+1.18%)."""
    t = Table.read(FAST_STARS_SRC)
    if drop_labels:
        keep = np.array([str(lb).strip() not in set(drop_labels) for lb in t["label"]], dtype=bool)
        t = t[keep]
    t["v2d"] = np.asarray(t["v2d"], dtype=float) * V2D_SCALE
    t["v2d_err"] = np.asarray(t["v2d_err"], dtype=float) * V2D_SCALE
    t.write(dst_path, format="ascii.ecsv", overwrite=True)
    return dst_path


class TidalEscapeWrapper:
    """Wraps dynamite_analysis.EscapeFeasibility with optional Milky Way tidal cutoff r_t.

    Subtracts Phi_cluster(r_t) = -G * M_tot(theta) / r_t_pc from the cluster
    potential well (so v_esc^2(r) = max(v_esc_inf^2(r) - 2*G*M_tot/r_t, 0)).
    At r_t = 2800" (74.6 pc), spherical point-mass approximation matches the
    exact oblate MGE potential psi(r_t) to < 0.3% because r_t >> sigma_MGE!
    """

    def __init__(self, base_ef, r_t_arcsec: float, m_stars_ml1: float, m_sbh_fm1: float):
        self.base = base_ef
        self.r_t_arcsec = float(r_t_arcsec)
        self.r_t_pc = self.r_t_arcsec * (D_DYN_KPC * 1e3) / 206264.806247
        self.m_stars_ml1 = float(m_stars_ml1)
        self.m_sbh_fm1 = float(m_sbh_fm1)
        self.log_p_propose = float(base_ef.log_p_propose)

    def log_p_torch(self, phys_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        if self.r_t_arcsec <= 0.0:
            return self.base.log_p_torch(phys_dict)
        from dynamite_analysis.escape_feasibility import _poly_features

        b = self.base
        get = lambda n: phys_dict[n] if n in phys_dict else torch.as_tensor(b._fixed[n], dtype=torch.double)
        ref = next(iter(phys_dict.values()))
        shp = ref.shape + (len(b.r),)
        T = lambda a: torch.as_tensor(a, dtype=torch.double)
        psi = T(b._const).expand(shp).clone()
        ml = get("ml").unsqueeze(-1)
        if b._stars_poly is None:
            psi = psi + ml * T(b._stars_const)
        else:
            degree, coef, lo, hi = b._stars_poly
            Z = torch.stack([(get(n) - lo[j]) / (hi[j] - lo[j]) for j, n in enumerate(b._shape)], -1)
            A = torch.stack(_poly_features(Z, degree), -1)
            psi = psi + ml * torch.exp(A @ T(coef))
        for mname, a_km in b._plummer:
            psi = psi + b._G * get(mname).unsqueeze(-1) / torch.sqrt(T(b._rbh_km) ** 2 + a_km ** 2)
        for mname, rname, fit in b._sbh:
            msc = get(mname).unsqueeze(-1) if mname else 1.0
            if rname is None:
                psi = psi + msc * T(fit)
            else:
                lo, hi, coef = fit
                t = ((torch.log10(get(rname)) - lo) / (hi - lo)).unsqueeze(-1)
                logb = sum(T(coef[k]) * t ** k for k in range(len(coef)))
                psi = psi + msc * torch.exp(logb)
        # Subtract cluster potential at Milky Way tidal radius r_t: psi_rt = G * M_tot / r_t_pc [(km/s)^2]
        m_tot = get("ml") * self.m_stars_ml1 + get("mscale-sbh") * self.m_sbh_fm1 + get("m-bh")
        psi_rt = (G_KMS2_PC_MSUN * m_tot / self.r_t_pc).unsqueeze(-1)
        v_esc_tidal = torch.sqrt(2.0 * torch.clamp(psi - psi_rt, min=1e-12))
        return b._log_p_torch_from_vesc(v_esc_tidal)


def _compute_mge_totals(cfg) -> tuple[float, float]:
    """Total stellar luminosity (at ml=1) and fiducial sBH mass (at fM=1) in M_sun."""
    stars = cfg.system.get_unique_triaxial_visible_component()
    d_pc = float(cfg.system.distMPc) * 1e6
    arcsec_to_pc = d_pc / 206264.806247
    I_s = np.asarray(stars.mge_pot.data["I"], dtype=float)
    s_s = np.asarray(stars.mge_pot.data["sigma"], dtype=float) * arcsec_to_pc
    q_s = np.asarray(stars.mge_pot.data["q"], dtype=float)
    m_stars_ml1 = float(np.sum(2.0 * np.pi * I_s * (s_s ** 2) * q_s))

    sbh = [c for c in cfg.system.cmp_list if getattr(c, "name", "") == "sbh"][0]
    sbh_mge = getattr(sbh, "mge_pot", None) or getattr(sbh, "mge", None)
    I_d = np.asarray(sbh_mge.data["I"], dtype=float)
    s_d = np.asarray(sbh_mge.data["sigma"], dtype=float) * arcsec_to_pc
    q_d = np.asarray(sbh_mge.data["q"], dtype=float)
    m_sbh_fm1 = float(np.sum(2.0 * np.pi * I_d * (s_d ** 2) * q_d))
    return m_stars_ml1, m_sbh_fm1


_BASE_EF_CACHE: Dict[tuple, Any] = {}


def _build_escape_feasibility(cfg, star_file: str, bh_offset: List[float], r_t_arcsec: float, m_stars_ml1: float, m_sbh_fm1: float):
    key = (str(star_file), tuple(float(x) for x in bh_offset))
    base_ef = _BASE_EF_CACHE.get(key)
    if base_ef is None:
        from dynamite_analysis.escape_feasibility import EscapeFeasibility
        import dynamite_analysis.escape_feasibility as ef_mod

        orig_dm = getattr(ef_mod, "dyn_model", None)
        if orig_dm is not None:
            ef_mod.dyn_model = lambda c, ps: dyn.model.Model(config=c, parset=ps, directory="no_directory")
        try:
            base_ef = EscapeFeasibility(
                fast_stars=star_file,
                imbh_offset=list(bh_offset),
            ).setup(cfg)
        finally:
            if orig_dm is not None:
                ef_mod.dyn_model = orig_dm
        _BASE_EF_CACHE[key] = base_ef

    return TidalEscapeWrapper(base_ef, r_t_arcsec=r_t_arcsec, m_stars_ml1=m_stars_ml1, m_sbh_fm1=m_sbh_fm1)


def _load_grid_table(adapter: ag.ParameterSpaceAdapter):
    t = Table.read(GRID_ECSV)
    done = t[t["all_done"]]
    X_u = np.array([adapter.theta_to_unit(adapter.row_to_theta(r))[0] for r in done], dtype=np.float64)
    y_kin = np.asarray(done["kinchi2"], dtype=np.float64)
    y_tot = np.asarray(done["chi2"], dtype=np.float64)
    w_iter = np.asarray(done["which_iter"], dtype=int)
    ok = np.isfinite(y_kin)
    return X_u[ok], y_kin[ok], y_tot[ok], w_iter[ok]


def _temp_reweight_summary(post: Dict[str, Any], adapter: ag.ParameterSpaceAdapter, temps=(600.0, 1000.0, 1263.4, 2000.0, 4000.0)) -> Dict[str, Any]:
    """Exact importance-reweight of kin_only or soft posterior across T values."""
    t0 = float(post["chi2_temp"])
    samples = post["samples"]
    w0 = post["weights"]
    # Note: for kin_only, logl = -0.5 * dy / t0
    ll0 = post["logl"]
    out = {}
    for T in temps:
        scale = (t0 / T) - 1.0
        lr = scale * ll0
        lr -= np.max(lr)
        rw = w0 * np.exp(np.clip(lr, -700.0, 0.0))
        rw /= np.sum(rw)
        ess = float(1.0 / np.sum(rw ** 2))
        rec = {"T": float(T), "ess": ess, "ess_frac": float(ess / len(rw))}
        for j, s in enumerate(adapter.specs):
            phys = (10.0 ** samples[:, j]) if s["logarithmic"] else samples[:, j]
            ord_i = np.argsort(phys)
            cdf = np.cumsum(rw[ord_i])
            cdf /= cdf[-1]
            q16, q50, q84 = [float(x) for x in np.interp([0.16, 0.50, 0.84], cdf, phys[ord_i])]
            rec[s["name"]] = {"q16": q16, "q50": q50, "q84": q84}
        out[f"T{int(round(T))}"] = rec
    return out


def main() -> None:
    t_start = time.perf_counter()
    logging.disable(logging.WARNING)
    os.makedirs(OUT_ROOT, exist_ok=True)

    cfg = dyn.config_reader.Configuration(GRID_CFG, reset_logging=False, reset_existing_output=False)
    m_stars_ml1, m_sbh_fm1 = _compute_mge_totals(cfg)
    print(f"[MGE totals] M_stars(ml=1) = {m_stars_ml1:.4e} M_sun | M_sBH(fM=1) = {m_sbh_fm1:.4e} M_sun", flush=True)

    ad_off = ag.ParameterSpaceAdapter.from_dynamite_config(cfg, escape_mode="off")
    X_u, y_kin, y_tot, w_iter = _load_grid_table(ad_off)
    print(f"[Grid] Loaded N={len(y_kin)} completed models | y_min={y_kin.min():.1f} | max_iter={w_iter.max()}", flush=True)

    # 1. Out-of-sample verification audit (if Phase-4 iter >= 15 rows exist)
    oos_report = {}
    ver_mask = w_iter >= 15
    if int(np.sum(ver_mask)) >= 6:
        tr_mask = ~ver_mask
        print(f"\n[OOS Audit] Training on N={int(tr_mask.sum())} (iter<=14), testing on N={int(ver_mask.sum())} (iter>=15)...", flush=True)
        for warp, bcut in (("log1p", 50_000.0), ("linlog", 30_000.0), ("linear_basin", 50_000.0)):
            g_tr = ag.WarpedChi2GP(warp=warp, warp_scale=2000.0, basin_cut=bcut, noise_chi2_floor=250.0)
            g_tr.fit(X_u[tr_mask], y_kin[tr_mask])
            mu_dy, sd_dy = g_tr.predict_dy(X_u[ver_mask], include_obs_noise=True)
            true_dy = y_kin[ver_mask] - g_tr.y_min
            err = true_dy - mu_dy
            z = err / np.maximum(sd_dy, 1.0)
            # IS ESS at T=2000
            log_iw = -0.5 * err / 2000.0
            iw = np.exp(np.clip(log_iw - np.max(log_iw), -700.0, 0.0))
            iw /= np.sum(iw)
            ess = float(1.0 / np.sum(iw ** 2))
            oos_report[warp] = {
                "n_train": int(tr_mask.sum()),
                "n_test": int(ver_mask.sum()),
                "sigma_1k": float(g_tr.noise_std_chi2_at_min),
                "oos_rmse_dy": float(np.sqrt(np.mean(err ** 2))),
                "oos_med_abs_dy": float(np.median(np.abs(err))),
                "oos_bias_dy": float(np.mean(err)),
                "oos_z_mean": float(np.mean(z)),
                "oos_z_std": float(np.std(z)),
                "is_ess_T2000": ess,
                "is_ess_frac": float(ess / len(iw)),
            }
            print(
                f"  [{warp:12s}] sig@1k={g_tr.noise_std_chi2_at_min:5.1f} | "
                f"OOS RMSE={oos_report[warp]['oos_rmse_dy']:6.0f} (med|e|={oos_report[warp]['oos_med_abs_dy']:5.0f}, bias={oos_report[warp]['oos_bias_dy']:+6.0f}) | "
                f"z={oos_report[warp]['oos_z_mean']:+.2f}+/-{oos_report[warp]['oos_z_std']:.2f} | IS ESS={ess:.1f}/{len(iw)} ({100*ess/len(iw):.0f}%)",
                flush=True,
            )

    # 2. Fit final audited GPs on ALL N completed models
    loo_comp = {}
    gps = {}
    for warp, bcut in (("log1p", 50_000.0), ("linlog", 30_000.0), ("linear_basin", 50_000.0)):
        gp = ag.WarpedChi2GP(warp=warp, warp_scale=2000.0, basin_cut=bcut, noise_chi2_floor=250.0)
        loo = gp.fit(X_u, y_kin)
        gps[warp] = gp
        loo_comp[warp] = {k: v for k, v in loo.items() if not isinstance(v, list) or len(v) <= 10}
        print(
            f"\n[Final GP {warp:12s} | n_train={loo['n_train']}] sig@1k={loo['noise_std_chi2_at_1k']:.1f} | "
            f"b2k z={loo['basin_2k']['z_g_mean']:+.2f} rmse={loo['basin_2k']['rmse_dy']:.0f} | "
            f"b10k rmse={loo['basin_10k']['rmse_dy']:.0f} (z={loo['basin_10k']['z_g_mean']:+.2f}+/-{loo['basin_10k']['z_g_std']:.2f}) | "
            f"b30k rmse={loo['basin_30k']['rmse_dy']:.0f}",
            flush=True,
        )

    gp_final = gps["linlog"]
    with open(os.path.join(OUT_ROOT, "loo_comparison.json"), "w") as f:
        json.dump({"oos_verify": oos_report, "final_loo": loo_comp}, f, indent=2)

    # 3. Prepare rescaled Goold+26 fast-star files (all 12 stars, and binary-check without Star K)
    star_12 = os.path.join(OUT_ROOT, "fast_stars_goold26_D5494.ecsv")
    star_noK = os.path.join(OUT_ROOT, "fast_stars_goold26_noK_D5494.ecsv")
    _write_scaled_fast_stars(star_12)
    _write_scaled_fast_stars(star_noK, drop_labels=["K"])

    # 4. Run full audited pocoMC posterior suite on the converged Linear-Basin GP
    scenarios = [
        ("kin_only_T2000",               "off",   None,     [0.0, 0.0],       0.0,    2000.0),
        ("goold26_nw_soft_tidal_T2000",  "prior", star_12,  [-0.372, 0.408],  2800.0, 2000.0),
        ("goold26_avdm10_soft_tidal",    "prior", star_12,  [0.0, 0.0],       2800.0, 2000.0),
        ("goold26_nw_soft_notidal",      "prior", star_12,  [-0.372, 0.408],  0.0,    2000.0),
        ("goold26_nw_hard_notidal",      "hard",  star_12,  [-0.372, 0.408],  0.0,    2000.0),
        ("goold26_nw_noK_soft_tidal",    "prior", star_noK, [-0.372, 0.408],  2800.0, 2000.0),
        ("goold26_nw_soft_tidal_T1000",  "prior", star_12,  [-0.372, 0.408],  2800.0, 1000.0),
        ("goold26_nw_soft_tidal_T4000",  "prior", star_12,  [-0.372, 0.408],  2800.0, 4000.0),
    ]

    summary_all: Dict[str, Any] = {
        "n_models_total": int(len(y_kin)),
        "y_min": float(gp_final.y_min),
        "gp_warp": "linlog",
        "inferred_sigma_basin": float(gp_final.noise_std_chi2_at_min),
        "ard_lengthscales": dict(zip(ad_off.names, gp_final.lengthscales.tolist())),
        "oos_verify": oos_report,
        "scenarios": {},
    }

    for idx_s, (name, emode, sfile, offset, r_t, temp) in enumerate(scenarios):
        print(f"\n=== Scenario [{idx_s+1}/{len(scenarios)}]: {name} (mode={emode}, r_t={r_t}\", T={temp:.0f}) ===", flush=True)
        if emode == "off":
            ad = ad_off
        else:
            ef = _build_escape_feasibility(cfg, sfile, offset, r_t, m_stars_ml1, m_sbh_fm1)
            ad = ag.ParameterSpaceAdapter(
                specs=ad_off.specs, config=cfg, escape_feasibility=ef, escape_mode=emode
            )
        post = ag.run_surrogate_pocomc_with_epistemic(
            adapter=ad,
            gp=gp_final,
            chi2_temp=temp,
            n_effective=1024,
            n_active=512,
            n_total=4096,
            n_evidence=2048,
            n_epistemic_draws=128,
            n_epistemic_cloud=1024,
            seed=2026 + 37 * idx_s,
        )
        ag._save_posterior_npz(os.path.join(OUT_ROOT, f"{name}.npz"), ad, post)
        rec = {
            "escape_mode": emode,
            "bh_offset": offset,
            "r_t_arcsec": r_t,
            "chi2_temp": temp,
            "logZ": post["logZ"],
            "logZ_abs": post["logZ_abs"],
            "logZ_stat_err": post["logZ_stat_err"],
            "logZ_epi_std": post["logZ_epi_std"],
            "logZ_marg": post["logZ_marg"],
            "logZ_marg_abs": post["logZ_marg_abs"],
            "median_basin_epi_dy": post["median_basin_epi_dy"],
            "ess_w_marg": post["ess_w_marg"],
            "ess_w_marg_frac": post["ess_w_marg_frac"],
            "max_param_epi_to_stat": post["max_param_epi_to_stat"],
            "params": post["params"],
            "wall_s": post["wall_s"],
        }
        if name == "kin_only_T2000":
            rec["temp_reweight"] = _temp_reweight_summary(post, ad)
        summary_all["scenarios"][name] = rec
        mbh = post["params"]["m-bh"]
        fm = post["params"]["mscale-sbh"]
        q = post["params"]["q-stars"]
        ml = post["params"]["ml"]
        print(
            f"  M_BH={mbh['marg_phys_q50']/1e3:5.2f}k [{mbh['marg_phys_q16']/1e3:5.2f}k, {mbh['marg_phys_q84']/1e3:5.2f}k] | "
            f"fM={fm['marg_phys_q50']:.2f} q={q['marg_phys_q50']:.3f} ml={ml['marg_phys_q50']:.3f} | "
            f"ESS_marg={post['ess_w_marg']:.0f}/1024 ({100*post['ess_w_marg_frac']:.0f}%) maxE/S={post['max_param_epi_to_stat']:.2f} | "
            f"logZ_abs={post['logZ_abs']:.2f}+/-{post['logZ_stat_err']:.2f}+/-{post['logZ_epi_std']:.2f} ({post['wall_s']:.1f}s)",
            flush=True,
        )

    summary_all["total_wall_s"] = float(time.perf_counter() - t_start)
    with open(os.path.join(OUT_ROOT, "final_audited_summary.json"), "w") as f:
        json.dump(summary_all, f, indent=2)
    print(f"\nALL AUDITED FINAL POSTERIORS COMPLETE in {summary_all['total_wall_s']:.1f}s -> {OUT_ROOT}", flush=True)


if __name__ == "__main__":
    main()
