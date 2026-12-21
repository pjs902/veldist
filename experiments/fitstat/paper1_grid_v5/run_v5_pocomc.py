#!/usr/bin/env python3
"""Paper 1 Grid v5 posterior per dark family: pocoMC on the Grid v3 fixed-noise GP of the chosen bulk statistic,
plus the fast-star term from its table. One run = one cell of the robustness matrix (doc 14).

  ln L(theta) = -0.5 * (B_GP(theta) - B_min) / kappa  -  0.5 * F(theta)
  B = kinchi2                              (--bulk raw, default)
    = sum_s chi2_s / tau_s over kept shells (--bulk tempered --tau tau_table.json [--tau-variant full])
    = sum_s chi2_s over kept shells          (--bulk shells; with --drop-shells, e.g. ">300")
  F = fast-star -2 ln L - min, interpolated from fast_star_table_<family>.npz (--fast base|mge|flat|off)
Per-shell values come from score_v5.py (v5_per_model.json); models not yet scored are dropped with a warning.
Reuses run_grid_v3_pocomc.py helpers (epistemic GP draws, isotropic-angle reweighting) unchanged.
Usage (node): PYTHONPATH=$W/dynamite-prod:$W/dynamite_analysis-prod:$W/pocomc_pkgs ENV_mkl python run_v5_pocomc.py \
   --config config_cmc_prod_triax.yaml --kappa 0.69 --out-dir post_cmc_raw_base [--bulk tempered --tau ...]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import scipy.stats as stats

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
HERE = Path(__file__).resolve().parent
for p in (W / "pocomc_pkgs", W / "dr4std/grid_v3", HERE):
    sys.path.insert(0, str(p))
import run_grid_v3_pocomc as p3  # noqa: E402
from fast_star_table import FastTerm  # noqa: E402
from grid_v3_driver import LinLogFixedNoiseGP  # noqa: E402
from v5_driver import ParAdapterV5  # noqa: E402


def bulk_values(tbl, adapter, args, per_model: dict) -> tuple[np.ndarray, np.ndarray]:
    X, y = adapter.table_to_xy(tbl)
    if args.bulk == "raw":
        return X, y
    tau = json.loads(args.tau.read_text())["tau_variants"][args.tau_variant] if args.bulk == "tempered" else {}
    ok = np.asarray(tbl["all_done"], bool) & np.isfinite(np.asarray(tbl["kinchi2"], float))
    dirs = [str(d).strip() for d in tbl["directory"][ok]]
    keep, vals = [], []
    for i, d in enumerate(dirs):
        if d not in per_model:
            continue
        b = 0.0
        for ds, v in per_model[d]["datasets"].items():
            for sh, c in v["shells"].items():
                if sh not in args.drop_shells:
                    b += c["chi2_kin"] / tau.get(ds, {}).get(sh, 1.0)
        keep.append(i)
        vals.append(b)
    if len(keep) < len(dirs):
        print(f"WARNING: {len(dirs) - len(keep)} models lack per-shell chi2 (run score_v5.py)", flush=True)
    return X[keep], np.asarray(vals)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--kappa", type=float, default=0.69, help="doc 04: Grid v3 kappa_empirical")
    ap.add_argument("--sigma-mc", type=float, default=2.08)
    ap.add_argument("--basin-cut", type=float, default=2500.0)
    ap.add_argument("--bulk", choices=["raw", "tempered", "shells", "off"], default="raw")
    ap.add_argument("--tau", type=Path, default=W / "dr4std/imbh_diag/paper1_grid_v5/tau_table.json")
    ap.add_argument("--tau-variant", default="full")
    ap.add_argument("--drop-shells", nargs="*", default=[])
    ap.add_argument("--fast", choices=["base", "mge", "flat", "off"], default="base")
    ap.add_argument("--fast-table", type=Path, default=None, help="default fast_star_table_<family>.npz")
    ap.add_argument("--n-effective", type=int, default=512)
    ap.add_argument("--n-active", type=int, default=256)
    ap.add_argument("--n-total", type=int, default=4096)
    ap.add_argument("--n-gp-draws", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    import dynamite as dyn  # noqa: PLC0415
    import pocomc as pc  # noqa: PLC0415

    cfg = dyn.config_reader.Configuration(str(args.config), reset_logging=False, reset_existing_output=False)
    adapter = ParAdapterV5(cfg)
    family = args.config.name.split("_")[1]
    out_dir = Path(cfg.settings.io_settings["output_directory"])
    pm_file = out_dir / "v5_per_model.json"
    per_model = json.loads(pm_file.read_text()) if pm_file.exists() else {}
    bulk_on = args.bulk != "off"  # off = prior x fast-star term only (control row)
    X_tr, y_tr = bulk_values(cfg.all_models.table, adapter, args, per_model) if bulk_on else (None, np.zeros(0))
    gp = LinLogFixedNoiseGP(sigma_mc=args.sigma_mc, basin_cut=args.basin_cut)
    if bulk_on:
        gp.fit(adapter.to_gp_features(X_tr), y_tr)
    fast = (
        None
        if args.fast == "off"
        else FastTerm(args.fast_table or HERE / f"fast_star_table_{family}.npz", adapter.names, args.fast)
    )
    span = adapter.hi - adapter.lo

    def log_like(theta: np.ndarray) -> np.ndarray:
        theta = np.atleast_2d(theta)
        out = np.full(len(theta), -np.inf)
        ok = adapter.feasible_mask((theta - adapter.lo) / span)
        if np.any(ok):
            ll = np.zeros(int(ok.sum()))
            if bulk_on:
                mu_g, _ = gp.predict_g(adapter.to_gp_features((theta[ok] - adapter.lo) / span))
                ll -= 0.5 * gp.inv(mu_g) / args.kappa
            if fast is not None:
                ll -= 0.5 * fast(theta[ok])
            out[ok] = ll
        return out

    prior = pc.Prior([stats.uniform(loc=lo, scale=hi - lo) for lo, hi in zip(adapter.lo, adapter.hi, strict=True)])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    s = pc.Sampler(
        prior=prior,
        likelihood=log_like,
        n_dim=adapter.dim,
        n_effective=args.n_effective,
        n_active=args.n_active,
        vectorize=True,
        pytorch_threads=1,
        output_dir=str(args.out_dir),
        output_label="v5",
        random_state=args.seed,
    )
    s.run(n_total=args.n_total, n_evidence=args.n_total, progress=False)
    samples, w, logl, _ = s.posterior()
    w = w / w.sum()
    logz, logz_err = s.evidence()
    if bulk_on:
        epi = p3._epistemic_marginalise(
            gp,
            adapter,
            samples,
            w,
            args.kappa,
            args.n_gp_draws,  # noqa: SLF001
            np.random.default_rng(args.seed + 1),
        )
    else:  # no GP: the "epistemic" columns repeat the plain posterior
        epi = {"sub_theta": samples, "w0": w, "w_marg": w, "logz_epistemic_sd": 0.0}
    w_iso = p3._isotropic_angle_weights(adapter, samples, w)  # noqa: SLF001
    summ = {
        "family": family,
        "bulk": args.bulk,
        "drop_shells": args.drop_shells,
        "tau_variant": args.tau_variant,
        "fast": args.fast,
        "kappa": args.kappa,
        "n_train": len(y_tr),
        "y_min": gp.y_min,
        "logZ": float(logz),
        "logZ_err": float(logz_err),
        "logZ_epistemic_sd": epi["logz_epistemic_sd"],
        "params": {},
    }
    for j, name in enumerate(adapter.names):
        f = (lambda v: 10.0**v) if adapter.log_mask[j] else (lambda v: v)  # noqa: E731
        summ["params"][name] = {
            "q16_50_84": p3._weighted_quantiles(f(samples[:, j]), w),  # noqa: SLF001
            "marg_gp_q16_50_84": p3._weighted_quantiles(f(epi["sub_theta"][:, j]), epi["w_marg"]),  # noqa: SLF001
            "q025_975": p3._weighted_quantiles(f(samples[:, j]), w, qs=(0.025, 0.975)),  # noqa: SLF001
            "epistemic_width_frac": p3._epistemic_width_frac(epi["sub_theta"][:, j], epi["w0"], epi["w_marg"]),  # noqa: SLF001
        }
        if w_iso is not None:
            summ["params"][name]["iso_q16_50_84"] = p3._weighted_quantiles(f(samples[:, j]), w_iso)  # noqa: SLF001
    np.savez(args.out_dir / "posterior.npz", samples=samples, weights=w, logl=logl, names=np.array(adapter.names))
    (args.out_dir / "summary.json").write_text(json.dumps(summ, indent=2) + "\n")
    print(json.dumps(summ["params"]["m-bh"]), flush=True)


if __name__ == "__main__":
    main()
