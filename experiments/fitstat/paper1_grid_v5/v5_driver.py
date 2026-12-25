#!/usr/bin/env python3
"""Paper 1 Grid v5 driver: one dark family per run; Grid v3 machinery with a fast-star-aware infill.

Imports the Grid v3 GP, adapter, candidate pool, GP-weighted Sobol batch and verify/replica batch unchanged from
$W/dr4std/grid_v3/grid_v3_driver.py (read only). Differences from Grid v3:
  - ParAdapterV5: strict u > p + DU_MIN (DYNAMITE snaps u to p when np.isclose(u, p)) and fixed p/u (axisym rows);
  - schedule: wave 1 Sobol (n1) -> wave 2 bulk GP p*sigma (n2) -> wave 3 JOINT p*sigma with
    log p = -0.5 dchi2_GP / T - 0.5 d(-2lnL_fast) (fast-star table, doc 10 base variant) (n3) -> verify/replicas (12);
  - no Grid v3 one-off batches (ridge probe, audit, rscale1/p99);
  - output-dir guard on paper1_grid_v5/out_*; resumable from all_models.ecsv.
Usage (node, env as run_v5.sh):  python v5_driver.py --config config_cmc_prod_triax.yaml [--check] [--n1 120 ...]
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(W / "dr4std/grid_v3"))
sys.path.insert(0, str(HERE))
import grid_v3_driver as g3  # noqa: E402
from fast_star_table import FastTerm  # noqa: E402

sys.path.insert(0, str(HERE / "family_c"))
import pfseq  # noqa: E402  (family C: M_BH-dependent dark shape, doc 19)

DU_MIN = 2.0e-5  # > np.isclose(u, p) tolerance (1e-5 * p + 1e-8)


class ParAdapterV5(g3.ParAdapter):
    def __init__(self, config) -> None:
        super().__init__(config)
        self.fixed_pu = {
            p.name.split("-")[0]: float(p.par_value)
            for p in self.parspace
            if p.fixed and p.name.split("-")[0] in ("p", "u") and p.name.endswith("-stars")
        }

    def _qpu(self, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(raw)
        get = lambda k: raw[:, self.qpu_idx[k]] if k in self.qpu_idx else np.full(n, self.fixed_pu[k])  # noqa: E731
        return get("q"), get("p"), get("u")

    def feasible_mask(self, X_u: np.ndarray) -> np.ndarray:
        X_u = np.atleast_2d(X_u)
        ok = np.all((X_u >= 0.0) & (X_u <= 1.0), axis=1)
        q, p, u = self._qpu(self.unit_to_raw(X_u))
        ok &= (q <= p) & (u >= np.maximum(q / self.qobs, p + DU_MIN)) & (u <= np.minimum(p / self.qobs, 1.0))
        for i in np.where(ok)[0]:
            if not self.stars.validate_parset({"q": float(q[i]), "p": float(p[i]), "u": float(u[i])}):
                ok[i] = False
        return ok


def select_joint_batch(gp, adapter, cand, batch_size: int, temp: float, fast: FastTerm):
    """Grid v3 p_GP * sigma_GP with Kriging-Believer downdates, p_GP including the fast-star term."""
    cand_f = adapter.to_gp_features(cand)
    mu_g, sd_g = gp.predict_g(cand_f, full_cov=False)
    mu_dy = gp.inv(mu_g)
    basin_sd = float(np.median(sd_g[np.argsort(mu_dy)[: min(400, len(mu_dy))]]))
    t_eff = max(float(temp), 0.75 * basin_sd)
    log_p = -0.5 * (mu_dy - mu_dy.min()) / t_eff - 0.5 * fast(adapter.unit_to_raw(cand))
    log_p -= log_p.max()
    top = np.argsort(np.exp(np.clip(log_p, -700, 0)) * sd_g)[-min(3000, len(cand)) :]
    C, p_c = cand[top], np.exp(np.clip(log_p[top], -700, 0))
    _, cov = gp.predict_g(cand_f[top], full_cov=True)
    var, chosen, used = np.maximum(1e-12, np.diag(cov).copy()), [], np.zeros(len(C), bool)
    for _ in range(batch_size):
        sc = np.where(used, -1.0, p_c * np.sqrt(var))
        j = int(np.argmax(sc))
        chosen.append(C[j])
        used[j] = True
        col = cov[:, j].copy()
        cov -= np.outer(col, col) / (var[j] + gp.sigma_mc**2)
        var = np.maximum(1e-12, np.diag(cov).copy())
    return np.asarray(chosen), t_eff


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--fast-table", type=Path, default=None, help="default fast_star_table_<family>.npz")
    ap.add_argument("--sigma-mc", type=float, default=2.08, help="doc 04: Grid v3 seed noise")
    ap.add_argument("--basin-cut", type=float, default=2500.0)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--n1", type=int, default=120, help="wave 1 Sobol")
    ap.add_argument("--n2", type=int, default=60, help="wave 2 bulk GP infill")
    ap.add_argument("--n3", type=int, default=96, help="wave 3 joint (bulk + fast-star) GP infill")
    ap.add_argument("--n-verify", type=int, default=12, help="6 blind draws + 6 replicas (0 = skip)")
    ap.add_argument("--t2", type=float, default=60.0)
    ap.add_argument("--t3", type=float, default=20.0)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--check", action="store_true", help="load config + adapter + Sobol + fast table, no models")
    return ap.parse_args()


def check(config, adapter: ParAdapterV5, fast: FastTerm | None, args) -> None:
    stars = config.system.get_unique_triaxial_visible_component()
    sbh = config.system.get_sbh_component()
    print("free:", dict(zip(adapter.names, zip(adapter.lo, adapter.hi, strict=True), strict=True)))
    print("fixed p/u:", adapter.fixed_pu, " qobs:", adapter.qobs)
    print("sbh mge:", type(sbh).__name__, sbh.mge_pot.data.meta.get("comments", ""), len(sbh.mge_pot.data), "Gaussians")
    for k in stars.kinematic_data:
        print(f"  set {k.name:9s} {type(k).__name__:14s} n_ap={k.n_spatial_bins}")
    t0 = time.perf_counter()
    X = adapter.sample_sobol(args.n1, seed=args.seed)
    raw = adapter.unit_to_raw(X)
    q, p, u = adapter._qpu(raw)  # noqa: SLF001
    print(f"Sobol {len(X)} feasible in {time.perf_counter() - t0:.1f}s; min(u-p)={np.min(u - p):.2e}")
    row = adapter.unit_to_row(X[0], 0)
    print("row0:", {k: row[k] for k in adapter.names})
    if fast is not None:
        f = fast(raw)
        print(
            f"fast term on Sobol: min {f.min():.2f} median {np.median(f):.2f} max {f.max():.2f} (vmin {fast.vmin:.2f})"
        )
    print("CHECK OK", args.config)


def main() -> None:
    args = parse_args()
    for k, v in {
        "OMP_PROC_BIND": "false",
        "GOMP_SPINCOUNT": "0",
        "OMP_WAIT_POLICY": "PASSIVE",
        "OMP_NUM_THREADS": "1",
    }.items():
        os.environ[k] = v
    import dynamite as dyn  # noqa: PLC0415

    os.environ["OMP_PROC_BIND"] = "false"
    config = dyn.config_reader.Configuration(
        str(args.config), reset_logging=True, user_logfile=False, reset_existing_output=False
    )
    out_dir = Path(config.settings.io_settings["output_directory"])
    assert "/dr4std/imbh_diag/paper1_grid_v5/out_" in str(out_dir), f"refusing output dir {out_dir}"
    assert config.settings.parameter_space_settings["reuse_orblib_across_ml"] is False
    family = str(args.config.name).split("_")[1]
    if family in pfseq.VARIANTS:
        pfseq.install(config, family)  # before any model is pickled to the orblib workers
    adapter = ParAdapterV5(config)
    ft = args.fast_table or HERE / f"fast_star_table_{family}.npz"
    fast = FastTerm(ft, adapter.names) if ft.exists() else None
    if args.check:
        check(config, adapter, fast, args)
        return
    if args.n3 > 0 and fast is None:
        sys.exit(f"fast-star table missing: {ft} (run fast_star_table.py first)")
    n_target = args.n1 + args.n2 + args.n3 + args.n_verify
    tbl = config.all_models.table
    if len(tbl) and not bool(np.all(np.asarray(tbl["all_done"], bool))):
        g3.run_batch(dyn, config, adapter, np.empty((0, adapter.dim)), int(np.max(tbl["which_iter"])))
    while True:
        X_tr, y_tr = adapter.table_to_xy(config.all_models.table)
        n = len(y_tr)
        if n >= n_target:
            print(f"=== v5 COMPLETE {n}/{n_target} best kinchi2 {np.min(y_tr):.2f} ===", flush=True)
            break
        it = int(np.max(config.all_models.table["which_iter"])) + 1 if len(config.all_models.table) else 0
        t0 = time.perf_counter()
        if n < args.n1:
            batch, phase = adapter.sample_sobol(args.n1, seed=args.seed)[n : n + args.batch_size], "wave1_sobol"
        else:
            gp = g3.LinLogFixedNoiseGP(sigma_mc=args.sigma_mc, basin_cut=args.basin_cut)
            gp.fit(adapter.to_gp_features(X_tr), y_tr)
            cand = g3.build_candidate_pool(adapter, X_tr, y_tr, seed=args.seed + it)
            if n < args.n1 + args.n2:
                batch, t = g3.select_gp_weighted_sobol_batch(gp, adapter, cand, args.batch_size, temp=args.t2)
                phase = f"wave2_bulk_T{t:.0f}"
            elif n < args.n1 + args.n2 + args.n3:
                batch, t = select_joint_batch(gp, adapter, cand, args.batch_size, args.t3, fast)
                phase = f"wave3_joint_T{t:.0f}"
            else:
                batch = g3.select_verify_and_replicas(gp, adapter, X_tr, y_tr, out_dir, args.t3, seed=args.seed + 500)
                phase = "verify_replicas"
        mbh = adapter.raw_to_phys(adapter.unit_to_raw(batch))[:, adapter.names.index("m-bh")]
        print(
            f"[iter {it}] {phase}: {len(batch)} models, n_done {n}, M_BH {np.round(mbh).astype(int).tolist()}",
            flush=True,
        )
        g3.run_batch(dyn, config, adapter, batch, which_iter=it)
        print(f"[iter {it}] finished in {(time.perf_counter() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
