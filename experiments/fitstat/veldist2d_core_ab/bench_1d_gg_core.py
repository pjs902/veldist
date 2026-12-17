"""Fast 1D synthetic verification of prior='gg_core' vs prior='gaussian_core'.

Evaluates 4 realistic 1D LOSVD truths (N = 150 stars matching MUSE median N = 146,
21 bins over [-70, +70] km/s, measurement errors 1.5-4.0 km/s, 6 MC reps each,
4 NUTS chains at target_accept_prob=0.95):
  1. gaussian     : pure Gaussian (K_1D = 3.00)
  2. skew_normal  : skew-normal alpha = 3.0 (K_1D ~ 3.18, genuine skewness)
  3. king_platy   : truncated King-like (1 - v^2/v_esc^2)^2, v_esc = 48 km/s (K_1D ~ 2.33)
  4. student_t    : heavy-tailed Student-t nu = 5 (K_1D ~ 4.5)

Outputs:
  experiments/fitstat/veldist2d_core_ab/bench_1d_results.json
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import jax

jax.config.update("jax_enable_x64", True)  # noqa: FBT003

import jax.numpy as jnp
import numpy as np
from numpy.polynomial.legendre import leggauss
from numpyro.diagnostics import split_gelman_rubin
from numpyro.infer import MCMC, NUTS
from scipy.stats import norm, skewnorm, t as student_t

from veldist.veldist import (
    _cell_mass_correction,
    model_gaussian_core,
    model_gg_core,
    precompute_design_matrix,
)

THIS_DIR = Path(__file__).resolve().parent


def _pdf_gaussian(v: np.ndarray) -> np.ndarray:
    return norm.pdf(v, loc=0.0, scale=18.0)


def _pdf_skew_normal(v: np.ndarray) -> np.ndarray:
    # Zero-mean, ~18 km/s std skew-normal (alpha = 3.0)
    a = 3.0
    delta = a / np.sqrt(1.0 + a**2)
    scale = 18.0 / np.sqrt(1.0 - 2.0 * delta**2 / np.pi)
    loc = -scale * delta * np.sqrt(2.0 / np.pi)
    return skewnorm.pdf(v, a, loc=loc, scale=scale)


def _pdf_king_platy(v: np.ndarray) -> np.ndarray:
    v_esc = 48.0
    return np.where(np.abs(v) < v_esc, np.maximum(1.0 - (v / v_esc) ** 2, 0.0) ** 2.0, 0.0)


def _pdf_student_t(v: np.ndarray) -> np.ndarray:
    # nu = 5 truncated to grid [-70, 70] -> K_1D ~ 4.5
    return student_t.pdf(v, df=5.0, loc=0.0, scale=12.5)


TRUTHS = {
    "gaussian": _pdf_gaussian,
    "skew_normal": _pdf_skew_normal,
    "king_platy": _pdf_king_platy,
    "student_t": _pdf_student_t,
}


def exact_bin_masses_1d(pdf_fn, edges: np.ndarray, n_gl: int = 12) -> np.ndarray:
    nodes, weights = leggauss(n_gl)
    masses = np.zeros(len(edges) - 1, dtype=np.float64)
    for j in range(len(edges) - 1):
        pts = 0.5 * (edges[j] + edges[j + 1]) + 0.5 * (edges[j + 1] - edges[j]) * nodes
        masses[j] = float(np.sum(weights * pdf_fn(pts)))
    return masses / float(masses.sum())


def sample_1d_stars(pdf_fn, n_stars: int, rng: np.random.Generator, vmax: float = 70.0) -> tuple[np.ndarray, np.ndarray]:
    g = np.linspace(-vmax, vmax, 2001)
    p_max = float(np.max(pdf_fn(g))) * 1.05
    pts = []
    n_have = 0
    while n_have < n_stars:
        cand = rng.uniform(-vmax, vmax, size=max(4000, n_stars * 10))
        keep = rng.uniform(0.0, p_max, size=len(cand)) < pdf_fn(cand)
        if np.any(keep):
            pts.append(cand[keep])
            n_have += int(np.sum(keep))
    v_true = np.concatenate(pts)[:n_stars]
    err = rng.uniform(1.5, 4.0, size=n_stars)
    v_obs = np.clip(v_true + rng.normal(0.0, err), -(vmax - 0.1), vmax - 0.1)
    return v_obs, err


def moments_1d(h: np.ndarray, centers: np.ndarray) -> dict[str, float]:
    h = h / max(float(h.sum()), 1e-30)
    mu = float(h @ centers)
    dv = centers - mu
    var = float(h @ (dv**2))
    sig = float(np.sqrt(max(var, 1e-30)))
    skew = float((h @ (dv**3)) / max(sig**3, 1e-30))
    kurt = float((h @ (dv**4)) / max(var**2, 1e-30))
    return {"mean": mu, "sigma": sig, "skew": skew, "kurt": kurt}


def _fit_one(
    mat: np.ndarray,
    centers: np.ndarray,
    width: float,
    prior: str,
    seed: int,
    num_warmup: int = 500,
    num_samples: int = 1000,
    num_chains: int = 4,
) -> dict[str, Any]:
    model_fn = model_gg_core if prior == "gg_core" else model_gaussian_core
    kernel = NUTS(model_fn, target_accept_prob=0.95, dense_mass=True)
    mcmc = MCMC(
        kernel,
        num_warmup=num_warmup,
        num_samples=num_samples,
        num_chains=num_chains,
        chain_method="sequential",
        progress_bar=False,
    )
    with contextlib.redirect_stdout(io.StringIO()):
        mcmc.run(
            jax.random.PRNGKey(seed),
            matrix=jnp.asarray(mat),
            n_bins=len(centers),
            centers=jnp.asarray(centers),
            bin_width=float(width),
            extra_fields=("diverging",),
        )
    draws_grouped = mcmc.get_samples(group_by_chain=True)
    pdf_chains = np.asarray(draws_grouped["intrinsic_pdf"], dtype=np.float64)
    r_hat_pdf = np.asarray(split_gelman_rubin(pdf_chains))
    max_rhat = float(np.nanmax(r_hat_pdf))
    n_div = int(np.sum(np.asarray(mcmc.get_extra_fields()["diverging"])))

    draws_flat = pdf_chains.reshape(-1, len(centers))
    draws_corr = _cell_mass_correction(draws_flat, (len(centers),))
    h_med = np.percentile(draws_corr, 50, axis=0)
    h_med /= float(h_med.sum())
    beta_med = float(np.median(np.asarray(draws_grouped["beta"]))) if "beta" in draws_grouped else 1.0
    return {"h_med": h_med, "max_rhat": max_rhat, "n_div": n_div, "beta_med": beta_med}


def _run_truth(truth_name: str, n_rep: int, n_stars: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    edges = np.linspace(-70.0, 70.0, 22)
    centers = 0.5 * (edges[:-1] + edges[1:])
    width = float(edges[1] - edges[0])
    pdf_fn = TRUTHS[truth_name]
    h_true = exact_bin_masses_1d(pdf_fn, edges)
    mom_true = moments_1d(h_true, centers)

    base = {"gaussian": 100, "skew_normal": 200, "king_platy": 300, "student_t": 400}[truth_name]
    out: dict[str, list[dict[str, float]]] = {"gaussian_core": [], "gg_core": []}
    for rep in range(n_rep):
        rng = np.random.default_rng(base + rep * 17)
        vel, err = sample_1d_stars(pdf_fn, n_stars, rng)
        mat = np.asarray(precompute_design_matrix(vel, err, centers, bin_width=width), dtype=np.float64)
        for prior in ("gaussian_core", "gg_core"):
            res = _fit_one(mat, centers, width, prior, seed=base + rep * 31 + (1 if prior == "gg_core" else 0))
            h = res["h_med"]
            mom = moments_1d(h, centers)
            l2 = float(np.sqrt(np.sum((h - h_true) ** 2)))
            pos = h_true > 1e-15
            kl_2n = float(2.0 * n_stars * np.sum(h_true[pos] * np.log(h_true[pos] / np.maximum(h[pos], 1e-30))))
            out[prior].append(
                {
                    "l2": l2,
                    "kl_2n": kl_2n,
                    "kurt": mom["kurt"],
                    "dkurt": mom["kurt"] - mom_true["kurt"],
                    "dsig": mom["sigma"] - mom_true["sigma"],
                    "dskew": mom["skew"] - mom_true["skew"],
                    "max_rhat": res["max_rhat"],
                    "n_div": float(res["n_div"]),
                    "beta_med": res["beta_med"],
                }
            )

    summary = {}
    for prior, lst in out.items():
        summary[prior] = {
            "l2_mean": round(float(np.mean([r["l2"] for r in lst])), 4),
            "kl_2n_mean": round(float(np.mean([r["kl_2n"] for r in lst])), 2),
            "kurt_mean": round(float(np.mean([r["kurt"] for r in lst])), 3),
            "dkurt_mean": round(float(np.mean([r["dkurt"] for r in lst])), 3),
            "dsig_mean": round(float(np.mean([r["dsig"] for r in lst])), 3),
            "dskew_mean": round(float(np.mean([r["dskew"] for r in lst])), 3),
            "max_rhat_worst": round(float(np.max([r["max_rhat"] for r in lst])), 4),
            "total_divs": int(sum(r["n_div"] for r in lst)),
            "beta_med": round(float(np.median([r["beta_med"] for r in lst])), 3),
        }
    return {
        "truth": truth_name,
        "true_moments": {k: round(v, 3) for k, v in mom_true.items()},
        "summary": summary,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    t0 = time.perf_counter()
    results = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(_run_truth, name, 6, 150): name for name in TRUTHS}
        for fut in as_completed(futs):
            r = fut.result()
            results[r["truth"]] = r

    out_path = THIS_DIR / "bench_1d_results.json"
    out_path.write_text(json.dumps({"elapsed_s": round(time.perf_counter() - t0, 1), "truths": results}, indent=2))
    print("\n================ 1D SYNTHETIC BENCHMARK (N=150, 21 bins, 6 reps, 4 chains) ================")
    print(f"{'truth':13s} {'K_tr':>5s} | {'prior':13s} {'L2':>7s} {'2N*KL':>6s} {'K_hat':>6s} {'dK':>7s} {'dsig':>6s} {'dskew':>6s} {'beta':>5s} {'rhat':>6s} {'divs':>4s}")
    for name in ("gaussian", "skew_normal", "king_platy", "student_t"):
        r = results[name]
        kt = r["true_moments"]["kurt"]
        for prior in ("gaussian_core", "gg_core"):
            s = r["summary"][prior]
            print(
                f"{name:13s} {kt:5.2f} | {prior:13s} {s['l2_mean']:7.4f} {s['kl_2n_mean']:6.2f} "
                f"{s['kurt_mean']:6.3f} {s['dkurt_mean']:+7.3f} {s['dsig_mean']:+6.2f} "
                f"{s['dskew_mean']:+6.3f} {s['beta_med']:5.2f} {s['max_rhat_worst']:6.4f} {s['total_divs']:4d}"
            )
    print(f"\nWrote {out_path} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
