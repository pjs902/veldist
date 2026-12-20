"""Fast-star -2 ln P_bound evaluated directly in each grid model's own potential (no anchor-curve interpolation).

Every model in grid_v4_exact_master_bundle.json gets its own (family dark MGE, M_BH, mscale, rscale, ml, q, p).
Values are absolute -2 ln P (not min-normalised), so they add directly to the bulk -2 ln L of the same model.
"""

import json
from pathlib import Path

import numpy as np
from astropy.table import Table
from fast_star_bounds import (
    _Z_GRID,
    _Z_LOG_W,
    D_REF_PC,
    FAST_DIST_KPC,
    G26_OFFSET,
    eval_vesc_triaxial,
    log_p_bound_per_star,
)
from scipy.special import logsumexp

DATA = Path(__file__).parent / "data"
DARK = {"cored": "mge_dark_cored.ecsv", "compact": "mge_sbh_cmc5e3.ecsv"}


def load_inputs() -> tuple[dict, dict]:
    with np.load(DATA / "paper1_plot_bundle_372_exact_ll.npz", allow_pickle=False) as f:
        b = {k: np.asarray(f[k]) for k in f.files}
    ds = (D_REF_PC / 1000.0) / FAST_DIST_KPC
    stars = {
        "dx": b["fs_dx_arcsec"].astype(float),
        "dy": b["fs_dy_arcsec"].astype(float),
        "v2d": b["fs_v2d"].astype(float) * ds,
        "e2d": b["fs_v2d_err"].astype(float) * ds,
        "vlos": b["fs_vlos"].astype(float),
        "elos": b["fs_vlos_err"].astype(float),
    }
    mges = {"stars": (b["mge_I"], b["mge_sigma"], b["mge_q"])}
    for fam, fn in DARK.items():
        t = Table.read(DATA / fn, format="ascii.ecsv")
        mges[fam] = (np.asarray(t["I"], float), np.asarray(t["sigma"], float), np.asarray(t["q"], float))
    return stars, mges


def m2lnp_variants(spec: dict, family: str, stars: dict, mges: dict, only: str | None = None) -> dict[str, float]:
    """Absolute -2 ln P per variant; `only` computes a single variant (same value as in the full call)."""
    si, ss, sq = mges["stars"]
    di, dsig, dq = mges[family]

    def vesc(r: np.ndarray) -> np.ndarray:
        return eval_vesc_triaxial(
            r, mge_i=si, mge_sigma=ss, mge_q=sq, sbh_i=di, sbh_sigma=dsig, sbh_q=dq,
            mbh=float(spec["m_bh"]), mscale=float(spec["mscale_sbh"]), rscale=float(spec["rscale_sbh"]),
            ml=float(spec["ml"]), q_intr=float(spec["q"]), p_intr=float(spec["p"]),
        )  # fmt: skip

    v = (stars["v2d"], stars["e2d"], stars["vlos"], stars["elos"])
    r_g26 = np.hypot(stars["dx"] - G26_OFFSET[0], stars["dy"] - G26_OFFSET[1])
    r_avdm = np.hypot(stars["dx"], stars["dy"])
    sigma_z = float(np.sqrt(0.5 * np.mean(r_g26**2)))

    def zmarg(r3d: np.ndarray, log_w: np.ndarray) -> float:
        lp = np.array([log_p_bound_per_star(vesc(row), *v) for row in r3d])
        return -2.0 * float(np.sum(logsumexp(lp + log_w, axis=0)))

    r_gauss = np.hypot(r_g26[None, :], (_Z_GRID * sigma_z)[:, None])
    z_bw = np.linspace(-5.0, 5.0, 201)
    r_bw = np.hypot(r_g26[None, :], z_bw[:, None])
    log_w_bw = -0.875 * np.log(r_bw**2)  # Bahcall-Wolf gamma = 7/4
    log_w_bw -= logsumexp(log_w_bw, axis=0, keepdims=True)
    todo = {
        "g26_z0": lambda: -2.0 * float(np.sum(log_p_bound_per_star(vesc(r_g26), *v))),
        "g26_zmarg": lambda: zmarg(r_gauss, _Z_LOG_W[:, None]),
        "g26_bw_cusp": lambda: zmarg(r_bw, log_w_bw),
        "avdm_z0": lambda: -2.0 * float(np.sum(log_p_bound_per_star(vesc(r_avdm), *v))),
    }
    return {k: fn() for k, fn in todo.items() if only in (None, k)}


def main() -> None:
    stars, mges = load_inputs()
    models = json.loads((DATA / "grid_v4_exact_master_bundle.json").read_text())["models"]
    out = {f"{m['family']}/{m['id']}": m2lnp_variants(m["spec"], m["family"], stars, mges) for m in models}
    (DATA / "fast_star_per_model.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {len(out)} models")


if __name__ == "__main__":
    main()
