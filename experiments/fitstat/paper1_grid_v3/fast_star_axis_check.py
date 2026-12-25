"""Size of the axis-averaged-potential approximation in the fast-star term.

For a triaxial body the potential at radius r lies between its values along the intrinsic axes, so each star's
escape speed is bracketed by the min/max over the x, y, z axes. We compare -2 ln P_bound from the axis average
with the two brackets (each star at its own least/most bound axis) for the families' best-fit potentials.
"""

import json
from pathlib import Path

import numpy as np
from fast_star_bounds import G26_OFFSET, eval_vesc_triaxial, log_p_bound_per_star
from fast_star_per_model import load_inputs

MBH = [100.0, 3000.0, 10000.0, 14000.0, 18000.0, 22000.0, 26000.0, 32000.0, 36000.0]
SPECS = {
    "cored": {"mscale_sbh": 2.526, "rscale_sbh": 2.1, "ml": 2.16, "q": 0.42, "p": 0.99},
    "compact": {"mscale_sbh": 5.5, "rscale_sbh": 1.0, "ml": 2.2, "q": 0.42, "p": 0.99},
}


def m2lnp(ve: np.ndarray, stars: dict) -> float:
    return -2.0 * float(np.sum(log_p_bound_per_star(ve, stars["v2d"], stars["e2d"], stars["vlos"], stars["elos"])))


def main() -> None:
    stars, mges = load_inputs()
    r = np.hypot(stars["dx"] - G26_OFFSET[0], stars["dy"] - G26_OFFSET[1])
    out: dict = {}
    for fam, sp in SPECS.items():
        si, ss, sq = mges["stars"]
        di, dsig, dq = mges[fam]
        rows = []
        for mbh in MBH:
            ve = {
                ax: eval_vesc_triaxial(
                    r,
                    mge_i=si,
                    mge_sigma=ss,
                    mge_q=sq,
                    sbh_i=di,
                    sbh_sigma=dsig,
                    sbh_q=dq,
                    mbh=mbh,
                    mscale=sp["mscale_sbh"],
                    rscale=sp["rscale_sbh"],
                    ml=sp["ml"],
                    q_intr=sp["q"],
                    p_intr=sp["p"],
                    axis=ax,
                )  # fmt: skip
                for ax in (None, "x", "y", "z")
            }
            axes = np.vstack([ve["x"], ve["y"], ve["z"]])
            row = {"m_bh": mbh, "avg": m2lnp(ve[None], stars), "least_bound": m2lnp(axes.min(0), stars),
                   "most_bound": m2lnp(axes.max(0), stars),
                   "max_rel_vesc_spread": float(np.max((axes.max(0) - axes.min(0)) / ve[None]))}  # fmt: skip
            rows.append(row)
            print(f"{fam:8s} {mbh:7.0f} avg={row['avg']:9.2f} [{row['most_bound']:9.2f}, {row['least_bound']:9.2f}] "
                  f"vesc spread {100 * row['max_rel_vesc_spread']:.2f}%")  # fmt: skip
        out[fam] = rows
    (Path(__file__).parent / "data/fast_star_axis_check.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
