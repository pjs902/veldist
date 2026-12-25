#!/usr/bin/env python3
"""Doc 24, test A11: smallest central dark mass that binds the seven fast stars, as a function of its Plummer radius a.

Uses fast_star_bounds.py (paper1_grid_v3): stars + remnants of a Grid v3 model, tidal truncation, log P(bound) per star.
The table also lists H-L, which are not used. Stars sit at their projected radius (z = 0), which gives the lowest mass. M_min: -2 sum ln P = 9.
swap: the same for the IMBH model with fewer remnants (mscale), and the dark mass (remnants + cluster) inside 10, 30, 100" against the model itself (test A12).
Usage: faststar_size.py DATA_DIR [swap]   (paper1_plot_bundle_372_exact_ll.npz, paper1_bench_moments.npz)
"""
import sys
from pathlib import Path

import fast_star_bounds as B
import numpy as np
from scipy.special import erf

# arcsec from AvdM10; Goold+26 chose theirs to give the lowest mass
CENTRES = {"AvdM10": (0, 0), "HB26": (0.05, 0.44), "Goold+26 lowest mass": B.G26_OFFSET}
MODELS = {"imbh": (4.0607, 1.3734, 2.5221, 0.4371, 0.9748), "null": (6.5231, 1.4477, 2.4468, 0.4477, 0.9754)}  # mscale rscale ml q p


def main(data):
    f, b = (dict(np.load(data / n)) for n in ("paper1_plot_bundle_372_exact_ll.npz", "paper1_bench_moments.npz"))
    s = B.D_REF_PC / 1000 / B.FAST_DIST_KPC
    dx, dy, lab = f["fs_dx_arcsec"], f["fs_dy_arcsec"], f["fs_label"].astype(str)
    seven = np.isin(lab, list("ABCDEFG"))
    obs = [np.asarray(x, float) for x in (f["fs_v2d"] * s, f["fs_v2d_err"] * s, f["fs_vlos"], f["fs_vlos_err"])]
    unit = 2 * np.pi * (b["sbh_I"] * b["sbh_q"] * (b["sbh_sigma"] * B.PC_PER_ARCSEC) ** 2).sum()
    print("stars: v2D", dict(zip(lab[seven], obs[0][seven].round(1))), "R", np.hypot(dx, dy)[seven].round(2), "v_los", obs[2][seven].round(1), "remnant template mass", round(unit), "(CMC template: 4.68e4)")
    for name, (ms, rs, ml, q, p) in MODELS.items():
        for centre, (cx, cy) in CENTRES.items():
            r = np.hypot(dx - cx, dy - cy)
            v2 = B.eval_vesc_triaxial(r, mge_i=f["mge_I"], mge_sigma=f["mge_sigma"], mge_q=f["mge_q"], sbh_i=b["sbh_I"], sbh_sigma=b["sbh_sigma"],
                                      sbh_q=b["sbh_q"], mbh=0.0, mscale=ms, rscale=rs, ml=ml, q_intr=q, p_intr=p) ** 2
            for keep, m in {"all 7": np.ones(len(r), bool), "without A": lab != "A", "without C": lab != "C", "without A, C": ~np.isin(lab, ["A", "C"])}.items():
                m = m & seven
                out = []
                for a in (0.01, 1.0, 2.0, 4.0, 7.5):
                    # lowest crossing on a 1% mass grid: the 256-point line-of-sight integral is too coarse at v_esc >> 300 km/s
                    for mmin in 10 ** np.arange(2, 6.3, 0.0043):
                        ve = np.sqrt(v2 + 2 * B.G_KMS * mmin * (1 / (np.hypot(r, a) * B.PC_PER_ARCSEC) - 1 / (B.R_TIDAL_DEFAULT * B.PC_PER_ARCSEC)))
                        if -2 * B.log_p_bound_per_star(ve[m], *(o[m] for o in obs)).sum() <= 9:
                            break
                    else:
                        mmin = np.nan
                    out.append(f'{a:g}": {mmin:.3g} ({mmin * (100 / (100 + a * a)) ** 1.5:.3g})')
                print(f"{name} {centre} {keep}: M_min total (inside 10 arcsec)  " + "  ".join(out), flush=True)


def swap(data):
    f, b = (dict(np.load(data / n)) for n in ("paper1_plot_bundle_372_exact_ll.npz", "paper1_bench_moments.npz"))
    s = B.D_REF_PC / 1000 / B.FAST_DIST_KPC
    k = np.isin(f["fs_label"].astype(str), list("ABCDEFG"))
    obs = [np.asarray(x, float)[k] for x in (f["fs_v2d"] * s, f["fs_v2d_err"] * s, f["fs_vlos"], f["fs_vlos_err"])]
    _, rs, ml, q, p = MODELS["imbh"]
    mass = 2 * np.pi * b["sbh_I"] * b["sbh_q"] * (b["sbh_sigma"] * B.PC_PER_ARCSEC) ** 2
    rad = np.array([10.0, 30.0, 100.0])
    x = rad[:, None] / (np.sqrt(2) * b["sbh_sigma"] * rs)
    enc = (mass * (erf(x) - 2 * x / np.sqrt(np.pi) * np.exp(-(x**2)))).sum(1)
    print("truth: dark mass inside 10, 30, 100 arcsec", (MODELS["imbh"][0] * enc + 38649).round(-2))
    for centre, (cx, cy) in CENTRES.items():
        r = np.hypot(f["fs_dx_arcsec"] - cx, f["fs_dy_arcsec"] - cy)[k]
        for a in (1.0, 2.0, 4.0, 7.5):
            for ms in (0.0, 0.5, 1.0, 2.0, 3.0, 4.0607):
                v2 = B.eval_vesc_triaxial(r, mge_i=f["mge_I"], mge_sigma=f["mge_sigma"], mge_q=f["mge_q"], sbh_i=b["sbh_I"], sbh_sigma=b["sbh_sigma"],
                                          sbh_q=b["sbh_q"], mbh=0.0, mscale=ms, rscale=rs, ml=ml, q_intr=q, p_intr=p) ** 2
                for m in 10 ** np.arange(3, 6.3, 0.0043):
                    ve = np.sqrt(v2 + 2 * B.G_KMS * m * (1 / (np.hypot(r, a) * B.PC_PER_ARCSEC) - 1 / (B.R_TIDAL_DEFAULT * B.PC_PER_ARCSEC)))
                    if -2 * B.log_p_bound_per_star(ve, *obs).sum() <= 9:
                        break
                print(f"{centre} a={a:g} mscale={ms:g} M_min={m:.3g} dark inside 10, 30, 100:", (ms * enc + m * (rad**2 / (rad**2 + a * a)) ** 1.5).round(-2), flush=True)


if __name__ == "__main__":
    (swap if "swap" in sys.argv else main)(Path(sys.argv[1]))
