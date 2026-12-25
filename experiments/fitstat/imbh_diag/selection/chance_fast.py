"""Doc 25, R1-10 (fixed per doc 26, check-D): chance-selection test for the fast stars at R < 3".

Reads selection_sample.parquet (selection_vs_velocity.py) and joins F606W/F814W photometry and raw/corrected
proper motions from the local oMEGACat FITS files via common.load(). Applies the Haeberle+24 quality cuts,
a running-median F606W - F814W main-sequence colour cut (|delta colour| < 2 robust widths), and the 3-sigma
above 62 km/s rule, for both corrected and raw proper motions at 5.43 kpc (Haeberle+24 distance).
Expected number: stars passing the same cuts at 10-30", scaled by area or passing-star count, whichever is
larger, with counting error (gamma-Poisson / negative binomial). Usage: uv run --with pandas --with pyarrow python chance_fast.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.table import Table
from scipy.stats import nbinom

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402

FITS_DIR = Path(C.AST).parent
V_CUT, R_IN, R_OUT = 62.0, 10.0, 30.0
KMS_543 = 4.74047 * 5.43
CMD_WIDTHS = 2.0


def load_sample() -> pd.DataFrame:
    """Align selection_sample.parquet with F606W/F814W photometry and raw/corrected proper motions."""
    d = C.load()
    sel = d["sel"]
    idx = sel[np.isfinite(d["v"][sel])]
    pq = pd.read_parquet(HERE / "selection_sample.parquet").copy()
    assert np.array_equal(d["id"][idx], pq["id"].to_numpy()), "selection_sample.parquet misaligned with astrometry.fits"

    t6 = Table.read(FITS_DIR / "F606W_photometry.fits", memmap=True)
    t8 = Table.read(FITS_DIR / "F814W_photometry.fits", memmap=True)
    f6 = np.asarray(t6["corrected_mag"], dtype=np.float64)[idx]
    f8 = np.asarray(t8["corrected_mag"], dtype=np.float64)[idx]

    pm_r1, pm_r2 = d["pmra_raw"][idx], d["pmdec_raw"][idx]
    pm_c1, pm_c2 = d["pmra"][idx], d["pmdec"][idx]
    ex, ey = d["ex"][idx], d["ey"][idx]
    exc, eyc = d["ex_corr"][idx], d["ey_corr"][idx]
    vr = np.hypot(pm_r1, pm_r2) * KMS_543
    vc = np.hypot(pm_c1, pm_c2) * KMS_543
    er_r = np.hypot(pm_r1 * ex, pm_r2 * ey) / np.maximum(np.hypot(pm_r1, pm_r2), 1e-12) * KMS_543
    er_c = np.hypot(pm_c1 * exc, pm_c2 * eyc) / np.maximum(np.hypot(pm_c1, pm_c2), 1e-12) * KMS_543

    pq["f606w"] = f6
    pq["f814w"] = f8
    pq["col"] = f6 - f8
    pq["v_raw"] = vr
    pq["v_corr"] = vc
    pq["verr_raw"] = er_r
    pq["verr_corr"] = er_c
    return pq


def cmd_mask(df: pd.DataFrame, base: np.ndarray, n_widths: float = CMD_WIDTHS) -> np.ndarray:
    """Running-median F606W - F814W main-sequence ridge within n_widths robust (16-84%) half-widths."""
    edges = np.arange(15.0, 25.6, 0.35)
    centres = 0.5 * (edges[1:] + edges[:-1])
    f6 = df["f606w"].to_numpy(float)
    col = df["col"].to_numpy(float)
    ok_base = base & np.isfinite(col) & np.isfinite(f6)

    meds, wids = [], []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        x = col[ok_base & (f6 >= lo) & (f6 < hi)]
        if len(x) > 5:
            meds.append(float(np.median(x)))
            wids.append(float(np.diff(np.percentile(x, [16, 84]))[0] / 2.0))
        else:
            meds.append(np.nan)
            wids.append(np.nan)
    med_arr, wid_arr = np.asarray(meds), np.asarray(wids)
    good = np.isfinite(med_arr) & (wid_arr > 0)
    dv = np.abs(col - np.interp(f6, centres[good], med_arr[good])) / np.interp(f6, centres[good], wid_arr[good])
    return np.isfinite(dv) & (dv < n_widths)


def report_cut(df: pd.DataFrame, base: np.ndarray, fast: np.ndarray, name: str, radii: tuple[int, ...]) -> None:
    """Print background rate (10-30 arcsec), expected strays, P(>=1 stray), and gamma-Poisson p-value."""
    s = df[base]
    f = fast[base]
    r_arr = s["R"].to_numpy(float)
    out_mask = (r_arr >= R_IN) & (r_arr < R_OUT)
    b = int(f[out_mask].sum())
    n_out = int(out_mask.sum())
    area_out = np.pi * (R_OUT**2 - R_IN**2)
    rate = b / area_out
    rate_err = np.sqrt(b) / area_out
    for r in radii:
        in_mask = r_arr < r
        n = int(f[in_mask].sum())
        n_in = int(in_mask.sum())
        scale_area = r**2 / (R_OUT**2 - R_IN**2)
        scale = max(scale_area, n_in / max(n_out, 1))
        exp_area = rate * np.pi * r**2
        exp_max = scale * b
        p_chance = float(nbinom.sf(n - 1, b + 1, 1.0 / (1.0 + scale)))
        p_stray = float(1.0 - np.exp(-exp_area))
        print(
            f'{name:40s} R<{r}": {n:2d}/{n_in:4d} fast; 10-30": {b:2d}/{n_out:5d} '
            f"(rate {rate:.4f}+-{rate_err:.4f}/arcsec2); exp {exp_area:.2f} (max-scale {exp_max:.2f}), "
            f"P(>=1 stray) {p_stray:.2f}, p_excess {p_chance:.2g}"
        )


def main() -> None:
    assert np.isclose(nbinom.sf(0, 1, 0.5), 0.5)
    df = load_sample()
    qa = df["c_Haeberle qa (all)"].to_numpy(bool)
    hq = df["c_HQ (selection_hq_astrometry)"].to_numpy(bool)
    cmd = cmd_mask(df, qa)

    cuts = [
        ("Haeberle QA, corr, >62 (old)", qa, df["v_corr"].to_numpy() > V_CUT, (3,)),
        ("Haeberle QA + CMD, corr, >62", qa & cmd, df["v_corr"].to_numpy() > V_CUT, (3,)),
        (
            "Haeberle QA + CMD, corr, >62 by 3sig",
            qa & cmd,
            (df["v_corr"] - 3.0 * df["verr_corr"]).to_numpy() > V_CUT,
            (1, 2, 3, 4, 5),
        ),
        ("Haeberle QA + CMD, raw, >62", qa & cmd, df["v_raw"].to_numpy() > V_CUT, (3,)),
        (
            "Haeberle QA + CMD, raw, >62 by 3sig",
            qa & cmd,
            (df["v_raw"] - 3.0 * df["verr_raw"]).to_numpy() > V_CUT,
            (1, 2, 3, 4, 5),
        ),
        ("our HQ + CMD, corr, >62 by 3sig", hq & cmd, (df["v_corr"] - 3.0 * df["verr_corr"]).to_numpy() > V_CUT, (3,)),
    ]
    for name, base, fast, radii in cuts:
        report_cut(df, base, fast, name, radii)

    fast_inner = df[qa & (df["v_corr"] > V_CUT) & (df["R"] < 5.0)].sort_values("R")
    print('\nFast stars at R < 5" (Haeberle QA, corrected > 62 km/s at 5.43 kpc):')
    cols = ["id", "R", "v_corr", "verr_corr", "v_raw", "verr_raw", "f606w", "f814w"]
    print(fast_inner[cols].to_string(index=False))


if __name__ == "__main__":
    main()
