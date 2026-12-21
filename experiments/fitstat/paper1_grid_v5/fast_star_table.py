#!/usr/bin/env python3
"""Fast-star -2 ln L (doc 10) tabulated per dark family, plus the interpolator the v5 driver and pocoMC use.

The term depends on the potential through M_BH, ml, mscale, rscale (q, p enter only via the axis-averaged stellar
potential, 0.03% effect, doc 10), so it is tabulated on log10 M_BH x ml x log10 mscale x log10 rscale at q = 0.42,
p = 0.99 and interpolated linearly. Variants (doc 10 baseline + its systematic range):
  base  : df uniform, selection on (v_cut), cusp tracer gamma 1.5, AvdM10 centre sigma 0.5"   (recommended)
  mge   : as base, luminous-MGE tracer (no upper limit; doc 10 table c)
  flat  : as base, centre flat +-2"
Stored value: terms["joint_sel"] (boundness x accelerations, selection-conditioned, centre-marginalised).
Usage (node): ENV_mkl python fast_star_table.py --family cmc [--workers 32]   (~9k models x 3 variants, ~1 s each)
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "family_c"))
import pfseq  # noqa: E402  (family C: dark MGE rebuilt at each M_BH)

VARIANTS = {
    "base": {"df": "uniform", "tracer": "cusp", "gamma": 1.5, "centre_sigma": 0.5},
    "mge": {"df": "uniform", "tracer": "mge", "centre_sigma": 0.5},
    "flat": {"df": "uniform", "tracer": "cusp", "gamma": 1.5, "centre_sigma": None},
}
AXES = ("m-bh", "ml", "mscale-sbh", "rscale-sbh")  # raw (log10 where the DYNAMITE parameter is logarithmic)
N_AX = (31, 6, 7, 7)
Q_REF, P_REF = 0.42, 0.99
_G: dict = {}


def _import_lik():
    sys.path.insert(0, str(HERE / "deps"))  # fast_star_lik.py + fast_star_bounds.py + fast_star_per_model.py (copies)
    import fast_star_lik as fsl  # noqa: PLC0415

    return fsl


def load_mges(family: str) -> dict:
    from astropy.table import Table  # noqa: PLC0415

    sys.path.insert(0, str(HERE))
    from make_configs import FAMILIES, PACKS  # noqa: PLC0415

    def tri(p: Path) -> tuple:
        t = Table.read(p, format="ascii.ecsv")
        return tuple(np.asarray(t[k], float) for k in ("I", "sigma", "q"))

    mge, src, ms_rng, rs_rng = FAMILIES[family]
    return {"stars": tri(PACKS["prod"] / "mge.ecsv"), family: tri(src / mge), "_ranges": (ms_rng, rs_rng)}


def _one(args: tuple) -> list[float]:
    fsl, mges, family = _G["fsl"], _G["mges"], _G["family"]
    lm, ml, lms, lrs = args
    row = {
        "m_bh": 10.0**lm,
        "ml": ml,
        "mscale_sbh": 10.0**lms,
        "rscale_sbh": 10.0**lrs,
        "q": Q_REF,
        "p": P_REF,
        "family": family,
    }
    mges = pfseq.mges_for(mges, family, row["m_bh"])
    out = []
    for cfg in VARIANTS.values():
        r = fsl.fast_star_m2lnl(row, mges=mges, v_cut=fsl.V_CUT, **cfg)
        out.append(r["terms"]["joint_sel"])
    return out


def build(family: str, workers: int, out: Path, n_ax: tuple[int, ...] = N_AX) -> None:
    mges = load_mges(family)
    ms_rng, rs_rng = mges.pop("_ranges")
    axes = [
        np.linspace(2.0, 5.0, n_ax[0]),
        np.linspace(2.1, 3.4, n_ax[1]),
        np.linspace(*ms_rng, n_ax[2]),
        np.linspace(*rs_rng, n_ax[3]),
    ]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 4)
    _G.update(fsl=_import_lik(), mges=mges, family=family)
    import multiprocessing as mp  # noqa: PLC0415

    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as ex:
        vals = np.array(list(ex.map(_one, map(tuple, grid), chunksize=16)))
    shape = tuple(len(a) for a in axes)
    np.savez(
        out,
        axes_names=np.array(AXES),
        **{f"axis{i}": a for i, a in enumerate(axes)},
        variants=np.array(list(VARIANTS)),
        **{v: vals[:, i].reshape(shape) for i, v in enumerate(VARIANTS)},
    )
    print(f"{out}: {len(grid)} points, base min {vals[:, 0].min():.2f} at {grid[np.argmin(vals[:, 0])]}")


class FastTerm:
    """-2 ln L_fast(theta) - min, theta in the adapter's raw units (log10 for log parameters)."""

    def __init__(self, npz: Path, names: list[str], variant: str = "base") -> None:
        from scipy.interpolate import RegularGridInterpolator  # noqa: PLC0415

        z = np.load(npz)
        self.axes = [z[f"axis{i}"] for i in range(4)]
        v = z[variant]
        self.vmin = float(v.min())
        self.f = RegularGridInterpolator(self.axes, v - self.vmin, method="linear")
        self.cols = [names.index(a) for a in AXES]  # every tabulated axis must be a free parameter

    def __call__(self, raw: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(raw)[:, self.cols]
        lo = np.array([a[0] for a in self.axes])
        hi = np.array([a[-1] for a in self.axes])
        return self.f(np.clip(x, lo, hi))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--smoke", action="store_true", help="3x2x2x2 grid, timing check")
    a = ap.parse_args()
    n_ax = (3, 2, 2, 2) if a.smoke else N_AX
    tag = "_smoke" if a.smoke else ""
    build(a.family, a.workers, HERE / f"fast_star_table_{a.family}{tag}.npz", n_ax)


if __name__ == "__main__":
    main()
