"""Grid v5 family C: M_BH-dependent phaseflow-limepy dark-remnant (NS + sBH) profile for DYNAMITE (doc 19).

Shape follows M_BH; mass scale (mscale) and a narrow radial stretch (rscale, +-12%) stay free nuisances.
  shape(M_BH): log M_dark(<r)/M_dark,tot interpolated linearly in x = log10(max(M_BH, 100)) between the 17 solved
               nodes (pfseq_<variant>.npz, build_pfseq.py); the M_BH = 0 node sits at x = 2 (100 Msun);
               Nodes: 17 profile optima (0-45k) + frozen-structure nodes at 300/1000/2000 (structure of the 3k optimum)
               and 60k/80k (structure of the 45k optimum). shortcut: clamped above 80k (the scf solve fails to
               converge at 90k and 100k with that structure); the v5 prior reaches 1e5.
  unit_mge(M_BH): spherical MGE (q 0.9999) refitted to that shape, total 1e5 Msun at D = 5.494 kpc, NNLS on
               rho and M(<r), 34 knots 0.02-1500", fit 0.05-2000" (make_pf_mge_v5.py recipe, knots extended).
DYNAMITE hook: install(config, variant) swaps the sbh component's class to PfSeqSBH (a StellarBlackHolesMGE subclass
whose scaled_mge uses the model's own m-bh). Workers are forkserver/spawn and receive the component by pickle, so this
module must be importable there: run_v5.sh puts family_c/ on PYTHONPATH.
"""

from __future__ import annotations

import copy
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import nnls
from scipy.special import erf

HERE = Path(__file__).resolve().parent
AS = 5494.0 * np.pi / 648000.0  # pc per arcsec at the DYNAMITE distance
SIG = np.geomspace(0.02, 1500.0, 34)
Q = 0.9999
VARIANTS = {"pfseq": "base", "pfseq46": "fsbh46"}  # family name -> node variant


@lru_cache(maxsize=4)
def _seq(variant: str) -> dict:
    z = np.load(HERE / f"pfseq_{variant}.npz")
    return {k: z[k] for k in z.files}


def shape(m_bh: float, variant: str = "base") -> tuple[np.ndarray, np.ndarray]:
    """(r [arcsec], M_dark(<r) / M_dark,tot) at M_BH, linear in x = log10(max(M_BH, 100)) between nodes."""
    s = _seq(variant)
    xn, logs = s["x_node"], s["log_shape"]
    x = float(np.clip(np.log10(max(float(m_bh), 100.0)), xn[0], xn[-1]))
    j = int(np.clip(np.searchsorted(xn, x) - 1, 0, len(xn) - 2))
    t = (x - xn[j]) / (xn[j + 1] - xn[j])
    return s["r_as"], np.exp((1 - t) * logs[j] + t * logs[j + 1])


def fit_mge(r: np.ndarray, m: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Positive spherical MGE fit to M(<r) (any normalisation): returns (I [Msun/pc^2, total 1e5], sigma ["], err)."""
    rho = np.gradient(m, r) / (4 * np.pi * r**2)  # per arcsec^3, only the relative weighting matters
    x = r[:, None] / (np.sqrt(2) * SIG[None, :])
    a_rho = np.exp(-0.5 * (r[:, None] / SIG[None, :]) ** 2) / ((2 * np.pi) ** 1.5 * SIG[None, :] ** 3)
    a_m = erf(x) - 2 / np.sqrt(np.pi) * x * np.exp(-(x**2))
    sel = (r >= 0.05) & (r <= 2000.0)
    a = np.vstack([a_rho[sel] / rho[sel, None], a_m[sel] / m[sel, None]])
    cn = np.linalg.norm(a, axis=0)
    w, _ = nnls(a / cn, np.ones(a.shape[0]))
    w = w / cn
    err = (a_m @ w) / m - 1
    keep = w > 1e-9 * w.max()
    i = w * 1e5 / w.sum() / (2 * np.pi * Q * (SIG * AS) ** 2)
    return i[keep], SIG[keep], err


@lru_cache(maxsize=4096)
def unit_mge(m_bh: float, variant: str = "base") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(I, sigma, q) of the unit (1e5 Msun) dark MGE at M_BH, the tuple form fast_star_lik expects."""
    i, s, _ = fit_mge(*shape(m_bh, variant))
    return i, s, np.full(len(i), Q)


def mges_for(mges: dict, family: str, m_bh: float) -> dict:
    """fast-star hook: the family's dark MGE at this row's M_BH (other families unchanged)."""
    if family not in VARIANTS:
        return mges
    return {**mges, family: unit_mge(round(float(m_bh), 6), VARIANTS[family])}


try:
    from astropy.table import Table
    from dynamite.physical_system import StellarBlackHolesMGE
except ImportError:  # fast-star / analysis use without DYNAMITE
    StellarBlackHolesMGE = None

if StellarBlackHolesMGE is not None:

    class PfSeqSBH(StellarBlackHolesMGE):
        """StellarBlackHolesMGE whose unit profile is rebuilt at each model's m-bh (mscale/rscale applied as usual)."""

        pfseq_variant = "base"

        def scaled_mge(self, parset):
            ms, rs = (float(parset[f"{p}-{self.name}"]) for p in self.par_names)
            i, s, q = unit_mge(round(float(parset["m-bh"]), 6), self.pfseq_variant)
            old = self.mge_pot.data
            scaled = copy.deepcopy(self.mge_pot)
            scaled.data = Table([i * ms / rs**2, s * rs, q, np.zeros(len(i))], names=old.colnames)
            for c in old.colnames:
                scaled.data[c].unit = old[c].unit
            return scaled

    def install(config, family: str) -> None:
        sbh = config.system.get_sbh_component()
        assert type(sbh) is StellarBlackHolesMGE, type(sbh)
        sbh.__class__ = PfSeqSBH
        sbh.pfseq_variant = VARIANTS[family]
