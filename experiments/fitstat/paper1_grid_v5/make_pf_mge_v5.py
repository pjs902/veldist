"""Refit of the doc-09 phaseflow-limepy IMBH-heated sBH profile (M_bh = 20000, bw_kha cusp) as a spherical MGE.

Why: dark_profiles/make_mge.py used sigma knots from 2" and fitted 1-2000", so the cusp inside ~3" was missing:
M(<r) of mge_pf_sbh_mbh20000_unit1e5.ecsv is -77% at 1", -43% at 2", -9% at 3.1" (measured, paper1_grid_v5 doc 14).
This copy only moves the knots to 0.05-1500" (28 knots) and the fit range to 0.1-2000", and writes plain floats.
Output: mge_pf_sbh_mbh20000_v5_unit1e5.ecsv (unit total 1e5 Msun at D = 5.494 kpc; DYNAMITE mass x mscale, sigma x rscale).
Run (node): ENV_mkl python make_pf_mge_v5.py  (needs pf_limepy_profiles.npz from dark_profiles/ next to it; < 5 s).
"""

import os

import numpy as np
from scipy.optimize import nnls
from scipy.special import erf

HERE = os.path.dirname(os.path.abspath(__file__))
AS = 5494.0 * np.pi / 648000.0  # pc per arcsec
pf = np.load(HERE + "/pf_limepy_profiles.npz")
rp = pf["r_20000"]
m_ref = pf["mcj_20000"][12:].sum(0)  # species 12-14 = sBH
rho_ref = pf["rhoj_20000"][12:].sum(0)
r = np.geomspace(0.1, 3000.0, 500)
M, rho = np.interp(r * AS, rp, m_ref), np.interp(r * AS, rp, rho_ref)
sig = np.geomspace(0.05, 1500.0, 28)
x = r[:, None] / (np.sqrt(2) * sig[None, :])
a_rho = np.exp(-0.5 * (r[:, None] / sig[None, :]) ** 2) / ((2 * np.pi) ** 1.5 * (sig[None, :] * AS) ** 3)
a_m = erf(x) - 2 / np.sqrt(np.pi) * x * np.exp(-(x**2))
sel = r <= 2000.0
a = np.vstack([a_rho[sel] / rho[sel, None], a_m[sel] / M[sel, None]])
b = np.ones(2 * int(sel.sum()))
cn = np.linalg.norm(a, axis=0)
w, _ = nnls(a / cn, b)
w = w / cn
keep = w > 1e-9 * w.max()
mfit = (w[None, :] * a_m).sum(1)
err = mfit / M - 1
print(f'M_ref(<3000)={M[-1]:.4g} Mfit={w.sum():.4g} nG={keep.sum()} max|dM/M| 0.1-2000"={np.abs(err[sel]).max():.4f}')
for rr in (0.3, 0.5, 1, 2, 3, 5, 10, 30, 100, 300):
    i = np.argmin(np.abs(r - rr))
    print(f"  r={rr:6.1f}  M_fit/M_ref-1 = {err[i]:+.4f}")
surf = w * 1e5 / w.sum() / (2 * np.pi * 0.9999 * (sig * AS) ** 2)
hdr = (
    "# %ECSV 1.0\n# ---\n# datatype:\n# - {name: I, unit: solMass / pc2, datatype: float64}\n"
    "# - {name: sigma, unit: arcsec, datatype: float64}\n# - {name: q, datatype: float64}\n"
    "# - {name: PA_twist, datatype: float64}\n# meta: !!omap\n"
    f"# - comments: ['pf_sbh_mbh20000 v5 refit (knots 0.05-1500 arcsec, fit 0.1-2000): spherical MGE, total 1e5 Msun "
    f"at D=5.494 kpc; reference sBH mass {M[-1]:.4g} Msun (mscale ~ {M[-1] / 1e5:.2f})']\n# schema: astropy-2.0\nI sigma q PA_twist\n"
)
with open(f"{HERE}/mge_pf_sbh_mbh20000_v5_unit1e5.ecsv", "w") as f:
    f.write(hdr + "".join(f"{float(i):.10g} {float(s):.10g} 0.9999 0.0\n" for i, s in zip(surf[keep], sig[keep])))
