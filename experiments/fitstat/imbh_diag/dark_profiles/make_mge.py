"""Spherical positive-Gaussian MGEs (q=0.9999, unit total mass 1e5 Msun at D=5.494 kpc) for
(i) Plummer a=92 arcsec, (ii) phaseflow-limepy sBH-only profile at M_bh=0 and (iii) at M_bh=20000 (bw_kha cusp).
Column-equilibrated NNLS on rho(r) and M(<r) (log-weighted) with log-spaced sigma knots, as build_option_b_mge.py.
DYNAMITE StellarBlackHolesMGE: scaled mass = mscale*1e5, sigma x rscale at fixed mass. Run with phaseflow-limepy venv python."""
import os, numpy as np
from scipy.special import erf
from scipy.optimize import nnls
HERE = os.path.dirname(os.path.abspath(__file__)); AS = 5494.0 * np.pi / 648000.0
pf = np.load(HERE + "/pf_limepy_profiles.npz")
r = np.geomspace(0.5, 3000, 400)
def plummer(M, a): return M * r ** 3 / (r ** 2 + a ** 2) ** 1.5, 3 * M / (4 * np.pi * (a * AS) ** 3) * (1 + (r / a) ** 2) ** -2.5
def pfs(mb):
    rp = pf[f"r_{mb}"]; m = pf[f"mcj_{mb}"][12:].sum(0); rho = pf[f"rhoj_{mb}"][12:].sum(0)
    return np.interp(r * AS, rp, m), np.interp(r * AS, rp, rho)
sig = np.geomspace(2.0, 1500.0, 16)
x = r[:, None] / (np.sqrt(2) * sig[None, :])
Arho = np.exp(-0.5 * (r[:, None] / sig[None, :]) ** 2) / ((2 * np.pi) ** 1.5 * (sig[None, :] * AS) ** 3)   # per unit mass
Am = erf(x) - 2 / np.sqrt(np.pi) * x * np.exp(-x ** 2)
for name, (M, rho) in {"plummer_a92": plummer(1e5, 92.0), "pf_sbh_mbh0": pfs(0), "pf_sbh_mbh20000": pfs(20000)}.items():
    sel = (r >= 1) & (r <= 2000)
    w1, w2 = 1 / rho[sel], 1 / M[sel]
    A = np.vstack([Arho[sel] * w1[:, None], Am[sel] * w2[:, None]]); b = np.concatenate([rho[sel] * w1, M[sel] * w2])
    cn = np.linalg.norm(A, axis=0); w, _ = nnls(A / cn, b); w = w / cn
    Mtot = w.sum(); w1e5 = w * 1e5 / Mtot
    I = w1e5 / (2 * np.pi * 0.9999 * (sig * AS) ** 2)
    keep = I > 1e-6 * I.max()
    mfit = (w[None, :] * Am).sum(1); err = (mfit[sel] / M[sel] - 1)
    print(name, "M_ref(<3000)=%.4g" % M[-1], "Mfit_tot=%.4g" % Mtot, "max|dM/M| over 1-2000\"=%.3f" % np.abs(err).max(), "nG=%d" % keep.sum())
    with open(f"{HERE}/mge_{name}_unit1e5.ecsv", "w") as f:
        f.write("# %ECSV 1.0\n# ---\n# datatype:\n# - {name: I, unit: solMass / pc2, datatype: float64}\n# - {name: sigma, unit: arcsec, datatype: float64}\n# - {name: q, datatype: float64}\n# - {name: PA_twist, datatype: float64}\n")
        f.write(f"# meta: !!omap\n# - comments: ['{name}: spherical positive MGE, total 1e5 Msun at D=5.494 kpc; built by make_mge.py (this dir). Shape reference mass (before normalising) M(<3000as)={M[-1]:.4g} Msun.']\n# schema: astropy-2.0\nI sigma q PA_twist\n")
        for i, s, k in zip(I, sig, keep):
            if k: f.write(f"{i!r} {s!r} 0.9999 0.0\n")
    for rr_ in (5, 10, 30, 100, 300): print("   M(<%d\")/Mtot: fit %.4f ref %.4f" % (rr_, np.interp(rr_, r, mfit) / Mtot, np.interp(rr_, r, M) / M[-1]))
