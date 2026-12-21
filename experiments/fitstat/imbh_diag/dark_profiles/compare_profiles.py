"""Enclosed (3D, spherical) dark-remnant mass: CMC-5e3, d017, mge_dark_cored, phaseflow-limepy; plus analytic fits.

Uses pf_limepy_profiles.npz (from pf_limepy_forward.py). Run with the phaseflow-limepy venv python (numpy+scipy).
Conventions: spherical MGE Gaussian j: M_j(<r)=L_j [erf(x)-2/sqrt(pi) x exp(-x^2)], x=r/(sqrt2 sigma_eff),
L_j=2 pi I q (sigma D)^2, sigma_eff=sigma sqrt(q). DYNAMITE StellarBlackHolesMGE: mass x mscale, sigma x rscale at fixed mass.
"""
import json, os
import numpy as np
from scipy.special import erf
from scipy.optimize import least_squares
V = "/Users/pesmith/research/veldist/experiments/fitstat/"
HERE = os.path.dirname(os.path.abspath(__file__))
AS = 5494.0 * np.pi / 648000.0  # pc per arcsec at D=5.494 kpc
def ld(f):
    a = np.array([[float(t) for t in l.split()] for l in open(f) if l.strip() and not l.startswith("#") and not l.startswith("I ")]); return a[:, 0], a[:, 1], a[:, 2]
def menc(r_as, I, s, q, mscale=1.0, rscale=1.0):
    se = s * np.sqrt(q) * rscale
    L = 2 * np.pi * I * q * (s * rscale * AS) ** 2 * mscale / rscale ** 2   # mass x mscale at fixed shape
    x = r_as[:, None] / (np.sqrt(2) * se[None, :])
    return (L[None, :] * (erf(x) - 2 / np.sqrt(np.pi) * x * np.exp(-x ** 2))).sum(1)
R = np.array([5, 10, 30, 100, 300.0])
rr = np.geomspace(1, 3000, 400)
out = {}
cmc = ld(V + "paper1_grid_v3/data/mge_sbh_cmc5e3.ecsv"); cor = ld(V + "paper1_grid_v3/data/mge_dark_cored.ecsv")
d17 = ld(V + "node_workspace/dr4std/option_b_ml/mge_seg_limepy_d017.ecsv")
curves = {
 "CMC5e3 x1": menc(rr, *cmc),
 "CMC5e3 grid v3 best (ms6.52, rs1.45)": menc(rr, *cmc, 6.52, 1.45),
 "dark_cored x1 (M0=1e5)": menc(rr, *cor),
 "dark_cored Option A best (ms2.53, rs2.10)": menc(rr, *cor, 2.53, 2.10),
 "d017 x ml 2.65 (alpha=1)": 2.65 * menc(rr, *d17),
 "d017 x ml 2.65 (alpha=1.5)": 1.5 * 2.65 * menc(rr, *d17),
}
pf = np.load(HERE + "/pf_limepy_profiles.npz")
def pfcurve(mb, sel):
    r = pf[f"r_{mb}"]; m = pf[f"mcj_{mb}"][sel].sum(0)
    return np.interp(rr * AS, r, m)
SBH, WDNS = [12, 13, 14], [9, 10, 11]
for mb in (0, 8200, 20000, 30000):
    curves[f"phaseflow-limepy sBH only (Mbh={mb})"] = pfcurve(mb, SBH)
    curves[f"phaseflow-limepy WD+NS (Mbh={mb})"] = pfcurve(mb, WDNS)
    curves[f"phaseflow-limepy sBH+WD+NS (Mbh={mb})"] = pfcurve(mb, SBH + WDNS)
tab = {k: [float(np.interp(r, rr, v)) for r in R] for k, v in curves.items()}
tot = {"CMC5e3 x1": float(menc(np.array([1e5]), *cmc)[0]), "dark_cored x1": float(menc(np.array([1e5]), *cor)[0]),
       "d017 x1 (Lsun-equiv)": float(menc(np.array([1e5]), *d17)[0])}
out["enclosed_msun_at_5_10_30_100_300as"] = tab; out["total_msun_unit_scale"] = tot
# analytic: rho ~ (1+r^2/a^2)^(-g/2); normalised to M(<300"). Fit (M300, a, g) in log M over 3-1000".
def prof(r, M300, a, g):
    rp = np.geomspace(1e-3, 1e4, 3000) * AS * 1.0
    rho = (1 + (rp / (a * AS)) ** 2) ** (-g / 2)
    m = np.concatenate([[0], np.cumsum(0.5 * (4 * np.pi * rp[1:] ** 2 * rho[1:] + 4 * np.pi * rp[:-1] ** 2 * rho[:-1]) * np.diff(rp))])
    m /= np.interp(300 * AS, rp, m)
    return M300 * np.interp(r * AS, rp, m)
fits = {}
msk = (rr >= 3) & (rr <= 1000)
for k in ["CMC5e3 grid v3 best (ms6.52, rs1.45)", "dark_cored Option A best (ms2.53, rs2.10)", "d017 x ml 2.65 (alpha=1)",
          "phaseflow-limepy sBH only (Mbh=20000)", "phaseflow-limepy sBH+WD+NS (Mbh=20000)", "phaseflow-limepy sBH only (Mbh=0)"]:
    y = curves[k][msk]
    f = lambda p: np.log(prof(rr[msk], np.exp(p[0]), np.exp(p[1]), p[2])) - np.log(y)
    best = None
    for a0 in (10, 40, 100):
        s = least_squares(f, [np.log(np.interp(300, rr, curves[k])), np.log(a0), 4.0], bounds=([0, np.log(0.5), 3.2], [40, np.log(1000), 12]))
        if best is None or s.cost < best.cost: best = s
    M300, a, g = np.exp(best.x[0]), np.exp(best.x[1]), best.x[2]
    fits[k] = dict(M300=float(M300), a_arcsec=float(a), gamma=float(g), rms_dex=float(np.sqrt(2 * best.cost / msk.sum()) / np.log(10)),
                   M_at=[float(prof(np.array([r]), M300, a, g)[0]) for r in R])
out["analytic_fits_rho~(1+r^2/a^2)^(-gamma/2)"] = fits
# Plummer (gamma=5) one-parameter family for each
pl = {}
for k in fits:
    y = curves[k][msk]
    f = lambda p: np.log(np.exp(p[0]) * rr[msk] ** 3 / (rr[msk] ** 2 + np.exp(p[1]) ** 2) ** 1.5) - np.log(y)
    s = least_squares(f, [np.log(np.interp(300, rr, curves[k]) * 2), np.log(60)])
    pl[k] = dict(M_tot=float(np.exp(s.x[0])), a_arcsec=float(np.exp(s.x[1])), rms_dex=float(np.sqrt(2 * s.cost / msk.sum()) / np.log(10)))
out["plummer_fits"] = pl
# species table
out["phaseflow_species"] = {f"Mbh{mb}": dict(mj=pf[f"mj_{mb}"].tolist(), fM=pf[f"fM_{mb}"].tolist(), M_cluster=float(pf[f"M_{mb}"]),
                            M_sBH=float(pf[f"mcj_{mb}"][SBH, -1].sum()), M_WD=float(pf[f"mcj_{mb}"][[9, 10], -1].sum()), M_NS=float(pf[f"mcj_{mb}"][11, -1])) for mb in (0, 8200, 20000, 30000)}
json.dump(out, open(HERE + "/dark_profiles.json", "w"), indent=1)
for k, v in tab.items(): print(f"{k:55s}", " ".join(f"{x:10.3g}" for x in v))
print(tot)
for k, v in fits.items(): print("FIT", k, {a: (round(b, 3) if not isinstance(b, list) else [round(x) for x in b]) for a, b in v.items()})
for k, v in pl.items(): print("PLUM", k, v)
print(json.dumps(out["phaseflow_species"], indent=0)[:1500])
