"""D67 (2026-10-28): the inner sigma >= 2'' floor.  (a) before/after table: chi2 per dataset, b/a, 3D density and slope (major axis, i = 44 deg) at 0.03/0.1/0.3/1 pc for Fiducial /
old Refit / new Refit, i_min, q*; (b) how far the central slope can move with the JWST data still satisfied: refit ONLY the 8 inner Gaussians (outer six frozen, same objective as
run_final.py --sigma-min-inner 2 --inner-only) with an added penalty (slope(r_pc) - T)/0.005, continuation over targets T from the best fit outward; reports the slope range for which
JWST chi2 rises by <= 1 (and total fitted chi2 by <= 1), with the anchor on (as fitted) and off.
Run (from numdens/mge/scripts, foreground, ~5 min):  conda run -n main python sigmafloor_report.py   -> ../docs/sigmafloor/sigmafloor_report.txt, sigmafloor_scan.json
Needs the archived pre-floor Refit in _archive/products/pre_sigmafloor/ and the installed new Refit in products/.
"""
import sys, json
sys.argv = [sys.argv[0], "--sigma-min-inner", "2.0"]            # run_final reads its options at import
import numpy as np
from scipy.optimize import least_squares
import run_final as RF, run_direct as RD, deproj3d as D3
from legacy import qstar_range
RC = RF.RC
OLD = RF.ROOT_OLD if hasattr(RF, "ROOT_OLD") else None
ROOT = RF.PREV.parent.parent
ARC = ROOT / "_archive/products/pre_sigmafloor"
OUTD = ROOT / "docs/sigmafloor"
IDEG, RP = 44.0, (0.03, 0.1, 0.3, 1.0)
out = []
P = lambda *a: (print(*a), out.append(" ".join(str(x) for x in a)))

# ---------------------------------------------------------------- (a) before / after
M = {"Fiducial": D3.Mge3D("mge_v5_fiducial.ecsv"), "old Refit": D3.Mge3D(str(ARC / "mge_direct_refit.ecsv")), "new Refit": D3.Mge3D("mge_direct_refit.ecsv")}
comps = {"old Refit": np.load(ARC / "mge_direct_refit_sol.npy"), "new Refit": np.load(RF.OUT / "mge_direct_refit_sol.npy")}
P("chi2 per dataset (chi2, N) old -> new   [fitted / check-only]")
co, cn = RF.chi_all(comps["old Refit"]), RF.chi_all(comps["new Refit"])
for k in co:
    P("  %-28s %-6s %8.2f -> %8.2f  (N=%d, chi2/N %.3f -> %.3f)" % (k, "fit" if co[k]["fitted"] else "check", co[k]["chi2"], cn[k]["chi2"], co[k]["N"], co[k]["chi2n"], cn[k]["chi2n"]))
P("  fitted total %.2f -> %.2f" % (RF.fitted_total(co), RF.fitted_total(cn)))
rj = RF._res0(comps["new Refit"], RF.D0, True)["JWST"]; rjo = RF._res0(comps["old Refit"], RF.D0, True)["JWST"]
P("  JWST residuals (sigma) first 4 bins old", np.round(rjo[:4], 2).tolist(), "new", np.round(rj[:4], 2).tolist(), "; max |new-old| over all bins %.2f sigma at bin %d" % (np.abs(rj - rjo).max(), np.abs(rj - rjo).argmax()))
P("b/a at R'':", {R: [round(float(RD.isoq(c, [R])[0]), 4) for c in comps.values()] for R in (2, 10, 30, 50, 70, 120, 210, 430, 800, 1300, 2000)}, "(old, new)")
P("inner Gaussians (new): sigma, L [ADU], L fraction, q")
c = comps["new Refit"]; o = np.argsort(c[1])
for j in o[:8]: P("   sigma %.4f''  L %.4e  Lfrac %.3e  q %.1f" % (c[1, j], c[0, j], c[0, j] / c[0].sum(), c[2, j]))
P("min inner sigma: old %.3f''  new %.5f''" % (comps["old Refit"][1, np.argsort(comps["old Refit"][1])[0]], c[1].min()))
P("3D major axis, i = 44 deg:  r[pc]  rho (Lsun/pc3) F / old / new ;  slope dln rho/dln r F / old / new ;  ratio old/F, new/F")
for r in RP:
    rho = [float(m.rho(r, 0)) for m in M.values()]
    sl = [float((np.log(m.rho(r * 1.01, 0)) - np.log(m.rho(r / 1.01, 0))) / (2 * np.log(1.01))) for m in M.values()]
    P("   %5.2f  %.4e %.4e %.4e | %.3f %.3f %.3f | %.3f %.3f" % (r, *rho, *sl, rho[1] / rho[0], rho[2] / rho[0]))
for k, m in M.items():
    P("  %s: i_min %.2f deg, q* (i=40-48) %.3f-%.3f" % (k, np.degrees(np.arccos(m.qp.min())), *qstar_range(m.qp.min(), 40., 48.)))

# ---------------------------------------------------------------- (b) slope range
NN, NIN = 14, RD.NIN
cos2, sin = np.cos(np.radians(IDEG)) ** 2, np.sin(np.radians(IDEG))
PC = D3.PC


def slope(x, r):
    c = RD.comp_of(x, NN); q = np.minimum(c[2], 1.0); q[:NIN] = 1.0
    sg = c[1] * PC; qi = np.sqrt(np.maximum(q ** 2 - cos2, 1e-9)) / sin
    w = c[0] / (sg ** 3 * qi) * np.exp(-r ** 2 / (2 * sg ** 2))
    return float(-(w * r ** 2 / sg ** 2).sum() / w.sum())


x_best = RC.x_of(comps["new Refit"]); idx = np.r_[np.arange(NIN), NN + np.arange(NIN)]
lo, hi = RC.bounds(0)
SCALE = 0.005


def refit(cfg, x0, r, T):
    f = RC.make_fun(cfg)

    def g(z):
        x = x0.copy(); x[idx] = z
        return np.r_[f(x), (slope(x, r) - T) / SCALE]
    z0 = np.clip(x0[idx], lo[idx] + 1e-9, hi[idx] - 1e-9)
    s = least_squares(g, z0, bounds=(lo[idx], hi[idx]), max_nfev=600)
    x = x0.copy(); x[idx] = s.x
    return x


def measure(x):
    c = RD.comp_of(x, NN); c[2, :NIN] = 1.0; ch = RF.chi_all(c); r = RF._res0(c, RF.D0, True)["JWST"]
    return dict(jwst=ch["JWST"]["chi2"], fitted=RF.fitted_total(ch), s003=slope(x, 0.03), s01=slope(x, 0.1), b0=float(r[0]), b1=float(r[1]), rho003_over_best=float(np.exp(0)))


res = {}
for anchor in (True, False):
    cfg = dict(nextra=0, tau_core=None, anchor_tol=0.03 if anchor else 1e6, force=False)
    base = measure(x_best)
    for r in (0.03, 0.1):
        s0 = slope(x_best, r); rows = [dict(T=None, **base)]
        for sign, steps in ((-1, np.r_[0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0]), (+1, np.r_[0.005, 0.01, 0.02, 0.04])):
            x = x_best.copy()
            for st in steps:
                T = s0 + sign * st
                if T > 0: break
                x = refit(cfg, x, r, T); m = measure(x); rows.append(dict(T=float(T), **m))
                if m["jwst"] - base["jwst"] > 6 or abs(slope(x, r) - T) > 0.03: break
        res["anchor_%s_r%g" % ("on" if anchor else "off", r)] = rows
        key = "s003" if r == 0.03 else "s01"
        rr = sorted([row for row in rows], key=lambda w: w[key])
        sl = np.array([w[key] for w in rr]); dj = np.array([w["jwst"] - base["jwst"] for w in rr]); dt = np.array([w["fitted"] - base["fitted"] for w in rr])
        P("\nanchor %s, slope penalised at %.2f pc: best-fit slope %.3f; (slope at 0.03, at 0.1; dJWST chi2; dFitted chi2; JWST bin0, bin1 resid sigma)" % ("on" if anchor else "off", r, s0))
        for w, a, b in zip(rr, dj, dt): P("   slope0.03 %7.3f  slope0.1 %7.3f   dJWST %6.2f  dFit %6.2f   bins %5.2f %5.2f" % (w["s003"], w["s01"], a, b, w["b0"], w["b1"]))
        for nm, d in (("JWST", dj), ("fitted total", dt)):
            lo_s = np.interp(1.0, d[sl <= sl[np.argmin(d)]][::-1], sl[sl <= sl[np.argmin(d)]][::-1]) if (d[sl <= sl[np.argmin(d)]] > 1).any() else np.nan
            hi_s = np.interp(1.0, d[sl >= sl[np.argmin(d)]], sl[sl >= sl[np.argmin(d)]]) if (d[sl >= sl[np.argmin(d)]] > 1).any() else np.nan
            P("   -> slope range at %.2f pc with d%s chi2 <= 1: [%.3f, %.3f] (nan = limit not reached in the scan)" % (r, nm, lo_s, hi_s))
json.dump(res, open(OUTD / "sigmafloor_scan.json", "w"), indent=1)
(OUTD / "sigmafloor_report.txt").write_text("\n".join(out) + "\n")
