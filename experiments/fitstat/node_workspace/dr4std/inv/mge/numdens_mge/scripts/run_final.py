"""The FINAL omega Cen MGE fit ("Refit", frozen 2026-10-28, user decision).  Built on run_roundcore.py (same structure and machinery: 8 inner JWST Gaussians + outer set,
AvdM10 centre, one PA 104.3 deg, no twist, --mono, anchor 3%, q >= cos 40 deg, no core q-smoothness), with the dataset selection of reconcile/R7_dataset_reliability.md
and one structural change.  Nothing is up-weighted.

FITTED radial   JWST <= 150'' ; Gaia VB21 sector points ; Gaia DR3 members 20-80'
FITTED shape    oMEGACat HST S12 (data/s12_q_table.csv): safe tier 111-265'' (err = stat (+) sys_nofloor) and the caution points 72, 89''
                (err also (+) dq_per_delta0p1 = S12's faint-star 10% m=2 completeness sensitivity, 0.095 / 0.057, so they are weak); Gaia members shape bins
                (all through shape_points.reconciled_shape(), which now returns S12)
CHECK-ONLY      DECam + WFI shape (refined converter), Geyer+83, DECam radial rings: chi2 reported per dataset, NOT fitted (DROP below);
                Calamida+20 and Pancino+03 are only compared (report)
Structure       inner Gaussians (the 8 with sigma <= 30'') are exactly round (q = 1, wrapper `make_fun` below); K extra free Gaussians (sigma 30-200'') K = 0 or 1.
                K = 0 is preferred (no flat/round pair, so no q_3D oscillation) unless K = 1 lowers the FITTED chi2 by > 10 (--report prints both and the rule).

Run (numdens/mge/scripts; env main; foreground, spawn pool of RC.NPROC workers, no leftovers):
  python run_final.py --fit K [--nstart 24] [--tau-out T] [--core97] [--outdir DIR] [--tag NAME] [--fit-geyer-inner | --fit-geyer-all]   -> products/final/fit_final_K<K>.npz (default)
  python run_final.py --report                       both K: chi2 per dataset (fitted + check-only), b/a table, i_min, q-stars, Gaussians, sanity; K rule; -> products/final/report.json
  python run_final.py --install K                     archive the previous Refit files to data/previous/pre_final/, write the final as mge_direct_refit.ecsv,
                                                              mge_direct_refit_sol.npy, fit_direct_refit.npz (+ md5 in products/final/md5.json)
"""
import sys, json, pathlib, shutil, hashlib
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
import legacy as LG
import run_roundcore as RC
import run_direct as RD
from run_direct import isoq, OUT, NIN, PREV

FINAL = OUT / "final"; FINAL.mkdir(exist_ok=True)
DROP = {"DECam rings", "DECam + WFI", "Geyer et al. 1983"}          # check-only families (R7)
FITTED = [k for k in RD.RADIAL + RD.SHAPE if k not in DROP]
RB = (30, 50, 70, 90, 120, 170, 210, 265, 430, 800, 1300, 2000)
ARGS = sys.argv

_res0 = RD.residuals
GEYER_ALL = "--fit-geyer-all" in ARGS                            # variant (products/variants/geyer_all): ALL 12 Geyer+83 bins are FITTED shape data; default off
GEYER_IN = "--fit-geyer-inner" in ARGS                          # variant (products/variants/geyer_core): Geyer+83's innermost bin (83'') is FITTED shape data; default off


def _resid(comp, D, geyer):
    out = {k: v for k, v in _res0(comp, D, geyer).items() if k not in DROP}   # the fit (and RC.honest) see fitted families only
    if GEYER_ALL:
        out["Geyer et al. 1983"] = _res0(comp, D, True)["Geyer et al. 1983"]
    if GEYER_IN:
        R, q, e = (a[:1] for a in D["shape"]["Geyer et al. 1983"]); out["Geyer 83'' bin"] = (isoq(comp, R) - q) / e
    return out


RD.residuals = _resid
_mf = RC.make_fun


def _make_fun(cfg):
    """RC.make_fun with the eight inner (sigma <= 30'') Gaussians held at q = 1 exactly: x's inner q entries are overwritten before the model and the q(sigma) prior see them."""
    f = _mf(cfg); nn = 14 + cfg["nextra"]

    def g(x):
        x = np.array(x, float); x[2 * nn:2 * nn + NIN] = 1.0
        return f(x)
    return g


RC.make_fun = _make_fun

# ---- 2026-10-28 sigma floor (D67): --sigma-min-inner S [--inner-only [--frozen SOL.npy]] [--anchor-rmin R]; defaults (no flags) are unchanged
FLOOR = float(RC.opt("--sigma-min-inner", 0)); INNER_ONLY = "--inner-only" in ARGS; FROZEN = RC.opt("--frozen", str(OUT / "mge_direct_refit_sol.npy"))
if RC.opt("--anchor-rmin"):                                       # anchor only R >= rmin (the floor cannot reproduce the sub-floor profile)
    RD.R_ANCHOR = np.geomspace(float(RC.opt("--anchor-rmin")), 30.0, 14)
    RC.ANCHOR_REF = RD.circ(np.load(PREV / "pre_innerfree/fit_direct_R2.npz")["comp"], RD.R_ANCHOR * 0.99, RD.R_ANCHOR * 1.01)
_bd = RC.bounds


def _bounds(nextra):
    lo, hi = _bd(nextra); nn = 14 + nextra
    if FLOOR > 0:   # the v5 ladder x/ 1.4 would leave the innermost slot empty above the floor: widen to x/ 2 and keep sigma in [floor, 30]
        lad = np.log(RD.INNER[1]); lo[nn:nn + NIN] = np.maximum(lad - np.log(2.0), np.log(FLOOR)); hi[nn:nn + NIN] = np.maximum(np.minimum(lad + np.log(2.0), np.log(30.0)), np.log(2.2 * FLOOR))
    return lo, hi


RC.bounds = _bounds


def _inner_starts(cfg, nstart, seed):
    """--inner-only: outer 6 Gaussians (and q) from the frozen fit; inner (L, sigma) start 0 = frozen clipped to the floor, then random ladders."""
    rng = np.random.default_rng(seed); nn = 14 + cfg["nextra"]; x = RC.x_of(np.load(FROZEN)); lo, hi = _bounds(cfg["nextra"]); out = []
    assert np.all(np.exp(x[nn:nn + NIN]) <= 30 + 1e-9), "frozen solution's first 8 Gaussians are not the inner block"
    for k in range(nstart):
        y = x.copy()
        if k:
            y[nn:nn + NIN] += rng.normal(0, 0.3, NIN)
            y[:NIN] = np.log(np.exp(x[:NIN]).sum() / NIN) + rng.normal(0, 2.0, NIN) if k % 2 else x[:NIN] + rng.normal(0, 1.0, NIN)
        y[:NIN] = np.clip(y[:NIN], -25, 25); out.append(np.clip(y, lo + 1e-9, hi - 1e-9))
    return out


def _work_inner(arg):
    """least_squares over the inner (log L, log sigma) only; every other entry of x stays at the start (= frozen) value."""
    cfg, x0 = arg; nn = 14 + cfg["nextra"]; f = RC.make_fun(cfg); lo, hi = RC.bounds(cfg["nextra"])
    idx = np.r_[np.arange(NIN), nn + np.arange(NIN)]

    def g(z):
        x = x0.copy(); x[idx] = z; return f(x)
    r = least_squares(g, x0[idx], bounds=(lo[idx], hi[idx]), max_nfev=800)
    x = x0.copy(); x[idx] = r.x
    return 2 * r.cost, x, r.nfev


if INNER_ONLY:
    from scipy.optimize import least_squares
    RC.make_starts, RC._work = _inner_starts, _work_inner
D0 = RC.D                                                         # all families, original residual definition via _res0


def run(cfg, nstart, seed):
    nn = 14 + cfg["nextra"]
    comp, xs, chi = RC.run(cfg, nstart=nstart, seed=seed)
    xs[:, 2 * nn:2 * nn + NIN] = 1.0
    return RD.comp_of(xs[0], nn), xs, chi


def chi_all(comp):
    """chi2 per dataset on the real data (no pseudo-data), every family, with the fitted flag."""
    res = _res0(comp, D0, True)
    if GEYER_IN:
        res["Geyer 83'' bin"] = _resid(comp, D0, True)["Geyer 83'' bin"]
    return {k: dict(chi2=round(float(np.sum(v ** 2)), 2), N=int(v.size), chi2n=round(float(np.mean(v ** 2)), 3), fitted=(k not in DROP) or k == "Geyer 83'' bin" or (GEYER_ALL and k == "Geyer et al. 1983")) for k, v in res.items()}


def fitted_total(chi):
    return round(sum(v["chi2"] for v in chi.values() if v["fitted"]), 2)


def fit():
    K = int(RC.opt("--fit")); tau = float(RC.opt("--tau-out", 0.2)); c97 = "--core97" in ARGS; outdir = OUT / RC.opt("--outdir", "final"); outdir.mkdir(exist_ok=True)
    tag = RC.opt("--tag", "final_K%d" % K); cfg = dict(nextra=K, tau_core=None, anchor_tol=0.03, force=False, **({"tau": tau} if tau != 0.2 else {}))
    print("fit", tag, cfg, "fitted:", FITTED, "core97" if c97 else "", flush=True)
    comp, xs, chi = run(cfg, int(RC.opt("--nstart", 24)), int(RC.opt("--seed", 0)))
    c = chi_all(comp); nbest = int((chi - chi[0] < 0.5).sum())
    print(" chi2 per dataset:", json.dumps(c)); print(" fitted total %.2f; b/a %s" % (fitted_total(c), RC.ba_row(comp, RB)))
    print(" Gaussians sigma, q, Lfrac:", np.round(np.c_[comp[1], comp[2], comp[0] / comp[0].sum()][np.argsort(comp[1])], 4).tolist())
    print(" i_min %.2f; starts at best minimum: %d of %d; objective offsets of the best 6: %s" % (np.degrees(np.arccos(comp[2].min())), nbest, len(chi), np.round(chi[:6] - chi[0], 2).tolist()))
    np.savez(outdir / ("fit_%s.npz" % tag), x=xs[0], comp=comp, chi2_starts=chi, x_starts=xs, n_outer=6 + K, tau=tau, tau_core=-1.0, anchor_tol=0.03,
             geyer=False, inner_free=True, anchor=True, corrected=True, untrusted=False, core97=c97, honest_total=fitted_total(c), nbest=nbest, nstart=len(chi),
             **meta(K, tau, c97))


def meta(K, tau=0.2, c97=False):
    return dict(
        shape_inputs=("FITTED radial: JWST <= 150, Gaia VB21 sector points, Gaia DR3 members 20-80 arcmin; FITTED shape (isophote b/a): oMEGACat HST S12 safe 111-265 arcsec "
                      "(stat (+) sys), S12 caution 72 and 89 arcsec (error inflated by the faint-star completeness sensitivity 0.095 / 0.057), Gaia members bins 434-2009 arcsec. "
                      "CHECK-ONLY (plotted, chi2 reported, not fitted): DECam + WFI shape, Geyer+83, DECam radial rings, Calamida+20, Pancino+03. Inner Gaussians (sigma <= 30 arcsec) fixed exactly round (q = 1)"
                      + ("; ASSUMED core b/a 0.97 +- 0.02 at 10/20/40 arcsec (not data)" if c97 else "")),
        date="2026-10-28, FINAL, frozen 2026-10-28 (user decision)" + ("; inner sigma >= %g arcsec, user decision 2026-10-28 (D67)" % FLOOR if FLOOR else ""),
        variant_text=("FINAL, frozen 2026-10-28 (user decision). Fit by scripts/run_final.py: K=%d extra free Gaussian(s) (sigma 30-200 arcsec), no core q-smoothness, anchor 3%%, q >= cos 40 deg, "
                      "--mono, q(sigma) smoothness tau %g; inner eight JWST Gaussians (sigma <= 30 arcsec) exactly round (q = 1), free L and sigma." % (K, tau)
                      + (" Inner sigma floor %g arcsec (user decision 2026-10-28, D67)%s." % (FLOOR, "; only the inner eight refitted, the six outer Gaussians held at the previous Refit's values" if INNER_ONLY else "") if FLOOR else "")),
        source_text="outputs/fit_direct_refit.npz[comp] (= outputs/final/fit_final_K%d.npz)" % K,
        decisions="D24 D31 (common PA, no twist); D66 (final dataset selection, inner q = 1, K choice); FINAL, frozen 2026-10-28 (user decision)")


# ------------------------------------------------------------------ report
def turning(y, tol):
    d = np.diff(y); d = d[np.abs(d) > tol]
    return int(np.sum(np.sign(d[1:]) != np.sign(d[:-1])))


def sanity(ecsv, comp):
    import deproj3d as D3
    m = D3.Mge3D(ecsv); r = np.geomspace(0.01, 100, 600)
    maj, mino = m.rho(r, 0.0), m.rho(0.0, r)
    mm = np.geomspace(0.5, 20, 240); q3 = m.q3d(mm)
    Ra = np.geomspace(0.05, 5000, 3000)
    Imaj = (m.I * np.exp(-0.5 * (Ra[:, None] / m.sig_as) ** 2)).sum(1); Imin = (m.I * np.exp(-0.5 * (Ra[:, None] / (m.sig_as * m.qp)) ** 2)).sum(1)
    Rg = np.geomspace(20, 3000, 500); lr = np.log(Rg); qb = isoq(comp, Rg)
    d1 = np.gradient(qb, lr); d2 = np.gradient(d1, lr); j = int(np.argmax(np.abs(d2)))
    return dict(rho_pos_major=bool(np.all(maj > 0) and np.all(np.isfinite(maj))), rho_pos_minor=bool(np.all(mino > 0) and np.all(np.isfinite(mino))),
                q3d_i44_at=dict(zip(["0.5", "1", "2", "5", "10", "20"], np.round(np.interp([0.5, 1, 2, 5, 10, 20], mm, q3), 4).tolist())), q3d_min=round(float(q3.min()), 4), q3d_max=round(float(q3.max()), 4),
                q3d_turning_points_0p5_20pc=turning(q3, 1e-5), sb_monotonic_major=bool(np.all(np.diff(Imaj) < 0)), sb_monotonic_minor=bool(np.all(np.diff(Imin) < 0)),
                ba_turning_points_20_3000=turning(qb, 1e-5), ba_max_abs_d2_dlnR2=round(float(abs(d2[j])), 3), ba_max_d2_at=float(round(Rg[j], 0)), ba_min=round(float(qb.min()), 4), ba_min_at=float(round(Rg[qb.argmin()], 0)))


def model_report(comp, ecsv):
    import fl_common as F
    q = np.minimum(comp[2], 0.9999); lit = F.literature_counts(); pr = {}
    for src in ("pancino03", "calamida20"):
        s = lit[lit.source == src]; mod = isoq(comp, s.R_arcsec.values)
        pr[src] = dict(R=[int(round(r)) for r in s.R_arcsec], resid=[round(float(m - qq), 3) for m, qq in zip(mod, s.q)])
        if src == "pancino03":
            pr[src]["chi2_independent_N%d" % len(s)] = round(float((((mod - s.q.values) / s.q_err.values) ** 2).sum()), 2)
    chi = chi_all(comp); hs = _res0(comp, D0, True)["oMEGACat HST"]; Rh = D0["shape"]["oMEGACat HST"][0]
    return dict(ba=RC.ba_row(comp, RB), chi2=chi, fitted_total=fitted_total(chi), omc_safe_chi2=round(float(np.sum(hs[Rh >= 100] ** 2)), 2), omc_caution_chi2=round(float(np.sum(hs[Rh < 100] ** 2)), 2),
                points=RC.point_resid(comp), i_min_deg=round(float(np.degrees(np.arccos(q.min()))), 2), qstars_40_48=[round(x, 3) for x in LG.qstar_range(q.min(), 40., 48.)],
                qstars_i40=round(LG.qstar_range(q.min(), 40., 40.)[0], 3), gaussians=np.round(np.c_[comp[1], comp[2], comp[0] / comp[0].sum()][np.argsort(comp[1])], 4).tolist(),
                n_inner_round=int(((comp[1] <= 30 + 1e-9) & (comp[2] == 1.0)).sum()), literature=pr, sanity=sanity(ecsv, comp))


def report():
    out = {}
    base = {"Fiducial": LG.composite(np.asarray(RD.Z5["sol"])), "previous Refit": np.load(PREV / "pre_final/mge_direct_refit_sol.npy")
            if (PREV / "pre_final/mge_direct_refit_sol.npy").exists() else np.load(OUT / "mge_direct_refit_sol.npy")}
    for K in [k for k in (0, 1) if (FINAL / ("fit_final_K%d.npz" % k)).exists()]:   # K1 archived with the 2026-10-28 sigma-floor refit (D67)
        z = np.load(FINAL / ("fit_final_K%d.npz" % K)); comp = z["comp"]
        RD.export(comp, "final_K%d" % K, "mge_final_K%d" % K, FINAL / ("fit_final_K%d.npz" % K), FINAL)
        r = model_report(comp, "final/mge_final_K%d.ecsv" % K); r["starts_at_best"] = [int(z["nbest"]), int(z["nstart"])]; r["objective_gap_2nd_best_start"] = round(float(np.sort(z["chi2_starts"])[1] - np.sort(z["chi2_starts"])[0]), 2)
        out["K%d" % K] = r
    for k, comp in base.items():
        c = chi_all(comp); out[k] = dict(ba=RC.ba_row(comp, RB), chi2=c, fitted_total=fitted_total(c), i_min_deg=round(float(np.degrees(np.arccos(np.minimum(comp[2], .9999).min()))), 2))
    if "K1" in out:
        d = out["K0"]["fitted_total"] - out["K1"]["fitted_total"]
        out["choice"] = dict(delta_fitted_chi2_K0_minus_K1=round(d, 2), rule="K=0 unless K=1 lowers the fitted chi2 by > 10", K="1" if d > 10 else "0")
    for k, v in out.items():
        print("=====", k)
        if k == "choice":
            print(json.dumps(v)); continue
        print(" b/a", v["ba"]); print(" chi2:", json.dumps({a: (b["chi2"], b["N"], b["chi2n"], "fit" if b["fitted"] else "check") for a, b in v["chi2"].items()}), "fitted total", v["fitted_total"])
        if k.startswith("K"):
            for a in ("omc_safe_chi2", "omc_caution_chi2", "i_min_deg", "qstars_40_48", "qstars_i40", "n_inner_round", "starts_at_best", "objective_gap_2nd_best_start", "gaussians", "points", "literature", "sanity"):
                print(" ", a, json.dumps(v[a]))
        else:
            print(" i_min", v["i_min_deg"])
    json.dump(out, open(FINAL / "report.json", "w"), indent=1, default=float)


# ------------------------------------------------------------------ install
def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def install():
    K = int(RC.opt("--install")); arc = PREV / "pre_final"; arc.mkdir(parents=True, exist_ok=True)
    names = ["mge_direct_refit.ecsv", "mge_direct_refit_sol.npy", "fit_direct_refit.npz"]
    if not (arc / names[0]).exists():
        old = {n: md5(OUT / n) for n in names}
        for n in names:
            shutil.copy2(OUT / n, arc / n)
        json.dump(old, open(arc / "md5.json", "w"), indent=1)
        (arc / "README.md").write_text("The previous Refit (adopted 2026-10-27: K=1, fitted DECam rings, DECam + WFI, Geyer+83 and the oMEGACat S10/S11 pooled points; inner q free), archived 2026-10-28 when the FINAL fit replaced it "
                                       "(scripts/run_final.py --install). Same file names as outputs/. md5 in md5.json (ecsv aa1f1784...).  Its fit npz is also outputs/roundcore/fit_roundcore_K1_tcnone_a0.03.npz.\n")
    z = np.load(FINAL / ("fit_final_K%d.npz" % K)); comp = z["comp"]
    np.savez(OUT / "fit_direct_refit.npz", **{k: z[k] for k in z.files})
    RD.export(comp, "refit", "mge_direct_refit", OUT / "fit_direct_refit.npz", OUT)
    new = {n: md5(OUT / n) for n in names}; json.dump(new, open(FINAL / "md5.json", "w"), indent=1); print("installed K=%d; md5" % K, json.dumps(new))


if __name__ == "__main__":
    if "--fit" in ARGS:
        fit()
    elif "--report" in ARGS:
        report()
    elif "--install" in ARGS:
        install()
