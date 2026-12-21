#!/usr/bin/env python3
"""IMBH detection-path forecast for omega Cen HST PMs (docs/imbh-diagnosis-2026-12-20/08-detection-path-forecast.md).

Spherical anisotropic Jeans toy with a free-form dark mass profile (jeans_df.py), per-star Gaussian likelihood
(Fisher matrix and Asimov point-vs-extended Delta chi2 in the Fisher metric), an isotropic Eddington DF for the
velocity-distribution shape and high-velocity tail, the fast-star boundness limit, and a statistical projected-
acceleration likelihood. Reads stars.npz (prep_stars.py). Stages (each < 3 min, <= 8 threads, run on a node):
  python forecast.py truth            -> fc_truth.json   (fit of the HQ ring profile; observed M_BH scan)
  python forecast.py bulk <option>    -> fc_bulk_<option>.json
  python forecast.py df               -> fc_df.json      (shape, tail counts, fast-star escape)
  python forecast.py acc              -> fc_acc.json     (accelerations + combination with bulk iv_star_RT_qa)
Numbers are expectations under the truth model (Asimov), except the truth fit, the observed M_BH scan, the observed
tail counts and the fast-star limits.
"""
import json
import sys
import time

import numpy as np
from scipy.optimize import minimize, nnls

import jeans_df as J

T0 = time.time()
STAGE = sys.argv[1]
rng = np.random.default_rng(4242)
z = np.load("stars.npz")
xE, yN, pmE, pmN, eE, eN = (z[k] for k in ("xE", "yN", "pmE", "pmN", "eE", "eN"))
R = np.hypot(xE, yN)
uE, uN = xE / np.maximum(R, 1e-9), yN / np.maximum(R, 1e-9)
vR, vT = pmE * uE + pmN * uN, -pmE * uN + pmN * uE
eR2, eT2 = (eE * uE) ** 2 + (eN * uN) ** 2, (eE * uN) ** 2 + (eN * uE) ** 2
HQ, QA, FAST, AP = z["hq"], z["qa"], z["fast"], z["ap"]
MBH = 4.5e4
SHELLS = [0, 3, 10, 30, 100, 200]
NSH = len(SHELLS) - 1
I02 = 3  # index of the a = 0.2 pc dark component in the coefficient vector [ups, mbh, d0.1, d0.2, ...]
BOUNDS = (-1.0, 0.7)


def dump(obj, name):
    json.dump(obj, open(name, "w"), indent=1, default=float)


def ml_sigma(v, e2):
    def nll(p):
        s2 = np.exp(2 * p[1]) + e2
        return 0.5 * np.sum((v - p[0]) ** 2 / s2 + np.log(s2))
    r = minimize(nll, [np.median(v), np.log(np.std(v))], method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-7})
    s = np.exp(r.x[1])
    return s, s / np.sqrt(np.sum(2 * s ** 4 / (s ** 2 + e2) ** 2))


def interp_weights(Rarc):
    """mean over stars of the linear-interpolation weights on J.RPROJ (so ring mean of tab = tab @ w)."""
    lx = np.log(np.clip(Rarc, J.RPROJ[0], J.RPROJ[-1]))
    lp = np.log(J.RPROJ)
    i = np.clip(np.searchsorted(lp, lx) - 1, 0, len(lp) - 2)
    t = (lx - lp[i]) / (lp[i + 1] - lp[i])
    w = np.bincount(i, 1 - t, len(lp)) + np.bincount(i + 1, t, len(lp))
    return w / len(Rarc)


# ================= stage truth =================
RINGS = [(0, 3), (3, 5), (5, 7.5), (7.5, 10), (10, 13), (13, 20), (20, 30), (30, 50), (50, 80), (80, 120), (120, 200)]


def ring_data(sample):
    obs, A = [], []
    for a0, a1 in RINGS:
        m = sample & (R >= a0) & (R < a1)
        sr, dr = ml_sigma(vR[m], eR2[m])
        st, dt = ml_sigma(vT[m], eT2[m])
        obs.append((sr, dr, st, dt, int(m.sum())))
        A.append(interp_weights(R[m]))
    return np.array(obs), np.array(A)


def fit_rings(obs, A, mbh, b0=None, ups=None, starts=()):
    """free-form fit: NNLS for (ups, dark masses) inside, Nelder-Mead over the 4 beta nodes outside. chi2 in sigma."""
    y = np.concatenate([obs[:, 0] ** 2, obs[:, 2] ** 2])
    sy = np.concatenate([2 * obs[:, 0] * obs[:, 1], 2 * obs[:, 2] * obs[:, 3]])

    def solve(b):
        tab = J.project_basis(np.clip(b, *BOUNDS))
        X = np.concatenate([tab[:, 0] @ A.T, tab[:, 1] @ A.T], axis=1)  # (NCOMP, 2*nr)
        yy = y - mbh * X[1] - (0.0 if ups is None else ups * X[0])
        cols = ([0] if ups is None else []) + list(range(2, J.NCOMP))
        x, _ = nnls((X[cols] / sy).T, yy / sy)
        cf = np.zeros(J.NCOMP); cf[cols] = x; cf[1] = mbh
        if ups is not None:
            cf[0] = ups
        pred = cf @ X
        s_obs = np.concatenate([obs[:, 0], obs[:, 2]]); ds = np.concatenate([obs[:, 1], obs[:, 3]])
        return float(np.sum(((np.sqrt(pred) - s_obs) / ds) ** 2)), cf, pred
    if b0 is not None:
        c, cf, pred = solve(np.asarray(b0, float))
        return c, cf, np.asarray(b0, float), pred
    best = None
    for start in ([0.0, 0.0, 0.0, 0.0], [-0.3, 0.0, 0.1, 0.2], *starts):
        r = minimize(lambda b: solve(b)[0] + 1e3 * np.sum(np.clip(np.abs(b - 0.0) - 0.85, 0, None) ** 2), start,
                     method="Nelder-Mead", options={"xatol": 2e-3, "fatol": 1e-3, "maxfev": 600})
        best = r if best is None or r.fun < best.fun else best
    b = np.clip(best.x, *BOUNDS)
    c, cf, pred = solve(b)
    return c, cf, b, pred


if STAGE == "truth":
    out = {}
    for sname, samp in (("hq", HQ), ("qa", QA)):
        obs, A = ring_data(samp)
        out[f"obs_rings_{sname}"] = [dict(r=f"{a}-{b}", N=int(o[4]), sR=round(o[0], 2), dsR=round(o[1], 2), sT=round(o[2], 2), dsT=round(o[3], 2))
                                     for (a, b), o in zip(RINGS, obs)]
        scan, bs = {}, []
        for mb in (0.0, 1e4, 2e4, 3e4, 4.5e4, 6e4, 8e4):
            # ups free: it is degenerate with the wide dark shells in this toy (best fits put ups -> 0; mass is mass here)
            c, cf, b, pred = fit_rings(obs, A, mb, starts=bs)
            bs.append(b)
            scan[int(mb)] = dict(chi2=round(c, 2), beta_nodes=b.round(3).tolist(), ups=round(cf[0], 3), md=cf[2:].round(0).tolist(),
                                 M_dark_lt_10as=round(float(J.mass(dict(ups=0, mbh=0, md=cf[2:]), np.array([10 * J.PC]))[0])))
            if mb == MBH:
                out[f"truth_{sname}"] = dict(coef=cf.tolist(), beta=b.tolist(), chi2=c, n=2 * len(RINGS),
                                            pred_sR=np.sqrt(pred[:len(RINGS)]).round(2).tolist(), pred_sT=np.sqrt(pred[len(RINGS):]).round(2).tolist())
            print(sname, int(mb), scan[int(mb)], f"{time.time()-T0:.0f}s", flush=True)
        out[f"observed_mbh_scan_{sname}"] = scan
    dump(out, "fc_truth.json")
    sys.exit()

TRUTH = json.load(open("fc_truth.json"))
CT = np.array(TRUTH["truth_hq"]["coef"])
BT = np.array(TRUTH["truth_hq"]["beta"])

# ================= rows for the data/likelihood options =================
PA = np.radians(104.3)
U1 = (np.sin(PA), np.cos(PA))
U2 = (np.cos(PA), -np.sin(PA))


def comp_rows(idx, kind):
    if kind == "RT":
        o, n = np.ones(len(idx)), np.zeros(len(idx))
        return [(idx, o, n, eR2[idx]), (idx, n, o, eT2[idx])]
    rows = []
    for cE, cN in (U1, U2):
        wR = (cE * uE[idx] + cN * uN[idx]) ** 2
        rows.append((idx, wR, 1 - wR, (cE * eE[idx]) ** 2 + (cN * eN[idx]) ** 2))
    return rows


class Rows:
    def __init__(self):
        self.parts, self.ng = [], 0

    def add(self, idx, kind, groups=None, wt=1.0):
        lab = np.arange(len(idx)) if groups is None else np.unique(groups, return_inverse=True)[1]
        nl = lab.max() + 1
        for k, (i, wR, wT, e2) in enumerate(comp_rows(idx, kind)):
            self.parts.append((i, self.ng + lab + k * nl, wR, wT, e2, np.full(len(i), float(wt))))
        self.ng += 2 * nl

    def done(self):
        self.st, self.grp, self.wR, self.wT, self.e2, self.wt = (np.concatenate([p[k] for p in self.parts]) for k in range(6))
        self.Rs = R[self.st]
        self.n = np.bincount(self.grp, self.wt, self.ng)
        self.Rg = np.bincount(self.grp, self.wt * self.Rs, self.ng) / self.n
        self.shell = np.digitize(self.Rg, SHELLS[1:-1])
        return self

    def comp_S(self, tab):
        """(NCOMP, ng) group-averaged sigma^2 per unit coefficient."""
        t = J.interp_tab(tab, self.Rs)  # (NCOMP, 2, nrows)
        v = t[:, 0] * self.wR + t[:, 1] * self.wT
        return np.array([np.bincount(self.grp, self.wt * vc, self.ng) for vc in v]) / self.n


def outer_rows(rows, sample, rmin):
    idx = np.nonzero(sample & (R >= rmin))[0]
    rows.add(idx[rng.random(len(idx)) < 0.1], "RT", None, wt=10.0)  # shortcut: 10% subsample x10; exact in expectation


def rings_of(idx, n):
    o = idx[np.argsort(R[idx])]
    return o, np.arange(len(o)) // n


def build(option):
    rows = Rows()
    if option == "i_prod_apertures_hq":
        c = np.nonzero(HQ & (R < 30))[0]
        rows.add(c, "cart", AP[c])
        outer_rows(rows, HQ, 30)
    elif option in ("ii_rings150_hq", "iii_rings150_qa", "iv_rings150_RT_qa"):
        s = HQ if option.endswith("hq") else QA
        c, lab = rings_of(np.nonzero(s & (R < 20))[0], 150)
        rows.add(c, "RT" if "RT" in option else "cart", lab)
        m = np.nonzero(s & (R >= 20) & (R < 30))[0]
        rows.add(m, "cart", AP[m])
        outer_rows(rows, s, 30)
    elif option == "iv_star_RT_qa":
        rows.add(np.nonzero(QA & (R < 30))[0], "RT", None)
        outer_rows(rows, QA, 30)
    return rows.done()


PN = ["M_BH", "ups"] + [f"m_dark_{a}pc" for a in J.AJ] + [f"beta_{n}" for n in ("3as", "15as", "60as", "200as")]


def design(rows):
    tab = J.project_basis(BT)
    Sc = rows.comp_S(tab)
    Sg = CT @ Sc
    D = [Sc[1], Sc[0]] + [Sc[k] for k in range(2, J.NCOMP)]
    for k in range(4):
        bp, bm = BT.copy(), BT.copy()
        bp[k] += 0.02; bm[k] -= 0.02
        D.append(CT @ (rows.comp_S(J.project_basis(bp)) - rows.comp_S(J.project_basis(bm))) / 0.04)
    D = np.array(D)
    Wg = np.bincount(rows.grp, 0.5 * rows.wt / (Sg[rows.grp] + rows.e2) ** 2, rows.ng)  # Fisher weight per group
    return Sg, Sc, D, Wg


def fisher(Sg, D, Wg, shell, s_sys=0.0, fixed=(), extra_info=0.0):
    keep = [k for k in range(len(D)) if PN[k] not in fixed]
    Dk = D[keep]
    if s_sys > 0:
        Dk = np.vstack([Dk] + [np.where(shell == k, 2 * np.sqrt(Sg), 0.0) for k in range(NSH)])
    F = (Dk * Wg) @ Dk.T
    if s_sys > 0:
        F[len(keep):, len(keep):] += np.eye(NSH) / s_sys ** 2
    F[0, 0] += extra_info
    F = F + np.diag(1e-9 * np.diag(F) + 1e-30)  # numerical guard only
    C = np.linalg.inv(F)
    return F, C, float(np.sqrt(C[0, 0]) / (MBH * np.log(10)))


def asimov(rows, Sg_t, Wg, alt, s_sys=0.0, b_free=True, b_start=None, return_coef=False):
    """Fisher-metric Delta chi2 = min over alt nuisances of sum_g Wg (S_t - S_alt)^2.
    alt 'free_dark': no point mass, all dark shells + ups free (>= 0).  alt 'dark0.2': the point mass is replaced by an
    equal-mass Plummer a = 0.2 pc added on top of the truth's 0.2 pc component; other dark shells + ups free."""
    sq = np.sqrt(Wg)

    def solve(b):
        Sc = rows.comp_S(J.project_basis(np.clip(b, *BOUNDS)))
        y = Sg_t.copy()
        cols = [0] + list(range(2, J.NCOMP))
        X = [Sc[c] for c in cols]
        if alt == "dark0.2":
            y = y - MBH * Sc[I02]
        if s_sys > 0:
            for k in range(NSH):
                col = np.where(rows.shell == k, 2 * np.sqrt(Sg_t), 0.0)
                X += [col, -col]
        A = np.array(X).T * sq[:, None]
        yy = y * sq
        if s_sys > 0:
            pen = np.zeros((NSH, A.shape[1]))
            for k in range(NSH):
                pen[k, len(cols) + 2 * k] = 1 / s_sys
                pen[k, len(cols) + 2 * k + 1] = -1 / s_sys
            A = np.vstack([A, pen]); yy = np.concatenate([yy, np.zeros(NSH)])
        Q, Rm = np.linalg.qr(A)
        x, rn = nnls(Rm, Q.T @ yy)
        resid = float(yy @ yy - (Q.T @ yy) @ (Q.T @ yy) + rn ** 2)
        return resid, x
    b0 = BT if b_start is None else np.asarray(b_start, float)
    if not b_free:
        d, x = solve(b0)
        return (d, b0, x) if return_coef else (d, b0)
    r = minimize(lambda b: solve(b)[0], b0, method="Nelder-Mead", options={"xatol": 2e-3, "fatol": 1e-3, "maxfev": 300})
    b = np.clip(r.x, *BOUNDS)
    return (float(r.fun), b, solve(b)[1]) if return_coef else (float(r.fun), b)


if STAGE == "bulk":
    opt = sys.argv[2]
    rows = build(opt)
    Sg, Sc, D, Wg = design(rows)
    out = dict(option=opt, n_stars={f"R<{b}": int(round(np.sum(rows.wt[rows.Rs < b]) / 2)) for b in (3, 10, 20)},
               n_groups_inside_10as=int(np.sum(rows.Rg < 10) // 2))
    shell_stat = [float(1 / np.sqrt(np.sum(Wg[rows.shell == k] * 4 * Sg[rows.shell == k]))) if np.any(rows.shell == k) else None
                  for k in range(NSH)]
    out["shell_sigma_stat_kms"] = shell_stat
    out["lnM_info_by_shell_unmarg"] = [float(np.sum((Wg * (D[0] * MBH) ** 2)[rows.shell == k])) for k in range(NSH)]
    for s in (0.0, 0.2, 0.4, 0.7, 1.0):
        F, C, sig = fisher(Sg, D, Wg, rows.shell, s)
        out[f"sig_log10M_sys{s}"] = round(sig, 4)
        if s in (0.0, 0.4):
            out[f"corr_M_sys{s}"] = dict(zip(PN, (C[0, :len(PN)] / np.sqrt(C[0, 0] * np.diag(C)[:len(PN)])).round(2).tolist()))
            out[f"F_sys{s}"] = F.tolist()
    for s in (0.0, 0.2, 0.4, 1.0):  # Grid-v3-like rigid dark template (dark shell masses fixed): where the bulk 'power' comes from
        out[f"sig_log10M_rigid_dark_sys{s}"] = round(fisher(Sg, D, Wg, rows.shell, s, fixed=PN[2:9])[2], 4)
    loo = {}
    for k in range(NSH):
        sel = rows.shell != k
        loo[f"{SHELLS[k]}-{SHELLS[k+1]}"] = round(fisher(Sg[sel], D[:, sel], Wg[sel], rows.shell[sel], 0.0, fixed=PN[2:9])[2], 4)
    out["sig_log10M_rigid_dark_leave_shell_out_sys0.0"] = loo
    # per-shell likelihood temperature tau_k = 1 + s^2 / sigma_stat,k^2 (errors in shell k inflated by sqrt(tau_k))
    for s in (0.4, 1.0):
        tau = np.array([1 + s ** 2 / st ** 2 if st else 1.0 for st in shell_stat])
        Wt = Wg / tau[rows.shell]
        out[f"tau_shell_s{s}"] = tau.round(1).tolist()
        out[f"sig_log10M_temperature_s{s}"] = round(fisher(Sg, D, Wt, rows.shell, 0.0)[2], 4)
        out[f"sig_log10M_rigid_dark_temperature_s{s}"] = round(fisher(Sg, D, Wt, rows.shell, 0.0, fixed=PN[2:9])[2], 4)
    out["sig_log10M_isotropic_sys0"] = round(fisher(Sg, D, Wg, rows.shell, 0.0, fixed=PN[9:])[2], 4)
    out["sig_log10M_all_nuis_fixed"] = round(float(1 / np.sqrt(np.sum(Wg * D[0] ** 2)) / (MBH * np.log(10))), 4)
    # where the M_BH information sits once nuisances are free: leave one data shell out
    for s in (0.0, 0.4):
        loo = {}
        for k in range(NSH):
            sel = rows.shell != k
            loo[f"{SHELLS[k]}-{SHELLS[k+1]}"] = round(fisher(Sg[sel], D[:, sel], Wg[sel], rows.shell[sel], s)[2], 4)
        out[f"sig_log10M_leave_shell_out_sys{s}"] = loo
    for alt in ("free_dark", "dark0.2"):
        for s in (0.0, 0.4):
            d, b = asimov(rows, Sg, Wg, alt, s, b_free=(s == 0.0 or alt == "dark0.2"))
            out[f"dchi2_point_vs_{alt}_sys{s}"] = round(d, 2)
            print(opt, alt, s, round(d, 2), b.round(3), f"{time.time()-T0:.0f}s", flush=True)
    dump(out, f"fc_bulk_{opt}.json")
    print(opt, {k: v for k, v in out.items() if k.startswith(("sig_", "dchi2", "n_"))}, f"{time.time()-T0:.0f}s")
    sys.exit()

# ================= stage df: velocity-distribution shape, high-velocity tail, fast-star escape =================
BH = (0.05, 0.44)  # Henault-Brunet+26 IMBH position relative to AvdM10, arcsec (E, N)
NAMES = dict(zip([532867, 475236, 1422379, 476492, 509644, 476467, 510061], "ABCDEFG"))
if STAGE == "df":
    out = {}
    J.use_cusp(float(sys.argv[2]) if len(sys.argv) > 2 else 1.0, 0.6)
    out["tracer_cusp"] = dict(J.CUSP)
    obs, A = ring_data(HQ)
    obs, A = obs[:8], A[:8]  # R < 50": the isotropic truth cannot fit the radially anisotropic outer rings
    c_iso, cf_iso, _, _ = fit_rings(obs, A, MBH, b0=[0, 0, 0, 0])
    p_iso = dict(ups=cf_iso[0], mbh=MBH, md=cf_iso[2:])
    rows = build("iv_star_RT_qa")
    tab0 = J.project_basis(np.zeros(4))
    Sg_t = cf_iso @ rows.comp_S(tab0)
    Wg = np.bincount(rows.grp, 0.5 * rows.wt / (Sg_t[rows.grp] + rows.e2) ** 2, rows.ng)
    d_alt, _, x = asimov(rows, Sg_t, Wg, "dark0.2", 0.0, b_free=False, b_start=np.zeros(4), return_coef=True)
    md_alt = x[1:8].copy()
    md_alt[1] += MBH
    p_alt = dict(ups=x[0], mbh=0.0, md=md_alt)
    out["isotropic_truth"] = dict(chi2_rings_hq=round(c_iso, 2), ups=round(cf_iso[0], 3), md=cf_iso[2:].round(0).tolist())
    out["isotropic_alt_dark0.2"] = dict(ups=round(x[0], 3), md=md_alt.round(0).tolist(), gauss_dchi2_star_level_qa=round(d_alt, 2))
    variants = {"point": p_iso, "dark": p_alt, "point_up": dict(p_iso, mbh=MBH * 1.1), "point_dn": dict(p_iso, mbh=MBH / 1.1)}
    dfs = {k: J.eddington(p) for k, p in variants.items()}
    tabs = {k: np.tensordot(J.coef(p), tab0, 1) for k, p in variants.items()}
    out["eddington_nu_recovered_over_tracer"] = {k: v["nu_ratio"] for k, v in dfs.items()}
    RR = [(0, 1), (1, 2), (2, 3), (3, 5), (5, 7.5), (7.5, 10), (10, 15), (15, 20)]
    VC = (40, 50, 60, 70, 80)
    wgt = 2 * np.pi * J.WV * (J.WV[1] - J.WV[0])
    v2d = np.hypot(pmE, pmN)
    tot = dict(twoKL_shape=0.0, twoKL_gauss=0.0, I_lnM_shape=0.0, I_lnM_gauss=0.0)
    tail, rings = {}, []
    for a0, a1 in RR:
        m = QA & (R >= a0) & (R < a1)
        n = int(m.sum())
        Rm = float(np.sqrt(np.mean(R[m] ** 2)))
        e = float(np.sqrt(np.median((eR2[m] + eT2[m]) / 2)))
        P = {k: J.pm_dist(dfs[k], Rm, e) for k in dfs}
        var = {k: 0.5 * np.sum(wgt * P[k] * J.WV ** 2) for k in P}
        jeans = {k: float(J.interp_tab(tabs[k], np.array([Rm])).mean()) for k in ("point", "dark")}
        pt, pa = np.clip(P["point"], 1e-300, None), np.clip(P["dark"], 1e-300, None)
        kl_s = float(np.sum(wgt * pt * np.log(pt / pa)))
        r_ = var["point"] / var["dark"]
        kl_g = float(r_ - 1 - np.log(r_))  # 2 isotropic Gaussian components
        dlnp = (np.log(np.clip(P["point_up"], 1e-300, None)) - np.log(np.clip(P["point_dn"], 1e-300, None))) / (2 * np.log(1.1))
        I_s = float(np.sum(wgt * pt * dlnp ** 2))
        I_g = float(((var["point_up"] - var["point_dn"]) / (2 * np.log(1.1))) ** 2 / var["point"] ** 2)
        tot["twoKL_shape"] += 2 * n * kl_s; tot["twoKL_gauss"] += 2 * n * kl_g
        tot["I_lnM_shape"] += n * I_s; tot["I_lnM_gauss"] += n * I_g
        for v in VC:
            for k in ("point", "dark"):
                frac = float(np.sum((wgt * P[k])[J.WV > v]))
                for lim in (3, 10):
                    if a1 <= lim:
                        tail[(lim, v, k)] = tail.get((lim, v, k), 0.0) + n * frac
            for lim in (3, 10):
                if a1 <= lim:
                    tail[(lim, v, "obs_qa")] = tail.get((lim, v, "obs_qa"), 0) + int(np.sum(m & (v2d > v)))
                    tail[(lim, v, "obs_hq")] = tail.get((lim, v, "obs_hq"), 0) + int(np.sum(m & HQ & (v2d > v)))
        rings.append(dict(r=f"{a0}-{a1}", N_qa=n, sig1d_DF_point=round(float(np.sqrt(var["point"] - e ** 2)), 2),
                          sig1d_jeans_point=round(float(np.sqrt(jeans["point"])), 2), sig1d_DF_dark=round(float(np.sqrt(var["dark"] - e ** 2)), 2),
                          twoKL_per_star_shape=round(2 * kl_s, 5), twoKL_per_star_gauss=round(2 * kl_g, 5),
                          I_lnM_per_star_shape=round(I_s, 5), I_lnM_per_star_gauss=round(I_g, 5)))
    out["rings_qa"] = rings
    out["sum_R<20_qa"] = {k: round(v, 2) for k, v in tot.items()}
    out["sum_R<20_qa"]["shape_over_gauss_I_lnM"] = round(tot["I_lnM_shape"] / tot["I_lnM_gauss"], 2)
    tp = {}
    for lim in (3, 10):
        for v in VC:
            bg = 0.0026 * np.pi * lim ** 2  # Haeberle+24 fast-star field-contaminant density (arcsec^-2), added to both
            mt, ma = tail[(lim, v, "point")] + bg, tail[(lim, v, "dark")] + bg
            n = tail[(lim, v, "obs_qa")]
            tp[f"R<{lim}_v2D>{v}"] = dict(mu_point=round(mt, 2), mu_dark=round(ma, 2), obs_qa=n, obs_hq=tail[(lim, v, "obs_hq")],
                                          asimov_dchi2=round(2 * (mt * np.log(mt / ma) - (mt - ma)), 2),
                                          observed_dchi2_dark_minus_point=round(2 * (n * np.log(mt / ma) - (mt - ma)), 2))
    out["tail_counts_qa"] = tp
    psi = {k: J.potential(p) for k, p in (("point", p_iso), ("dark", p_alt), ("none", dict(p_iso, mbh=0.0)))}
    fs = {}
    for i in np.nonzero(FAST)[0]:
        Rb = float(np.hypot(xE[i] - BH[0], yN[i] - BH[1]))
        lr = np.log(Rb * J.PC)
        ps = {k: float(np.interp(lr, np.log(J.RG), v)) for k, v in psi.items()}
        fs[NAMES[int(z["ids"][i])]] = dict(R_from_BH=round(Rb, 2), v2D=round(float(v2d[i]), 1), hq=bool(HQ[i]),
                                           vesc_point=round(np.sqrt(2 * ps["point"]), 1), vesc_dark=round(np.sqrt(2 * ps["dark"]), 1),
                                           vesc_no_central_mass=round(np.sqrt(2 * ps["none"]), 1),
                                           Mmin_point=round(max(0.0, (0.5 * float(v2d[i]) ** 2 - ps["none"]) * Rb * J.PC / J.G)))
    out["fast_star_escape"] = fs
    dump(out, f"fc_df_cusp{J.CUSP['rb']}.json")
    print(json.dumps({k: out[k] for k in ("isotropic_truth", "isotropic_alt_dark0.2", "sum_R<20_qa", "eddington_nu_recovered_over_tracer")}))
    print(json.dumps(out["rings_qa"][:4]))
    print(json.dumps(tp))
    print(json.dumps(fs), f"{time.time()-T0:.0f}s")
    sys.exit()

# ================= stage acc: statistical projected-acceleration likelihood (+ combination) =================
if STAGE == "acc":
    KMAS = 4.74047 * 5.494  # km/s per mas/yr
    out = {}
    zz = np.concatenate([[0], np.logspace(-4, np.log10(5), 400)])  # LOS depth (pc), one side (symmetric)
    dzz = np.gradient(zz)
    Rb_all = np.hypot(xE - BH[0], yN - BH[1])
    sv_all = np.sqrt((z["eE_raw"] ** 2 + z["eN_raw"] ** 2) / 2)
    for sname, samp in (("hq", HQ), ("qa", QA)):
        for lim in (1, 2, 3, 5):
            sel = np.nonzero(samp & (Rb_all < lim))[0]
            Rpc = Rb_all[sel] * J.PC
            for kfac, lab in ((2 * np.sqrt(15), "uniform"), (np.sqrt(15), "x0.5"), (2 * np.sqrt(15) / 4, "x0.25")):
                sa = kfac * sv_all[sel] / z["baseline"][sel]  # km/s/yr; quadratic-term error for uniform epochs
                I_tot, kl_tot, nsig = 0.0, 0.0, 0
                for Rk, sk in zip(Rpc, sa):
                    r = np.sqrt(Rk ** 2 + zz ** 2)
                    wz = J.nu(r) * dzz
                    wz /= wz.sum()
                    a_pt = J.G * MBH * Rk / r ** 3 * J.KMS_YR
                    a_dk = J.G * J.plum(MBH, 0.2, r) * Rk / r ** 3 * J.KMS_YR
                    ag = np.linspace(-7 * sk, a_pt.max() + 7 * sk, 1200)
                    phi = np.exp(-0.5 * ((ag[:, None] - a_pt[None, :]) / sk) ** 2) / (sk * np.sqrt(2 * np.pi))
                    L = phi @ wz
                    dL = (phi * (ag[:, None] - a_pt[None, :]) * a_pt[None, :] / sk ** 2) @ wz
                    Ld = (np.exp(-0.5 * ((ag[:, None] - a_dk[None, :]) / sk) ** 2) / (sk * np.sqrt(2 * np.pi))) @ wz
                    da = ag[1] - ag[0]
                    Lc = np.clip(L, 1e-300, None)
                    I_tot += float(np.sum(dL ** 2 / Lc) * da)
                    kl_tot += float(np.sum(L * np.log(Lc / np.clip(Ld, 1e-300, None))) * da)
                    nsig += int(a_pt.max() > 3 * sk)
                out[f"{sname}_R<{lim}_{lab}"] = dict(N=len(sel), median_sig_a_mas_yr2=round(float(np.median(sa / KMAS)), 4),
                                                     N_amax_gt_3sig=nsig,
                                                     sig_log10M=round(float(1 / np.sqrt(I_tot) / np.log(10)), 3) if I_tot > 0 else None,
                                                     dchi2_point_vs_dark=round(2 * kl_tot, 2))
                print(sname, lim, lab, out[f"{sname}_R<{lim}_{lab}"], flush=True)
    out["fast_star_sig_a_uniform_estimate_mas_yr2"] = {
        NAMES[int(z["ids"][i])]: round(float(2 * np.sqrt(15) * sv_all[i] / z["baseline"][i] / KMAS), 4) for i in np.nonzero(FAST)[0]}
    # combination with the bulk star-level Fisher (iv_star_RT_qa): add the acceleration lnM information to F[M,M]
    bulk = json.load(open("fc_bulk_iv_star_RT_qa.json"))
    comb = {}
    for key in ("qa_R<5_uniform", "qa_R<5_x0.5", "qa_R<5_x0.25"):
        I_acc = (1 / (out[key]["sig_log10M"] * np.log(10))) ** 2 if out[key]["sig_log10M"] else 0.0
        for s in ("0.0", "0.4"):
            F = np.array(bulk[f"F_sys{s}"])
            F[0, 0] += I_acc / MBH ** 2
            C = np.linalg.inv(F + np.diag(1e-9 * np.diag(F)))
            comb[f"{key}+bulk_sys{s}"] = round(float(np.sqrt(C[0, 0]) / (MBH * np.log(10))), 3)
    out["combined_with_bulk_iv_star"] = comb
    dump(out, "fc_acc.json")
    print(json.dumps(comb), json.dumps(out["fast_star_sig_a_uniform_estimate_mas_yr2"]), f"{time.time()-T0:.0f}s")
