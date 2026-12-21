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


def asimov(rows, Sg_t, Wg, alt, s_sys=0.0, b_free=True):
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
    if not b_free:
        return solve(BT)[0], BT
    r = minimize(lambda b: solve(b)[0], BT, method="Nelder-Mead", options={"xatol": 2e-3, "fatol": 1e-3, "maxfev": 300})
    return float(r.fun), np.clip(r.x, *BOUNDS)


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
    out["sig_log10M_rigid_dark_sys0"] = round(fisher(Sg, D, Wg, rows.shell, 0.0, fixed=PN[2:9])[2], 4)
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
