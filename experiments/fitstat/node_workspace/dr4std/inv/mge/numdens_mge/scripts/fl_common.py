"""Shared helpers for the numbered MGE plots (numdens/mge/scripts, output in mge/plots); imported by NN_*.py, not run directly.

Reuses existing measurements (nothing is remeasured):
  data/binned_q.npz, data/raw_points.csv     per-tracer m=2 shape points q(R) of the v5 fit (figs_v5.shape_tracers, archived)
  products/mge_v5_fiducial.ecsv              the v5 MGE (14 Gaussians; exported sky-frame PA_twist convention)
Shape families (fitted shape tracers only; check / held-out sets are not used):
  HST star counts   oMEGACat
  ground light      DECam, DECam-raw, WFI V120
  Gaia star counts  Gaia bright, Gaia all, S8 (20-45')
Cuts: points need a significant a2 (sig_ok), valid slope (ok) and error dq < DQ_MAX = 0.06 (larger errors carry no information).
Binning: per family, inverse-variance mean of q in log-R bins (4 per decade; error = 1/sqrt(sum w); bin R = weighted
geometric mean).  The shape errors already include the D53 rescaling of the v5 fit.
"""
import sys
from pathlib import Path
import numpy as np
from astropy.table import Table
import matplotlib
matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import DATA, PRODUCTS, LIT  # noqa: E402
import plot_helpers as PH  # noqa: E402
FIG = PH.PLOTS
FIG.mkdir(exist_ok=True)

FAM = {"oMEGACat": "HST star counts", "DECam": "ground light", "DECam-raw": "ground light", "WFI V120": "ground light",
       "Gaia bright": "Gaia star counts", "Gaia all": "Gaia star counts", "S8": "Gaia star counts"}
STYLE = {"HST star counts": ("^", "mediumpurple"), "ground light": ("o", "seagreen"), "Gaia star counts": ("s", "dodgerblue")}
# legend names: the datasets that survive the cuts and binning (03/04): oMEGACat; DECam-raw + WFI V120 (both in the 250'' and 409'' bins);
# Gaia 'bright' (G<18) and 'all' (VB21 members) + S8 (DR3 members, 22-41' annuli; mixed with VB21 in the 1340'' bin)
LABEL = {"HST star counts": "oMEGACat HST star counts", "ground light": "DECam + WFI images (not fitted)",
         "Gaia star counts": "Gaia members, VB21 + DR3 (star counts)"}
DQ_MAX, BINS_PER_DEX, PA_KIN = 0.06, 4, 104.3
RENUKA = {"theirs": np.array([[1, .990], [2, .990], [5, .990], [10, .990], [15, .988], [20, .985], [30, .983], [50, .978], [100, .970], [150, .962], [200, .952], [250, .940], [300, .928], [400, .900], [500, .886], [600, .883], [800, .893], [1000, .925], [1200, .940], [1600, .943]]),
          "ours": np.array([[1, .993], [3, .985], [5, .980], [10, .977], [20, .965], [30, .945], [40, .920], [50, .890], [70, .868], [100, .866], [200, .862], [300, .858], [400, .860], [600, .872], [800, .885], [1000, .900], [1600, .955]])}


def save(fig, name, **data):
    """Save plots/<name>.png (dpi 160) and plots/<name>.npz of the plotted data; the rc is never touched."""
    PH.save(fig, name + ".png", data)


def binned():
    """dict family -> array (4, nbin): R, q, dq, n_points (first-order points of the v5 fit, 4 log bins per decade; data/binned_q.npz, made by the archived figs_v5.shape_tracers chain)."""
    z = np.load(DATA / "binned_q.npz"); return {k: z[k] for k in z.files}


def v5_table(name="mge_v5_fiducial.ecsv"):
    return Table.read(PRODUCTS / name, format="ascii.ecsv")


def sb_map(tab, xw, yn):
    """Sky-frame SB at (x_West, y_North) arcsec; Gaussian j has major-axis PA = 104.3 - PA_twist_j (N through E)."""
    out = np.zeros(np.broadcast(xw, yn).shape)
    for Ij, sj, qj, tw in zip(*(np.array(tab[k], float) for k in ("I", "sigma", "q", "PA_twist"))):
        p = np.radians(PA_KIN - tw)
        u = -xw * np.sin(p) + yn * np.cos(p)
        v = -xw * np.cos(p) - yn * np.sin(p)
        out += Ij * np.exp(-0.5 * (u ** 2 + (v / qj) ** 2) / sj ** 2)
    return out


def isophote_q(tab, R, n=360, rdef="major"):
    """b/a of the model isophote through major-axis radius R [arcsec] (major axis at PA 104.3): the isophote I(x,y) = I(R along the major axis)
    is traced in n directions from the centre (bisection on the radius); b/a = min radius / max radius (exact for an ellipse; correct while
    the isophote's axes lie along 104.3 and 14.3, true for v5 where all PA_twist = 0)."""
    d = np.array([-np.sin(np.radians(PA_KIN)), np.cos(np.radians(PA_KIN))])
    th = np.linspace(0, 2 * np.pi, n, endpoint=False); ux, uy = np.cos(th), np.sin(th)
    out = []
    for r in np.atleast_1d(R).astype(float):
        L = sb_map(tab, r * d[0], r * d[1])
        lo = np.full(n, r * 0.2); hi = np.full(n, r * 1.6)
        for _ in range(50):
            mid = np.sqrt(lo * hi); big = sb_map(tab, mid * ux, mid * uy) > L
            lo = np.where(big, mid, lo); hi = np.where(big, hi, mid)
        rr = np.sqrt(lo * hi); out.append(rr.min() / rr.max())
    return np.array(out)


GEYER_LABEL = "Geyer et al. 1983 (not fitted)"


def legend(ax, **kw):
    """ax.legend with the Geyer et al. 1983 entry placed right after the DECam + WFI (surface brightness) entry, when both are present."""
    h, l = ax.get_legend_handles_labels()
    if GEYER_LABEL in l and LABEL["ground light"] in l:
        i = l.index(GEYER_LABEL); hg, lg = h.pop(i), l.pop(i)
        j = l.index(LABEL["ground light"]) + 1; h.insert(j, hg); l.insert(j, lg)
    for lab in (CAL_LABEL, PAN_LABEL):   # digitised literature star counts: grouped after our Gaia star-count entry
        if lab in l and LABEL["Gaia star counts"] in l:
            i = l.index(lab); hh, ll = h.pop(i), l.pop(i)
            j = l.index(LABEL["Gaia star counts"]) + 1 + (lab == PAN_LABEL and CAL_LABEL in l); h.insert(j, hh); l.insert(j, ll)
    return ax.legend(h, l, **kw)


def geyer_bins():
    """Geyer, Hopp & Nelles 1983 binned crosses (digitised, plots/data/geyer83/geyer83_ngc5139.csv): arrays R, q, q_err (bar half-length)."""
    import pandas as pd
    d = pd.read_csv(LIT / "geyer83" / "geyer83_ngc5139.csv", comment="#")
    d = d[d["kind"] == "bin"]
    return d["R_arcsec"].values, d["q"].values, d["q_err"].values



def plot_geyer(ax):
    R, q, e = geyer_bins()
    ax.errorbar(R, q, e, fmt="D", mfc="none", color="0.55", mec="0.55", ms=6, capsize=2, lw=1.0, label=GEYER_LABEL, zorder=1)
    return np.array([R, q, e])


CAL_LABEL, PAN_LABEL = "Calamida et al. 2020 (not fitted)", "Pancino et al. 2003 (not fitted)"


def literature_counts():
    """Digitised literature star-count ellipticities (plots/data/calamida20/calamida20_ellipticity.csv; checks, not fitted): DataFrame source in
    {calamida20, pancino03}, R_arcsec, q, q_err (NaN for calamida20).  The Geyer rows of that file are left out (use geyer_bins)."""
    import pandas as pd
    d = pd.read_csv(LIT / "calamida20" / "calamida20_ellipticity.csv", comment="#")
    return d[d["source"].isin(["calamida20", "pancino03"])].reset_index(drop=True)


def plot_literature_counts(ax):
    """Open grey markers for Calamida+2020 (pentagons, no bars) and Pancino+2003 (down triangles, bars); returns the DataFrame."""
    d = literature_counts()
    c = d[d["source"] == "calamida20"]; p = d[d["source"] == "pancino03"]
    ax.plot(c["R_arcsec"], c["q"], "p", mfc="none", mec="0.55", ms=8, label=CAL_LABEL, zorder=1)
    ax.errorbar(p["R_arcsec"], p["q"], p["q_err"], fmt="v", mfc="none", color="0.55", mec="0.55", ms=7, capsize=2, lw=1.0, label=PAN_LABEL, zorder=1)
    return d


S10_TABLE = DATA / "s10_q_table.csv"


def omegacat_deep(trusted=True):
    """Deep oMEGACat shape (S10 table): arrays R, q, err (stat and sys in quadrature) for rows with trusted == True (or False)."""
    import pandas as pd
    d = pd.read_csv(S10_TABLE); d = d[d["trusted"].astype(bool) == trusted]
    return d["R"].values, d["q"].values, np.hypot(d["q_err_stat"], d["q_err_sys"]).values


def binned_deep():
    """binned() with the HST-star-counts family replaced by the trusted deep oMEGACat points (4, n): R, q, err, 1."""
    B = dict(binned()); R, q, e = omegacat_deep(True)
    B["HST star counts"] = np.array([R, q, e, np.ones_like(R)]); return B


HST_WEAK_LABEL = r"oMEGACat HST, weak (72, 89$''$)"


SHOW = {"Fiducial": "Old", "Refit": "Refit"}   # plot labels (user, 2026-10-28): the Fiducial is shown as "Old"


def plot_shape_data(ax, P, ms=7, checks=True):
    """The shape data on one axes, the same on every numbered plot: FITTED data in colour (oMEGACat HST S12 safe 111-265'' filled, its caution points 72/89'' fitted with larger errors, same marker;
    Gaia members bins blue squares), CHECK-ONLY data (DECam + WFI bins, Geyer+83, Calamida+20, Pancino+03) as light-grey open markers labelled "(not fitted)".  P = shape_points.reconciled_shape().
    Returns a dict of the plotted arrays (for the npz)."""
    d = P["rows"]; B = P["binned"]; out = {}
    cau = d[(d.family == "HST star counts") & (d.kind == "caution")]; sf = d[(d.family == "HST star counts") & (d.kind == "main")]
    col = STYLE["HST star counts"][1]
    ax.errorbar(sf.R, sf.q, sf.err, fmt="^", color=col, ms=ms, capsize=2, lw=1.2, label=LABEL["HST star counts"])
    ax.errorbar(cau.R, cau.q, cau.err, fmt="^", color=col, ms=ms, capsize=2, lw=1.2)     # 72, 89'': fitted, larger errors; one legend entry (user, 2026-10-28)
    R, q, e, n = B["Gaia star counts"]
    ax.errorbar(R, q, e, fmt="s", color=STYLE["Gaia star counts"][1], ms=ms, capsize=2, lw=1.2, label=LABEL["Gaia star counts"])
    out.update(hst_safe_R_q_err=np.array([sf.R, sf.q, sf.err]), hst_caution_R_q_err=np.array([cau.R, cau.q, cau.err]), gaia_members_R_q_err_n=B["Gaia star counts"])
    if checks:      # checks=False: fitted data only
        R2, q2, e2, n2 = B["ground light"]
        ax.errorbar(R2, q2, e2, fmt="o", mfc="none", color="0.55", mec="0.55", ms=ms, capsize=2, lw=1.0, label=LABEL["ground light"], zorder=1)
        G = plot_geyer(ax); plot_literature_counts(ax)
        out.update(decam_wfi_check_R_q_err_n=B["ground light"], geyer83_check_R_q_err=G)
    return out


def shape_legend(ax, **kw):
    """Legend below the axes, entries in the order drawn by plot_shape_data (fitted first, then the checks); curves (Fiducial, Refit, ...) last."""
    h, l = ax.get_legend_handles_labels()
    order = [LABEL["HST star counts"], HST_WEAK_LABEL, LABEL["Gaia star counts"], LABEL["ground light"], GEYER_LABEL, CAL_LABEL, PAN_LABEL]
    idx = [l.index(x) for x in order if x in l] + [i for i, x in enumerate(l) if x not in order]
    return ax.legend([h[i] for i in idx], [l[i] for i in idx], **kw)
