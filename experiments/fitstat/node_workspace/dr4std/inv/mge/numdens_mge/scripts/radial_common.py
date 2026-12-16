"""Shared radial-profile data for plot 01 (imported, not run directly): the direct fit's radial datasets (run_direct.load_data), the Fiducial and the Refit composites
(refit/outputs/fit_direct_refit.npz), chi2/N per dataset (run_direct.chi2_table on the Refit's data), log-R binning.
FITTED: JWST <= 150'', Gaia VB21 sector points, Gaia DR3 members 20-80'.  CHECK-ONLY: DECam rings (light-grey open markers).  The Fiducial and Refit chi2/N are on the same points."""
import numpy as np
import fl_common as F
import run_direct as RD
import legacy as LG

COMP = {"Fiducial": LG.composite(np.asarray(RD.Z5["sol"])), "Refit": np.load(F.PRODUCTS / "fit_direct_refit.npz")["comp"]}
DATA = RD.load_data(corrected=True)
TAB = {k: RD.chi2_table(c, DATA, True) for k, c in COMP.items()}
Rg = np.geomspace(1.0, 5400.0, 200)
MG = {k: RD.circ(c, Rg * 0.98, Rg * 1.02) for k, c in COMP.items()}
# label, marker, colour, key; the check set is a light-grey open marker
SETS = [("JWST $R\\leq150''$", "o", "k", "JWST", True), ("Gaia members (VB21)", "s", "dodgerblue", "Gaia VB21", True),
        ("Gaia DR3 members (20--80$'$)", "v", "darkorange", "Gaia DR3 members (20-80')", True), ("DECam rings (not fitted)", "D", "0.55", "DECam rings", False)]


def logbin(R, y, mod, err=None, per=8):
    b = np.floor(np.log10(R) * per).astype(int); out = []
    for k in np.unique(b):
        s = b == k
        e = np.sqrt(np.sum(err[s] ** 2)) / s.sum() if err is not None else y[s].std(ddof=1) / np.sqrt(s.sum()) if s.sum() > 1 else np.nan
        out.append((np.exp(np.mean(np.log(R[s]))), y[s].mean(), mod[s].mean(), e))
    return np.array(out).T


def points(model, key):
    """(R, data, model, err) in log-R bins (8 per decade); JWST data scaled by that model's own best-fit factor."""
    c = COMP[model]; D = DATA
    if key == "JWST":
        rlo, rhi, den, e = D["jwst"]; m = RD.circ(c, rlo, rhi); s = np.sum(den * m / e ** 2) / np.sum(m ** 2 / e ** 2)
        return logbin(0.5 * (rlo + rhi), den / s, m, e / s)
    if key == "Gaia DR3 members (20-80')":
        Rw, sb, e = D["s8"]; return logbin(Rw, sb, RD.circ(c, Rw * 0.98, Rw * 1.02), sb * e)
    r, a, cn = (D["decam"] if key == "DECam rings" else D["gaia"])[:3]
    return logbin(r, cn, RD.sector(c, r, a))


def chi(model, key):
    return TAB[model][key]["chi2n"]
