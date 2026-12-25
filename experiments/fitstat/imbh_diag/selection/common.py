"""Shared loader for the quality-selection-vs-velocity study (doc 16). Local, light compute."""
import numpy as np
import pandas as pd
from astropy.table import Table
from scipy.spatial import cKDTree

AST = "/Users/pesmith/research/omegaCen/oMEGACat/HST/fits/astrometry.fits"
MRG = "/Users/pesmith/research/omegaCen/dynamite_dataprep/merged.parquet"
RA0, DEC0 = 201.696833, -47.479569  # AvdM10 centre (production constants)
KMS = 4.74047 * 5.494  # km/s per mas/yr at 5.494 kpc
RMAX = 30.0
VBINS = [0, 20, 40, 60, 80, 1e9]
VLAB = ["0-20", "20-40", "40-60", "60-80", ">80"]
MBINS = [-np.inf, 16, 17, 18, 19, 20, np.inf]
MLAB = ["<16", "16-17", "17-18", "18-19", "19-20", ">20"]


def load():
    a = Table.read(AST, memmap=True)
    m = pd.read_parquet(MRG, columns=["ID", "F814W_corrected_mag", "F625W_corrected_mag", "selection_hq_astrometry",
                                      "selection_hq_f814w", "selection_hq_f625w"])
    mid = m["ID"].to_numpy("f8")
    both = np.isfinite(mid)
    assert np.array_equal(np.asarray(a["ID"])[both], mid[both].astype("i8")), "row misalignment"
    print("merged rows with ID:", both.sum(), "of", len(mid))
    c = lambda k: np.asarray(a[k], dtype=np.float64)  # noqa: E731
    ra, de = np.radians(c("RA")), np.radians(c("DEC"))
    r0, d0 = np.radians(RA0), np.radians(DEC0)
    x = -np.cos(de) * np.sin(ra - r0) * 206264.806
    y = (np.sin(de) * np.cos(d0) - np.cos(de) * np.sin(d0) * np.cos(ra - r0)) * 206264.806
    d = dict(x=x, y=y, R=np.hypot(x, y), id=np.asarray(a["ID"]),
             pmra=c("pmra_corrected"), pmdec=c("pmdec_corrected"),
             pmra_raw=c("pmra"), pmdec_raw=c("pmdec"),
             ex=c("pmra_err"), ey=c("pmdec_err"),
             ex_corr=c("pmra_corrected_err"), ey_corr=c("pmdec_corrected_err"),
             chi2x=c("chi2x"), chi2y=c("chi2y"),
             nf=c("nfound"), nu=c("nused"), base=c("baseline"),
             mag=m["F814W_corrected_mag"].to_numpy("f8"), mag625=m["F625W_corrected_mag"].to_numpy("f8"),
             hq=(m["selection_hq_astrometry"].fillna(0) == 1).to_numpy(),
             hq814=(m["selection_hq_f814w"].fillna(0) == 1).to_numpy(),
             hq625=(m["selection_hq_f625w"].fillna(0) == 1).to_numpy())
    d["v"] = np.hypot(d["pmra"], d["pmdec"]) * KMS
    d["verr"] = np.hypot(d["ex_corr"], d["ey_corr"]) / np.sqrt(2) * KMS
    ok = np.isfinite(x) & np.isfinite(y)
    # local crowding: catalogue stars (all, any quality) within 1 arcsec of each star, inside RMAX only
    sel = np.nonzero(ok & (d["R"] < RMAX))[0]
    tree = cKDTree(np.c_[x[ok], y[ok]])
    xy = np.c_[x[sel], y[sel]]
    cnt = np.array([len(i) for i in tree.query_ball_point(xy, 1.0)]) - 1
    d["sel"] = sel
    d["nn1"] = cnt  # neighbours within 1", aligned with sel
    return d


def qa_parts(d, s):
    """Haeberle+24 cuts (as core_tail/build_core_tail.py::qa_mask) split into sub-criteria, on index array s."""
    with np.errstate(invalid="ignore", divide="ignore"):
        p = {
            "nused>=20": d["nu"][s] >= 20,
            "baseline>=20": d["base"][s] >= 20,
            "(nf-nu)/nf<0.15": (d["nf"][s] - d["nu"][s]) / d["nf"][s] < 0.15,
            "pm_err<0.194": (d["ex"][s] < 0.194) & (d["ey"][s] < 0.194),
            "chi2<10": (d["chi2x"][s] < 10) & (d["chi2y"][s] < 10),
            "finite_pm": np.isfinite(d["pmra"][s]) & np.isfinite(d["pmdec"][s]),
        }
    p["qa"] = np.logical_and.reduce(list(p.values()))
    return p
