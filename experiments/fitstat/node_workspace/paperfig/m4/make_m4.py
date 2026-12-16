"""Bin compare_i44/profiles{,_ml308}.npz exactly as plot_rotation_ml.py does -> m4_rotation.npz"""
import numpy as np
D = "/nexus/posix0/MIA-astro-env/nneum/pesmith/relative_proper_motions/compare_i44/"
EDGES = np.array([0, 30, 60, 90, 120, 160, 200, 250, 300, 400, 500, 560, 650, 800, 1000, 1300, 1700])
def binned(p, nm, q):
    r, e, d = p[f"{nm}/r"], p[f"{nm}/evt"], p[f"{nm}/{q}_data"]
    rows = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        s = (r >= lo) & (r < hi) & np.isfinite(d) & (e > 0)
        if s.sum() < 2: continue
        w = 1 / e[s] ** 2
        rows.append((lo, hi, s.sum(), np.average(r[s], weights=w), np.average(d[s], weights=w),
                     max(w.sum() ** -0.5, np.std(d[s]) / np.sqrt(s.sum())),
                     np.average(p[f"{nm}/{q}_0"][s], weights=w), np.average(p[f"{nm}/{q}_1"][s], weights=w)))
    return np.array(rows).T
out = {}
p0 = np.load(D + "profiles.npz")
for tag, f in (("ml308", "profiles_ml308.npz"), ("ml275", "profiles.npz")):
    p = np.load(D + f)
    for nm in ("hst_pm", "gaia_pm"):
        for q, qn in (("vt", "muT"), ("st", "sigT")):
            B = binned(p, nm, q); k = f"{tag}_{nm}_{qn}"
            for i, n in enumerate(["lo", "hi", "n", "r", "data", "data_err", "model_relative", "model_addback"]):
                out[f"{k}_{n}"] = B[i]
    out[f"{tag}_ring_model_relative"], out[f"{tag}_ring_model_addback"] = p["ring_rel"], p["ring_add"]
out["omegacat_ring_r"], out["omegacat_ring_muT"], out["omegacat_ring_err"] = p0["ring_r"], p0["ring_mu"], p0["ring_dmu"]
out["ring_edges"] = EDGES
out["nodata_gap"] = np.array([p0["hst_pm/r"].max(), np.sort(p0["gaia_pm/r"])[1]])
out["desc"] = np.array([
 "Sign: mu_T<0 is the cluster rotation sense (flip to plot rotation positive). Units km/s, radii arcsec. x East, y North.",
 "Prefix ml308 = M/L 3.08 pair (NGC5139_{relative,addback}_i44_ml308_output); ml275 = M/L 2.75 pair. Source: compare_i44/profiles*.npz, binning as plot_rotation_ml.py.",
 "Key = <tag>_<hst_pm|gaia_pm>_<muT|sigT>_<field>. muT = mean tangential PM, sigT = tangential dispersion (approx: axis dispersions projected, no covariance).",
 "Fields: lo,hi = ring edges; n = apertures in ring; r = inverse-variance-weighted mean radius (ring centre); data = binned data; data_err = max(formal, scatter/sqrt(n));",
 "  model_relative / model_addback = binned model ABSOLUTE (not per-bin recentred) mean/dispersion of the relative fit / addback fit, same weights as data.",
 "HST data muT = addback means (relative histograms + Gaia-tied curve): NOT independent of rings; the relative HST data mean is undefined. Gaia data is absolute.",
 "<tag>_ring_model_relative/_addback: the two fits own model means in the 10 oMEGACat rings; omegacat_ring_r/_muT/_err: the ring data (relative fit constraint).",
 "ring_edges: edge array used for binning. nodata_gap: [HST outer edge, first Gaia aperture beyond lone central one at ~218] = no PM data in between (grey band).",
 "Empty rings are dropped, so arrays have differing lengths per key group (same within a group)."])
np.savez("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/paperfig/m4/m4_rotation.npz", **out)
for k in ("ml308_hst_pm_muT_r","ml308_hst_pm_muT_data","ml308_hst_pm_muT_model_relative","ml308_hst_pm_muT_model_addback","ml308_ring_model_relative","omegacat_ring_muT","nodata_gap"): print(k, np.round(out[k],2))
