"""Pass 2: which orbits carry the projected sigma_T/sigma_R quadrupole?

For each orbit group g (weights masked to g) builds the model's per-aperture
HST PM and MUSE (veldist) LOS histograms -- the exact projection DYNAMITE
fits, no approximation -- and from them:

* each group's OWN maps (sigma about the group's own mean), i.e. what a
  population made of only those orbits would show;
* an additive attribution of the TOTAL fields' quadrupole: raw second
  moments add over groups, sigma^2_tot = sum_g M2_g / M0_tot - mu_tot^2, so
  the quadrupole amplitude of sigma^2_tot splits exactly into per-group
  terms plus one mean term.

The quadrupole is fitted per ring as F = a0 + a2 cos 2(PA - PA_maj) +
b2 sin 2(PA - PA_maj); a2 > 0 means F is larger along the major axis.

Usage: python quad_decomp.py PROPS.npz OUTDIR   (run from the grid dir)
"""
import os, sys, json
import numpy as np

sys.path.insert(0, "/nexus/posix0/MIA-astro-env/nneum/pesmith/dynamite_analysis")
import dynamite as dyn
from dynamite_analysis import relative as rel, report, maps
from dynamite_analysis.composition import family_index, FAMILY_NAMES

PA_MAJ = 104.3          # deg E of N, NGC 5139 kinematic major axis
RINGS = [20, 60, 120, 200, 330]
MODEL_DIR = "orblib_002_002/ml03.09/"


def groups(P):
    """label -> boolean orbit mask; each partition covers every orbit once."""
    w, lz, box, th, r = P["weight"], P["lz"], P["is_box"], P["thick"], P["rmed"]
    g = {"all": np.ones(len(w), bool)}
    fam = family_index(lz)
    for k, name in enumerate(FAMILY_NAMES):
        g[f"fam:{name}"] = (fam == k) & ~box
    g["fam:box"] = box
    wn = w / w.sum()
    o = np.argsort(th)
    q = np.interp([1 / 3, 2 / 3], np.cumsum(wn[o]), th[o])  # mass tertiles
    g["thk:thin"] = th < q[0]
    g["thk:mid"] = (th >= q[0]) & (th < q[1])
    g["thk:thick"] = th >= q[1]
    for lo, hi in ((0, 60), (60, 150), (150, 300), (300, np.inf)):
        g[f"rad:{lo}-{hi:g}"] = (r >= lo) & (r < hi)
    return g, q


def symmetrised(w):
    """Net rotation removed: each tube's weight shared with its mirror."""
    ws = w.copy()
    n = 2 * 30 * 25 * 20
    pair = 0.5 * (w[0:n:2] + w[1:n:2])
    ws[0:n:2] = pair
    ws[1:n:2] = pair
    return ws


def pm_raw(h, vx, vy, basis):
    """Raw moments in (R, T) per aperture: M0, M1R, M1T, M2RR, M2TT."""
    uR = rel._along(h, vx, vy, basis[:, 0])
    uT = rel._along(h, vx, vy, basis[:, 1])
    s = lambda a: (h * a).sum((1, 2))
    return dict(M0=s(1.0), M1R=s(uR), M1T=s(uT), M2RR=s(uR ** 2), M2TT=s(uT ** 2))


def los_raw(y, v):
    """y (n_bins, n_ap) -> raw moments M0, M1, M2 per aperture."""
    return dict(M0=y.sum(0), M1=(y * v[:, None]).sum(0), M2=(y * v[:, None] ** 2).sum(0))


def quad_fit(x, y, f, rings=RINGS):
    """Per ring: a0, a2/a0, b2/a0 of f over position angle (major axis 0)."""
    pa = np.arctan2(x, y) - np.deg2rad(PA_MAJ)
    R = np.hypot(x, y)
    out = []
    for lo, hi in zip(rings[:-1], rings[1:]):
        s = (R >= lo) & (R < hi) & np.isfinite(f)
        A = np.stack([np.ones(s.sum()), np.cos(2 * pa[s]), np.sin(2 * pa[s])], 1)
        c, *_ = np.linalg.lstsq(A, f[s], rcond=None)
        out.append(dict(ring=f"{lo}-{hi}", n=int(s.sum()), a0=c[0],
                        a2=c[1], b2=c[2]))
    return out


def los_histograms(c, model, W, iv):
    orblib = dyn.orblib.LegacyOrbitLibrary(config=c, mod_dir=model.directory_noml,
                                           parset=model.parset)
    orblib.read_vel_histograms(kin_sets=[iv], dtype=np.float32)
    h = orblib.vel_histograms[iv]
    v = np.asarray(h.x, float).ravel()
    y = h.y  # (orbits, nv, n_ap)
    out = 0.0
    for a in range(0, y.shape[0], 5000):
        out = out + np.tensordot(W[:, a:a + 5000],
                                 np.asarray(y[a:a + 5000], np.float64), axes=([1], [0]))
    return v, out  # (labels, nv, n_ap)


def main(props, outdir):
    os.makedirs(outdir, exist_ok=True)
    P = dict(np.load(props))
    G, tert = groups(P)
    w = P["weight"]
    weights = {lab: np.where(m, w, 0.0) for lab, m in G.items()}
    weights["all_sym"] = symmetrised(w)
    labels = list(weights)

    c = dyn.config_reader.Configuration("config.yaml", reset_logging=False)
    t = c.all_models.table
    row = int(np.where(np.asarray(t["directory"]) == MODEL_DIR)[0][0])
    model = c.all_models.get_model_from_row(row)
    stars = c.system.get_unique_triaxial_visible_component()
    kins = {k.name: (i, k) for i, k in enumerate(stars.kinematic_data)}

    # --- HST PM ---------------------------------------------------------
    ih, kh = kins["hst_pm"]
    hists = rel.model_histograms(c, model, weights, ["hst_pm"],
                                 cache_dir=os.path.join(outdir, "cache"))
    xh, yh = report._bin_xy(kh)
    basis = rel.rt_basis(xh, yh, report.kin_frame(kh))
    vx, vy = (np.asarray(a, float) for a in kh.as_histogram2d().x)
    pm = {lab: pm_raw(hists[lab]["hst_pm"], vx, vy, basis) for lab in labels}
    dat = pm_raw(np.asarray(kh.data["PM_2dhist"], float), vx, vy, basis)

    # --- MUSE LOS (veldist) --------------------------------------------
    iv, kv = kins["veldist"]
    W = np.stack([weights[lab] for lab in labels])
    v, ylos = los_histograms(c, model, W, iv)
    los = {lab: los_raw(ylos[j], v) for j, lab in enumerate(labels)}
    xv, yv = report._bin_xy(kv)
    dedg, dy = maps.data_histogram(kv)
    dv = 0.5 * (np.asarray(dedg)[1:] + np.asarray(dedg)[:-1])
    los_dat = los_raw(np.asarray(dy, float), dv)

    np.savez(os.path.join(outdir, "moments.npz"),
             labels=np.array(labels), xh=xh, yh=yh, xv=xv, yv=yv,
             **{f"pm__{lab}__{k}": a for lab in labels for k, a in pm[lab].items()},
             **{f"los__{lab}__{k}": a for lab in labels for k, a in los[lab].items()},
             **{f"pmdata__{k}": a for k, a in dat.items()},
             **{f"losdata__{k}": a for k, a in los_dat.items()},
             mass_frac=np.array([weights[l].sum() / w.sum() for l in labels]),
             thick_tertiles=tert)
    print("wrote", os.path.join(outdir, "moments.npz"))


if __name__ == "__main__":
    main(*sys.argv[1:3])
