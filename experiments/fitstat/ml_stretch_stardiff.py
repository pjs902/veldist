"""Per-aperture and per-star decomposition of the 2026-11-25 gold-standard failure of the data stretch (docs/ml-reuse-investigation.md).

    python ml_stretch_stardiff.py STRETCH_DIR GOLD_DIR OUT.npz [STRETCH_EXACT GOLD_EXACT]

Optional exact files (default exact.npz in each dir) allow cross-weight checks: each library evaluated at the other solve's weights.

Both dirs hold config.yaml, result.npz and exact.npz (ml_stretch_exact.py: model histograms h per aperture at the solve's weights).
Per Laplace set and aperture: the absolute Laplace value lap + exact(h0) (the solve's statistic, offset restored), the exact value
exact(h), both plus the Jacobian 2 d n ln s for the stretched run; per star: -2 ln p with p = row . h (h and h0), flags p <= 0, and the
star's row centroid and distance to the grid edge (cells).  Star order: both packs keep the s = 1 star set per aperture (T4b); checked.
No library read (minutes).
"""
import ast
import sys
sys.path.insert(0, "/nexus/posix0/MIA-astro-env/nneum/pesmith")
import grid_env  # noqa: F401,E402
import os  # noqa: E402
from pathlib import Path  # noqa: E402
import numpy as np  # noqa: E402
import dynamite as dyn  # noqa: E402
from dynamite import fitstat_pm as fs  # noqa: E402

sdir, gdir, out_path = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
exs, exg = (sys.argv[4:6] + ["exact.npz", "exact.npz"])[:2] if len(sys.argv) > 4 else ("exact.npz", "exact.npz")
S = float(np.load(sdir / "replace" / "stretch_meta.npz")["stretch"])


def load(d, ex):
    os.chdir(d)
    c = dyn.config_reader.Configuration(str(d / "config.yaml"), reset_logging=True, user_logfile=False, reset_existing_output=False)
    kin = {k.name: k for k in c.system.get_unique_triaxial_visible_component().kinematic_data}
    return kin, np.load(d / ex), ast.literal_eval(str(np.load(d / "result.npz")["sets_new"]))


KS, ES, SS = load(sdir, exs)
KG, EG, SG = load(gdir, exg)
out = dict(stretch=S)
for name, dim in (("hst_pm", 2), ("gaia_pm", 2), ("veldist", 1)):
    ks, kg = KS[name], KG[name]
    hs, hg, Ms, Mg = ES[f"{name}_h"].astype(float), EG[f"{name}_h"].astype(float), ES[f"{name}_Ma"], EG[f"{name}_Ma"]
    n_ap = len(Ms); jac1 = 2 * dim * np.log(S)
    A = {k: np.zeros(n_ap) for k in ("lap_s", "lap_g", "ex_s", "ex_g", "e0_s", "e0_g", "n", "np_s", "np_g")}
    st = {k: [] for k in ("ap", "l_s", "l_g", "l0_s", "l0_g", "cen", "edge")}
    for a in range(n_ap):
        r = []
        for k, h, Ma, tag in ((ks, hs[a], Ms[a], "s"), (kg, hg[a], Mg[a], "g")):
            Lt, g, h0 = k.laplace_terms(a, Ma)
            M = np.asarray(k.laplace_design(a), float)
            p, p0 = M @ h, M @ h0
            A[f"lap_{tag}"][a] = fs.stat_offset_free(h, Lt, g, h0) + fs.stat_exact(h0, M, len(M), Ma)
            A[f"ex_{tag}"][a] = fs.stat_exact(h, M, len(M), Ma)
            A[f"e0_{tag}"][a] = fs.stat_exact(h0, M, len(M), Ma)
            A[f"np_{tag}"][a] = np.sum(p <= 0)
            r.append((M, p, p0))
        (Ms_, ps, p0s), (Mg_, pg, p0g) = r
        assert Ms_.shape == Mg_.shape, (name, a, Ms_.shape, Mg_.shape)
        A["n"][a] = len(pg)
        K = Mg_.shape[1]; side = int(round(K ** (1 / dim)))
        idx = np.indices((side,) * dim).reshape(dim, -1).T.astype(float)          # cell coordinates, row-major as the flattened grid
        wsum = np.maximum(Mg_.sum(1), 1e-300); cen = (Mg_ @ idx) / wsum[:, None]
        edge = np.min(np.minimum(cen, side - 1 - cen), axis=1)
        nl = lambda x: -2 * np.log(np.maximum(x, 1e-300))
        st["ap"].append(np.full(len(pg), a)); st["l_s"].append(nl(ps) + jac1); st["l_g"].append(nl(pg))
        st["l0_s"].append(nl(p0s) + jac1); st["l0_g"].append(nl(p0g)); st["cen"].append(cen - (side - 1) / 2); st["edge"].append(edge)
    jac = jac1 * A["n"]
    for k in ("lap_s", "ex_s", "e0_s"):
        A[k] = A[k] + jac
    out.update({f"{name}_{k}": v for k, v in A.items()}); out.update({f"{name}_star_{k}": np.concatenate(v) for k, v in st.items()})
    print(f"{name}: s {S:.4f} stars {int(A['n'].sum())}  laplace stretch-gold {A['lap_s'].sum() - A['lap_g'].sum():+.1f} "
          f"(solves: {SS[name] - SG[name]:+.1f} before offsets)  exact stretch-gold {A['ex_s'].sum() - A['ex_g'].sum():+.1f}  "
          f"h0 term {A['e0_s'].sum() - A['e0_g'].sum():+.1f}  p<=0 {int(A['np_s'].sum())} / {int(A['np_g'].sum())}", flush=True)
np.savez(out_path, **out)
