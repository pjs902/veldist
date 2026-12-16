"""Per-set / per-cell-class chi2 breakdown of one solved DYNAMITE model (statistic 'diag', ADMM gram-blockwise path).
Reuses NNLS.construct_gram_and_rhs_blockwise (rhs_only=True: no Gram matrix) so A, b, econ are DYNAMITE's own;
NormalEquationAccumulator.add / NNLS._econ_divide_block are wrapped to capture the per-row residuals (A w - b) at the
solved weights. Nothing is solved. Run on a PRIVATE COPY of the model (library temporaries land there):
    python chi2split.py PRIV_CONFIG MODEL_DIRECTORY WEIGHTS_ECSV OUT.npz [--probe]
--probe: load config + build the solver + print set structure, no library read (seconds).
"""
import sys
sys.path.insert(0, "/nexus/posix0/MIA-astro-env/nneum/pesmith")
import grid_env  # noqa: F401,E402
import os, time  # noqa: E402
from pathlib import Path  # noqa: E402
import numpy as np  # noqa: E402
from astropy.io import ascii  # noqa: E402
import dynamite as dyn  # noqa: E402
assert "dynamite-6aa90a7" in dyn.__file__, dyn.__file__  # run with PYTHONPATH=$W/dynamite-6aa90a7
from dynamite import weight_solvers as wsmod  # noqa: E402

cfg, mdir, wfile, out_path = sys.argv[1:5]
probe = "--probe" in sys.argv
assert "/inv/chi2split/" in os.path.abspath(cfg), "private copy only"
os.chdir(Path(out_path).resolve().parent)  # the UTC logfile lands here
c = dyn.config_reader.Configuration(cfg, reset_logging=True, user_logfile=False, reset_existing_output=False)
rows = [i for i, d in enumerate(c.all_models.table["directory"]) if d.rstrip("/") == mdir.rstrip("/")]
assert len(rows) == 1, mdir
model = c.all_models.get_model_from_row(rows[0])
assert "/inv/chi2split/" in model.directory, model.directory
orblib = dyn.orblib.LegacyOrbitLibrary(config=c, mod_dir=model.directory_noml, parset=model.parset)
assert orblib._orblib_marker_matches_parset()
stars = c.system.get_unique_triaxial_visible_component()
assert all(getattr(k, "statistic", "diag") == "diag" and not getattr(k, "relative", False) for k in stars.kinematic_data)
ws = wsmod.NNLS(config=c, model=model)
assert ws.nnls_solver == "admm" and ws.gram_blockwise, (ws.nnls_solver, ws.gram_blockwise)
obs = [k.get_observed_values_and_uncertainties(ws.settings) for k in stars.kinematic_data]
names = [str(k.name) for k in stars.kinematic_data]
n_ap = [k.n_spatial_bins for k in stars.kinematic_data]
n_cons = [np.asarray(v).shape[1] for v, _ in obs]
n_mass = ws.n_mass_constraints
n_rows = n_mass + sum(np.size(v) for v, _ in obs)
print("n_rows", n_rows, "n_intrinsic", ws.n_intrinsic, "n_apertures", ws.n_apertures)
for nm, a, k, (v, _), kin in zip(names, n_ap, n_cons, obs, stars.kinematic_data):
    print(f"set {nm}: {type(kin).__name__} n_ap {a} cells/ap {k} obs shape {np.shape(v)} hist_bins {getattr(kin, 'hist_bins', None)}")
if probe:
    sys.exit(0)

w = np.asarray(ascii.read(wfile, format="ecsv")["weights"], float)
print("n_orbs (weights)", w.size)  # add() asserts it equals the library n_orbs
meta = ascii.read(wfile, format="ecsv").meta
print("solve meta", {k: meta[k] for k in ("chi2_tot", "chi2_kin")})

# ---- capture per-row residuals r = A w - b (A, b already divided by econ, as the solver sees them) ----
store = {"off": None, "econ": None}
blocks = []  # (global first row, econ, b, r)
orig_div = wsmod.NNLS._econ_divide_block
orig_add = wsmod.NormalEquationAccumulator.add
def div(self, block, econ_slice, row_offset):
    store["off"], store["econ"] = int(row_offset), np.array(econ_slice, float)
    return orig_div(self, block, econ_slice, row_offset)
def add(self, A_block, b_block):
    assert store["off"] is not None, "add() without a preceding _econ_divide_block"
    b = np.array(b_block, float)
    r = np.asarray(A_block, float) @ w - b
    assert r.size == store["econ"].size
    blocks.append((store["off"], store["econ"], b, r))
    store["off"] = None
    return orig_add(self, A_block, b_block)
wsmod.NNLS._econ_divide_block = div
wsmod.NormalEquationAccumulator.add = add
t0 = time.time()
gp = ws.construct_gram_and_rhs_blockwise(orblib, rhs_only=True, chi2_w=w)
print(f"library read + residuals: {(time.time() - t0) / 60:.1f} min", flush=True)

R = np.full(n_rows, np.nan); B = np.full(n_rows, np.nan); E = np.full(n_rows, np.nan)
for off, e, b, r in blocks:
    assert np.all(np.isnan(R[off:off + r.size])), "row captured twice"
    R[off:off + r.size], B[off:off + r.size], E[off:off + r.size] = r, b, e
r0 = float(gp.row0_vec @ w) - gp.b0
R[0], B[0], E[0] = r0, gp.b0, 1.0
assert not np.isnan(R).any(), f"{np.isnan(R).sum()} rows never captured"
C = B * E  # observed value in the solver's own units (data mass for histogram sets)
X = R ** 2
n_int = ws.n_intrinsic
res = {"chi2_total_row0": X[0], "chi2_intrinsic": X[1:1 + n_int].sum(), "chi2_projmass_all": X[1 + n_int:n_mass].sum()}
kin_slices, i0, ap0 = [], n_mass, 0
for nm, a, k in zip(names, n_ap, n_cons):
    kin_slices.append(slice(i0, i0 + a * k))
    res[f"chi2_projmass_{nm}"] = X[1 + n_int + ap0:1 + n_int + ap0 + a].sum()
    res[f"chi2_kin_{nm}"] = X[kin_slices[-1]].sum()
    i0 += a * k; ap0 += a
chi2_tot = X.sum(); chi2_kin = sum(res[f"chi2_kin_{nm}"] for nm in names)
res.update(chi2_tot_direct=chi2_tot, chi2_kin_direct=chi2_kin, chi2_tot_gram_chi2w=X[0] + sum(gp.chi2_by_tag.values()))
print("\n=== chi2 split ===")
for k_, v_ in res.items():
    print(f"{k_:32s} {v_:16.2f}  {100 * v_ / chi2_tot:6.2f}% of tot")
for lab, got, ref in (("chi2_tot", chi2_tot, 605476.2141298056), ("chi2_kin", chi2_kin, 558516.9568675198)):
    print(f"{lab}: direct {got:.2f} solve {ref:.2f} rel.diff {abs(got - ref) / ref:.2e} -> {'PASS' if abs(got - ref) / ref < 1e-3 else 'FAIL'}")

edges = np.array([0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, np.inf])
save = dict(R=R, B=B, E=E, C=C, names=np.array(names), n_ap=np.array(n_ap), n_cons=np.array(n_cons), n_mass=n_mass,
            n_intrinsic=n_int, weights_chi2_tot=chi2_tot, weights_chi2_kin=chi2_kin)
for nm, a, k, sl in zip(names, n_ap, n_cons, kin_slices):
    x, cm, em = X[sl].reshape(a, k), C[sl].reshape(a, k), E[sl].reshape(a, k)
    emp = cm < 1e-8
    print(f"\n--- set {nm}: {a} apertures x {k} cells = {x.size}; chi2 {x.sum():.1f}")
    print(f"empty (data mass<1e-8): {emp.sum()} cells ({100 * emp.mean():.1f}%), chi2 {x[emp].sum():.1f} ({100 * x[emp].sum() / x.sum():.1f}%); "
          f"other: {(~emp).sum()} cells, chi2 {x[~emp].sum():.1f}; chi2/cell empty {x[emp].mean() if emp.any() else np.nan:.3g} other {x[~emp].mean() if (~emp).any() else np.nan:.3g}")
    if emp.any():
        print(f"  econ in empty cells: min {em[emp].min():.3g} median {np.median(em[emp]):.3g}; exactly-zero data {(cm == 0).sum()}")
    pa = x.sum(1)
    top = np.argsort(pa)[::-1][:5]
    print(f"per-aperture chi2: median {np.median(pa):.1f} p95 {np.percentile(pa, 95):.1f} max {pa.max():.1f}; top5 (ap, chi2, n_empty, chi2_empty): "
          + "; ".join(f"({t}, {pa[t]:.0f}, {int(emp[t].sum())}, {x[t][emp[t]].sum():.0f})" for t in top))
    print("  data mass bin [lo,hi)     n_cells   sum_chi2   chi2/cell  median_econ")
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (cm >= lo) & (cm < hi)
        if m.any():
            print(f"  [{lo:8.0e},{hi:8.0e})  {m.sum():9d} {x[m].sum():10.1f} {x[m].mean():10.3g} {np.median(em[m]):11.3g}")
    save.update({f"{nm}_chi2": x, f"{nm}_data": cm, f"{nm}_econ": em, f"{nm}_resid": R[sl].reshape(a, k)})
np.savez(out_path, **save)
print("saved", out_path)
