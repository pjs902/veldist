"""Rebuild the omega Cen Gaia DR4 RVS veldist histograms with a blending cut.

Same 24 spatial bins (stars are assigned through the EXISTING bins.dat/aperture.dat pixel map, so
bins.dat/aperture.dat are untouched and powerbin is not re-run), same velocity grid (taken from the
reference ecsv meta), same systemic subtraction (median of the full 'keep' sample), and the same veldist
run settings as dynamite_dataprep/gaia_dr4_rvs_veldist_executed.ipynb cell 15.

Blending proxy: exc = (G - G_RVS) - quad(bp_rp), quadratic fitted on all rvs_in.csv stars with R>8 arcmin
and finite bp_rp (identical to inv/rvs/x13.py).  Keep stars with exc < cut.  variant 'all' = no cut,
which must reproduce the reference ecsv (validation of the whole chain).

usage: python blend_rebuild.py [--variants all,blend06,blend04] [--only-bins 3,9] [--out DIR]
"""
import argparse, os, time
import numpyro
numpyro.set_host_device_count(4)  # before ANY jax-touching import
import numpy as np, pandas as pd
from astropy.table import Table
from astropy.coordinates import SkyCoord, Latitude, Longitude

N = "/nexus/posix0/MIA-astro-env/nneum/pesmith"
D = N + "/veldist-fitstat/dr4std/inv/rvs_blend"
ap = argparse.ArgumentParser()
ap.add_argument("--variants", default="all,blend06,blend04")
ap.add_argument("--only-bins", default="")   # 1-based DYNAMITE ids; timing/smoke runs, no ecsv written
ap.add_argument("--out", default=D)
a = ap.parse_args()
CUTS = {"all": np.inf, "blend06": 0.6, "blend04": 0.4}
RUN_KW = dict(num_warmup=500, num_samples=3000, gpu=False, seed=5567, prior="gaussian_core",
              target_accept_prob=0.95, dense_mass=True, num_chains=4)  # = notebook cell 15
PA_KIN = 104.3

import jax
print("JAX devices:", jax.local_device_count(), flush=True)
assert jax.local_device_count() == 4, "need XLA_FLAGS=--xla_force_host_platform_device_count=4"
from veldist import fit_all_bins, write_dynamite_kinematics
from veldist.analysis import compute_summary_maps

# ---- inputs -------------------------------------------------------------------------------------
r = pd.read_csv(D + "/../rvs/rvs_in.csv")
r["gg"] = r.phot_g_mean_mag - r.grvs
b = r[np.isfinite(r.bp_rp) & (r.R > 8)]
co = np.polyfit(b.bp_rp, b.gg, 2)
r["exc"] = r.gg - np.polyval(co, r.bp_rp.fillna(r.bp_rp.median()))
cat = r[r.keep].reset_index(drop=True)
assert len(cat) == 2440 and np.isfinite(cat.exc).all()
cluster_v = np.median(cat.RVel); print("systemic", cluster_v)
assert abs(cluster_v - 233.80) < 0.01

RA0, DEC0 = 201.696833, -47.479569  # centre.py CENTRE (AvdM10)
c = SkyCoord(RA0, DEC0, unit="deg")
ra = Longitude(cat.RAdeg.values, unit="deg"); de = Latitude(cat.DEdeg.values, unit="deg")
r0 = 10800 / np.pi
x = -r0 * np.cos(de.rad) * np.sin(ra.rad - c.ra.rad) * 60          # x-WEST, arcsec (notebook cell 6)
y = r0 * (np.sin(de.rad) * np.cos(c.dec.rad) - np.cos(de.rad) * np.sin(c.dec.rad) * np.cos(ra.rad - c.ra.rad)) * 60

# existing pixel map (x-West pack = the notebook's own output) -> DYNAMITE bin id per star
RF = D + "/ref"
L = open(RF + "/veldist_aperture.dat").read().split("\n")
x0, y0 = map(float, L[1].split()); xs, ys = map(float, L[2].split()); nx, ny = map(int, L[4].split())
cw = xs / nx; assert abs(cw - 60) < 1e-9 and abs(ys / ny - 60) < 1e-9
ids = np.array(open(RF + "/veldist_bins.dat").read().split("\n", 2)[2].split(), int).reshape(ny, nx)
ix = np.clip(np.digitize(x, x0 + cw * np.arange(nx + 1)) - 1, 0, nx - 1)
iy = np.clip(np.digitize(y, y0 + cw * np.arange(ny + 1)) - 1, 0, ny - 1)
cat["bid"] = ids[iy, ix]
ref = Table.read(RF + "/veldist_kinematics.ecsv"); nb = len(ref); assert ids.max() == nb == 24
n_before = np.array([(cat.bid == i + 1).sum() for i in range(nb)])
assert (n_before == np.asarray(ref["bin_flux"]).astype(int)).all(), (n_before, ref["bin_flux"])  # mapping reproduces the pack
print("star->bin mapping reproduces the reference bin_flux for all", nb, "bins; unassigned stars:", (cat.bid == 0).sum())

K = int(ref.meta["nvbins"]); dv = float(ref.meta["dv"])
grid_kwargs = {"center": 0.0, "width": K * dv, "n_bins": K}
assert np.allclose(np.asarray(ref.meta["vcent"]), (np.arange(K) - (K - 1) / 2) * dv)  # grid identical to the pack

bins_meta = [{"xbin": -float(ref["xbin"][i]), "ybin": float(ref["ybin"][i])} for i in range(nb)]  # west x = -east x
meta = {"bins": bins_meta,
        "aperture": {"x_start": x0, "y_start": y0, "x_size": xs, "y_size": ys, "angle_deg": 270.0 - PA_KIN, "nx": nx, "ny": ny},
        "pixel_bin_ids": ids, "psf": {"sigma": [0.0], "weight": [1.0]}}
only = {int(s) for s in a.only_bins.split(",") if s}

# ---- fits ---------------------------------------------------------------------------------------
summ, nafter = {}, {}
for name in a.variants.split(","):
    cut = CUTS[name]; t0 = time.time()
    k = cat[cat.exc < cut]
    bdl, na = [], []
    for i in range(nb):
        s = k[k.bid == i + 1]; na.append(len(s))
        if only and (i + 1) not in only: s = s.iloc[:0]
        bdl.append({"vel": (s.RVel.values - cluster_v).astype(float), "err": s.e_RVel.values.astype(float)})
    print(name, "cut", cut, "stars kept", sum(na), "of", len(cat), "min per bin", min(na), flush=True)
    solvers = fit_all_bins(bdl, grid_kwargs=grid_kwargs, run_kwargs=RUN_KW, min_stars=10)
    sm = compute_summary_maps(solvers)
    summ[name] = {q: (np.asarray(sm[q]["median"]), np.asarray(sm[q]["uncertainty"])) for q in ("v_mean", "sigma")}
    nafter[name] = np.array(na)
    print(name, "done in %.0f s" % (time.time() - t0), "solved", sum(s is not None for s in solvers), "/", nb, flush=True)
    if only: continue
    wd = f"{a.out}/work_{name}"
    write_dynamite_kinematics(solvers, wd, meta, kin_filename="kin_west.ecsv", aperture_filename="ap_west.dat",
                              bins_filename="bins_west.dat", bin_flux_mode="nstars")
    t = Table.read(f"{wd}/kin_west.ecsv")
    solved = [i for i, s in enumerate(solvers) if s is not None]
    t["binID_dynamite"] = np.array(solved) + 1; t["binID_BayesLOSVD"] = np.array(solved)  # ORIGINAL ids (bins.dat unchanged)
    t["xbin"] = -np.asarray(t["xbin"], float)                                           # x-West -> x-East, as dynamite_frame._convert_losvd
    out = f"{a.out}/rvs_veldist_kinematics_{name}.ecsv" if name != "all" else f"{a.out}/rvs_veldist_kinematics_nocut_rerun.ecsv"
    t.write(out, format="ascii.ecsv", overwrite=True); print("wrote", out, "rows", len(t), flush=True)
    if name == "all":
        for col in ("v", "sigma", "xbin", "ybin", "bin_flux"):
            print("  rerun-vs-reference max|d", col, "|", np.abs(np.asarray(t[col]) - np.asarray(ref[col])).max())
        print("  rerun-vs-reference max|d losvd|", max(np.abs(np.asarray(t[f"losvd_{j}"]) - np.asarray(ref[f"losvd_{j}"])).max() for j in range(K)))

# ---- comparison table -----------------------------------------------------------------------------
rows = []
for i in range(nb):
    row = {"bin": i + 1, "xbin_east": float(ref["xbin"][i]), "ybin": float(ref["ybin"][i]), "N_all": int(n_before[i])}
    for nm in summ:
        row[f"N_{nm}"] = int(nafter[nm][i])
        for q, lab in (("v_mean", "mean"), ("sigma", "sigma")):
            row[f"{lab}_{nm}"], row[f"d{lab}_{nm}"] = summ[nm][q][0][i], summ[nm][q][1][i]
    rows.append(row)
tab = pd.DataFrame(rows).round(3)
tag = "_subset" if only else ""
tab.to_csv(f"{a.out}/comparison_table{tag}.csv", index=False)
pd.set_option("display.width", 300); pd.set_option("display.max_columns", 60)
print(tab.to_string(index=False))

import resource
print("peak RSS GB (self):", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
