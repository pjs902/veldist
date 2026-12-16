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


for cut in (0.6,0.4):
    k=cat[cat.exc<cut]; n=np.array([(k.bid==i+1).sum() for i in range(nb)]); print(cut,'kept',len(k),'min/bin',n.min(),'bins<10:',(n<10).sum(),'bins<30:',(n<30).sum())
    print(' per-bin N:',n.tolist())
