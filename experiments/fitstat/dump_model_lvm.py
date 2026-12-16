"""Model LOSVD moments per LVM aperture at given orbit weights (one rhs-only read, no solve).

    python dump_model_lvm.py DIAG_CONFIG MODEL_DIRECTORY WEIGHTS OUT.npz [KINSET]

WEIGHTS is an orbit_weights.ecsv or FILE.npz:KEY. DIAG_CONFIG is a config whose sets use the diagonal statistic
(dr4prod/priv/config_diag.yaml). Same capture as model_hists.py, but of the raw orbit LOSVD histograms of the
GaussHermite set KINSET (default 'lvm'), weighted by the orbit weights, with the first and last velocity bin zeroed
as in the fit. Saved per aperture (row order of the set's kinematics table):
  binNum, x, y  (arcsec, x East, y North: the set's table, the frame of lvm_aperture.dat / lvm_bins.dat)
  v_mean, sigma   cell-integrated moments of the unit-sum model histogram, Sheppard-corrected (var - h^2/12)
  v_gh, sigma_gh  model GH v, sigma, first order about the data (v_d, sigma_d), the expansion point the fit uses:
                  v = v_d + sqrt2 sigma_d h1/h0, sigma = sigma_d (1 + sqrt2 h2/h0); h3, h4 = h_k/h0
  v_d, sigma_d, h3_d, h4_d  the data;  mass  model projected mass per aperture (arbitrary units)
"""
import sys
from types import SimpleNamespace

sys.path.insert(0, "/nexus/posix0/MIA-astro-env/nneum/pesmith")
import grid_env  # noqa: F401,E402

import os  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from astropy.io import ascii  # noqa: E402

import dynamite as dyn  # noqa: E402
from dynamite import weight_solvers as wsmod  # noqa: E402

cfg, mdir, wspec, out_path = sys.argv[1:5]
name = sys.argv[5] if len(sys.argv) > 5 else "lvm"
os.chdir(Path(cfg).parent)
c = dyn.config_reader.Configuration(cfg, reset_logging=True, user_logfile=False, reset_existing_output=False)
rows = [i for i, d in enumerate(c.all_models.table["directory"]) if d.rstrip("/") == mdir.rstrip("/")]
assert len(rows) == 1
model = c.all_models.get_model_from_row(rows[0])
orblib = dyn.orblib.LegacyOrbitLibrary(config=c, mod_dir=model.directory_noml, parset=model.parset)
assert orblib._orblib_marker_matches_parset()
kin = c.system.get_unique_triaxial_visible_component().kinematic_data
K = [k for k in kin if k.name == name]
assert len(K) == 1 and type(K[0]).__name__ == "GaussHermite", f"no GaussHermite set {name}"
K = K[0]
if wspec.endswith(".ecsv"):
    W = np.asarray(ascii.read(wspec)["weights"], float)
else:
    f, key = wspec.rsplit(":", 1)
    W = np.asarray(np.load(f, allow_pickle=True)[key], float)

CAP = []
_orig = wsmod.NNLS._prepare_kinematic_block


def _capture(self, kins, orb, tmp, prj, ap0=0):
    if kins.name == name:
        assert ap0 == 0 and len(prj) == K.n_spatial_bins, "aperture-sliced GH block: not handled"
        y = orb.y  # (n_orbs, n_vbins, n_ap)
        assert len(W) == y.shape[0]
        h = np.zeros(y.shape[1:])
        for o0 in range(0, len(W), 2048):
            h += np.tensordot(W[o0:o0 + 2048], np.asarray(y[o0:o0 + 2048], dtype=np.float64), axes=1)
        CAP.append((h, np.asarray(orb.x, float), np.asarray(orb.dx, float)))
    return _orig(self, kins, orb, tmp, prj, ap0=ap0)


wsmod.NNLS._prepare_kinematic_block = _capture
ws = wsmod.NNLS(config=c, model=model)
ws.construct_gram_and_rhs_blockwise(orblib, rhs_only=True, chi2_w=W)
assert len(CAP) == 1, "set not read"
h, vc, dv = CAP[0]
h[0] = 0.0
h[-1] = 0.0  # edge bins zeroed in the fit
assert np.allclose(dv, dv[0])
dv = dv[0]
mass = h.sum(0)
p = h / mass
v = vc @ p
var = (p * (vc[:, None] - v) ** 2).sum(0) - dv ** 2 / 12  # cell-integrated, Sheppard
d = K.data
vd, sd = np.asarray(d["v"], float), np.asarray(d["sigma"], float)
g = K.get_gh_expansion_coefficients(v_mu=vd, v_sig=sd, vel_hist=SimpleNamespace(x=vc, dx=np.full_like(vc, dv), y=h[None]),
                                    max_order=4)[0]  # (n_ap, 5)
hn = g / g[:, :1]
from astropy.table import Table  # aperture columns from the set's own file (K.data lacks binNum/x/y)
T = Table.read(os.path.join(c.settings.io_settings["input_directory"], "lvm_kins.ecsv"))
assert len(T) == len(d) and np.allclose(np.asarray(T["v"], float), vd), "lvm_kins.ecsv row order differs from K.data"
d = T
out = dict(binNum=np.asarray(d["binNum"]), x=np.asarray(d["x"], float), y=np.asarray(d["y"], float),
           v_mean=v, sigma=np.sqrt(np.maximum(var, 0)), mass=mass,
           v_gh=vd + np.sqrt(2) * sd * hn[:, 1], sigma_gh=sd * (1 + np.sqrt(2) * hn[:, 2]), h3=hn[:, 3], h4=hn[:, 4],
           v_d=vd, sigma_d=sd, h3_d=np.asarray(d["h3"], float), h4_d=np.asarray(d["h4"], float))
np.savez(out_path, **out)
r = np.hypot(out["x"], out["y"])
print(f"{name}: {len(v)} apertures, R {r.min():.0f}-{r.max():.0f} arcsec; median model-data: "
      f"v_mean-v_d {np.median(out['v_mean'] - vd):.2f}, sigma-sigma_d {np.median(out['sigma'] - sd):.2f}, "
      f"sigma_gh-sigma_d {np.median(out['sigma_gh'] - sd):.2f}", flush=True)
