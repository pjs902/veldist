"""r4_lambdaz.npz (orbit weights, circularity, radius) and r5_beta.npz (intrinsic anisotropy).

Pure numpy; reads the per-orbit properties (props_002_002.npz) and the weighted intrinsic cell
moments (cells_002_002.npz) that quadrupole_orbits/orbit_props.py and cell_moments.py wrote from the
orbit library of orblib_002_002 with THIS model's weights (asserted equal to the current
orbit_weights.ecsv below). No orbit library is re-read.
Usage: python extract_orbits.py     (seconds)
"""
import numpy as np
from astropy.table import Table
from common import GRID, ORBLIB, ML, OUT, PC_PER_ARCSEC

QO = f"{GRID}/quadrupole_orbits"
import os
if os.environ.get("PFIG_PROPS"):  # props/cells built by qo/ for another model and weight set
    P, C = np.load(os.environ["PFIG_PROPS"]), np.load(os.environ["PFIG_CELLS"])
    _f, _k = os.environ["PFIG_WEIGHTS"].split(":")
    w_now = np.asarray(np.load(_f, allow_pickle=True)[_k], float)
    MODEL = f"sBH_GP_grid_v4 {ORBLIB}/{ML} with weights {os.environ[chr(80)+'FIG_WEIGHTS']}. "
else:
    P = np.load(f"{QO}/props_002_002.npz")
    C = np.load(f"{QO}/cells_002_002.npz")
    w_now = np.asarray(Table.read(f"{GRID}/NGC5139_output/models/{ORBLIB}/{ML}/orbit_weights.ecsv")["weights"], float)
    MODEL = "sBH_GP_grid_v4 orblib_002_002/ml03.09 (kinchi2 512441.2). "
assert w_now.shape == P["weight"].shape and np.array_equal(w_now, P["weight"]), "props weights != current weights"

# ------------------------------------------------------------------ r4
w, lz, r, rmed, box = P["weight"], P["lz"], P["r"], P["rmed"], P["is_box"]
wn = w / w.sum()
shell_edges = np.array([0.0, 20.0, 100.0, 300.0, np.inf])
lz_edges = np.linspace(-1, 1, 41)
hist = np.array([np.histogram(lz[(r >= a) & (r < b)], bins=lz_edges, weights=wn[(r >= a) & (r < b)])[0]
                 for a, b in zip(shell_edges[:-1], shell_edges[1:])])
# counter-rotating fraction vs radius. Bulk sense = sign of the weighted mean lz beyond 180''
# (diagnostics.counterrotating_weight_fraction's convention). Box orbits (no net lz) are kept separate.
bulk = wn[(r >= 180) & ~box] @ lz[(r >= 180) & ~box]
bsign = 1.0 if bulk >= 0 else -1.0
re = np.geomspace(0.2, 4000.0, 26)
tube = ~box
w_co = np.array([wn[tube & (r >= a) & (r < b) & (bsign * lz > 0)].sum() for a, b in zip(re[:-1], re[1:])])
w_ct = np.array([wn[tube & (r >= a) & (r < b) & (bsign * lz < 0)].sum() for a, b in zip(re[:-1], re[1:])])
w_bx = np.array([wn[box & (r >= a) & (r < b)].sum() for a, b in zip(re[:-1], re[1:])])
with np.errstate(invalid="ignore", divide="ignore"):
    frac_all = w_ct / (w_co + w_ct + w_bx)
    frac_tube = w_ct / (w_co + w_ct)
desc = np.array([
    "r4_lambdaz.npz -- per-orbit weights and circularity of the best model. " + MODEL,
    "Orbit index i = row of orbit_weights.ecsv (45000 = 30000 tubes, mirror pairs interlaced [2k, 2k+1], then 15000 boxes; is_box marks the last 15000).",
    "weight [n]: raw NNLS orbit weight; weight_norm [n] = weight/sum (sums to 1; use this for fractions).",
    "lz [n]: DYNAMITE's dither-averaged orbit-class circularity Lz/(r sqrt(c4)) with c4 the 5th orbclass column (~v_rms^2; |lz|<=1; = diagnostics.get_orbit_r_lz_weights, same as dynamite's own orbit plot), SIGN-NORMALISED so that the inner half-mass has net lz>0. It is NOT tied to the sky rotation sense.",
    "r_arcsec [n]: dither-averaged mean orbital radius [arcsec] (the radius DYNAMITE's orbit plots use); r_med_arcsec [n]: density-weighted median cell radius [arcsec] (orbit_props.py). pc = arcsec * 0.026635.",
    "thick [n]: t = <z^2>/<r^2> of the orbit (1/3 round, ->0 equatorial).",
    "shell_edges [5]: [0,20,100,300,inf] arcsec in r_arcsec; lz_edges [41]: bins in lz. hist_shell_lz [4,40]: sum of weight_norm per (shell, lz bin) (NOT renormalised per shell; shell_weight [4] = its row sums).",
    "Counter-rotation vs radius: r_edges [26] arcsec (log); w_co, w_counter, w_box [25]: weight_norm of tube orbits co-rotating with the bulk (bulk_sign*lz>0), counter-rotating (bulk_sign*lz<0), and box orbits in each r_arcsec bin. bulk_sign = sign of the weight-weighted mean lz of tubes beyond 180 arcsec.",
    "frac_counter_of_all = w_counter/(w_co+w_counter+w_box); frac_counter_of_tubes = w_counter/(w_co+w_counter) per bin (NaN if empty).",
    "Caution: with mirror-paired tubes of exactly equal and opposite lz in the library, a counter-rotating fraction of 0.5 means NO net rotation; net rotation is frac_co - frac_counter.",
])
np.savez(f"{OUT}/r4_lambdaz.npz", desc=desc, weight=w, weight_norm=wn, lz=lz, r_arcsec=r, r_med_arcsec=rmed,
         is_box=box, thick=P["thick"], shell_edges=shell_edges, lz_edges=lz_edges, hist_shell_lz=hist,
         shell_weight=hist.sum(1), r_edges=re, w_co=w_co, w_counter=w_ct, w_box=w_bx,
         frac_counter_of_all=frac_all, frac_counter_of_tubes=frac_tube, bulk_sign=bsign)
print("r4: bulk_sign", bsign, "shell weights", np.round(hist.sum(1), 4))
print("    counter fraction of tubes:", np.round(frac_tube, 2))

# ------------------------------------------------------------------ r5
S = C["S"][list(C["labels"]).index("all")]            # (nr, nth, nph, 13): raw d-weighted sums, unsymmetrised weights
redge = C["r"]
d = S[..., 0]
ok = d > 0
with np.errstate(invalid="ignore", divide="ignore"):
    m = S[..., 1:] / d[..., None]                      # means: x y z vx vy vz vx2 vy2 vz2 vxvy vyvz vzvx
x, y, z = m[..., 0], m[..., 1], m[..., 2]
v1 = m[..., 3:6]
v2 = np.empty(d.shape + (3, 3))
v2[..., 0, 0], v2[..., 1, 1], v2[..., 2, 2] = m[..., 6], m[..., 7], m[..., 8]
v2[..., 0, 1] = v2[..., 1, 0] = m[..., 9]
v2[..., 1, 2] = v2[..., 2, 1] = m[..., 10]
v2[..., 2, 0] = v2[..., 0, 2] = m[..., 11]
R = np.hypot(x, y)
rr = np.sqrt(R ** 2 + z ** 2)
with np.errstate(invalid="ignore", divide="ignore"):
    # basis columns = (e_r, e_theta, e_phi) in Cartesian, DYNAMITE's N_car2sph (plotter.py)
    er = np.stack([x / rr, y / rr, z / rr], -1)
    et = np.stack([x * z / (R * rr), y * z / (R * rr), -R / rr], -1)
    ep = np.stack([-y / R, x / R, np.zeros_like(R)], -1)
N = np.stack([er, et, ep], -1)                         # (..., 3 cart, 3 sph)
sig_c = v2 - v1[..., :, None] * v1[..., None, :]       # dispersion tensor about the CELL mean velocity (as DYNAMITE)
sig_s = np.einsum("...ia,...ij,...jb->...ab", N, sig_c, N)
srr, sth, sph = sig_s[..., 0, 0], sig_s[..., 1, 1], sig_s[..., 2, 2]
vs = np.einsum("...ia,...i->...a", N, v1)
with np.errstate(invalid="ignore", divide="ignore"):
    beta_cell = 1 - 0.5 * (sth + sph) / srr
beta_cell[~ok] = np.nan
# spherically averaged profile: DYNAMITE Plotter.anisotropy_single -- mass(d)-weighted sums of the
# diagonal dispersion elements over all (theta, phi) cells of a radial shell, no clipping
mass = np.where(ok, d, 0.0)
def shellsum(a):
    return np.nansum(np.where(ok, a, 0.0) * mass, axis=(1, 2))
with np.errstate(invalid="ignore", divide="ignore"):
    beta_r = 1 - 0.5 * (shellsum(sth) + shellsum(sph)) / shellsum(srr)
    r_mass = shellsum(rr) / mass.sum((1, 2))                          # mass-weighted mean cell radius
r_dyn = np.nanmean(rr, axis=(1, 2))                                   # DYNAMITE's (unweighted) rr
shell_mass = mass.sum((1, 2))
# meridional (R, z) sheet: collapse phi with the mass-weighted mean of beta (diagnostics._collapse_phi);
# R, z are plain phi-means of the cell-mean positions
def phimean(a):
    return np.nanmean(a, axis=2)
fin = ok & np.isfinite(beta_cell)
wb = np.where(fin, mass, 0.0)
with np.errstate(invalid="ignore", divide="ignore"):
    beta_mer = np.where(wb.sum(2) > 0, (np.where(fin, beta_cell, 0.0) * wb).sum(2) / wb.sum(2), np.nan)
sig_mer = lambda a: np.where(wb.sum(2) > 0, (np.where(fin, a, 0.0) * wb).sum(2) / wb.sum(2), np.nan)
# independent cross-check of the sphericalisation: isotropic limit of the per-cell trace
tr = srr + sth + sph
print("r5: cells with mass", int(ok.sum()), "of", ok.size, "; beta_r profile:", np.round(beta_r, 2))
print("    r_mass:", np.round(r_mass, 2))
assert np.all(np.isfinite(beta_r[shell_mass > 0])), "empty/NaN shell"
desc = np.array([
    "r5_beta.npz -- intrinsic velocity anisotropy of the best model from the weighted orbits. " + MODEL,
    "DEFINITION (same as dynamite Plotter.anisotropy_single / diagnostics.derive_meridional_fields): beta_r = 1 - (sigma_theta^2 + sigma_phi^2) / (2 sigma_r^2), sigma_ij = <v_i v_j> - <v_i><v_j> in the spherical basis at the cell-mean position, with the mean velocity subtracted PER CELL (so ordered rotation/streaming is excluded from sigma). >0 radial, <0 tangential. Not clipped.",
    "Source: weighted intrinsic moments on DYNAMITE's (r, theta, phi) orbit-library grid (cells_002_002.npz, label 'all' = the model's own, unsymmetrised weights); first octant only (x,y,z>0); 40 r-cells x 20 theta x 20 phi. Orbits dither-sampled, so cell-mean positions wobble by a few per cent.",
    "r_edges [41] arcsec: cell edges of the radial grid (first cell starts at 0, last cell is [2002, 5e5] -- do NOT use beyond ~1500 arcsec; data/orbits are sparse there).",
    "Spherical profile: r_prof_mass [40] = mass-weighted mean cell radius (arcsec; use as x), r_prof_dyn [40] = DYNAMITE's unweighted mean, beta_r [40] = 1 - 0.5(S_thth+S_phph)/S_rr with S_ii = sum over the shell's theta,phi cells of mass x sigma_ii (the quantity DYNAMITE's beta_plot shows); shell_mass [40] = sum of cell mass (model density units, arbitrary). Also sigma_{rr,thth,phph}_prof [40] = mass-weighted mean dispersion^2 in (km/s)^2 per shell.",
    "Meridional (R,z) sheet (phi-collapsed, mass-weighted; first quadrant R>=0, z>=0, mirror for the full plane): R_mer, z_mer [40,20] arcsec (phi-means of cell-mean positions), beta_mer [40,20], sigma_rr_mer / sigma_thth_mer / sigma_phph_mer [40,20] ((km/s)^2), mass_mer [40,20], v_phi_mer [40,20] (mean azimuthal velocity km/s, mass-weighted; sign = DYNAMITE's internal frame, not sky). NaN where a cell is empty. DYNAMITE masks cells with mass < 1e-3 of the peak (mass_mer/mass_mer.max() < 1e-3) in its plots.",
    "Cell-resolved arrays [40,20,20]: R_cell, z_cell, beta_cell, mass_cell.",
    "The IMBH/sBH-dominated centre: cells within ~1 arcsec of the centre rest on a handful of orbits -- treat beta there with caution.",
])
vphi = np.where(fin, vs[..., 2], 0.0)
np.savez(f"{OUT}/r5_beta.npz", desc=desc, r_edges=redge, r_prof_mass=r_mass, r_prof_dyn=r_dyn, beta_r=beta_r,
         shell_mass=shell_mass, sigma_rr_prof=shellsum(srr) / np.where(shell_mass > 0, shell_mass, np.nan),
         sigma_thth_prof=shellsum(sth) / np.where(shell_mass > 0, shell_mass, np.nan),
         sigma_phph_prof=shellsum(sph) / np.where(shell_mass > 0, shell_mass, np.nan),
         R_mer=phimean(R), z_mer=phimean(z), beta_mer=beta_mer, sigma_rr_mer=sig_mer(srr), sigma_thth_mer=sig_mer(sth),
         sigma_phph_mer=sig_mer(sph), mass_mer=mass.sum(2), v_phi_mer=np.where(wb.sum(2) > 0, (vphi * wb).sum(2) / np.where(wb.sum(2) > 0, wb.sum(2), 1), np.nan),
         R_cell=R, z_cell=z, beta_cell=beta_cell, mass_cell=mass)
