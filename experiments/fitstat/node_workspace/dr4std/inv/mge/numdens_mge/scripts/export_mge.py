"""Export an MGE (rows L, sigma, q in ADU units) to DYNAMITE's mge.ecsv, and the surface density we expect from it.  Imported (run_direct.export, tests); no command line.

Units.  `sol` rows are mgefit model units: total light L = 2 pi q sigma^2 I0 in ADU (I0 = peak SB in
ADU/arcsec^2, image in ADU/arcsec^2 on a 1" pixel grid), sigma [arcsec], q.  So
    I0 = L / (2 pi q sigma^2)                     [ADU/arcsec^2]
    I  = legacy.counts_to_Lsun_pc2(I0, zp, Msun)   [Lsun/pc^2]   (zp = total-flux ZP, Msun = SDSS_r)

Frame (see dynamite_dataprep/dynamite_frame.py).  Our sky frame is x West, y North; DYNAMITE input is
x East.  The aperture frame has PA = pa_deg (N through E, 104.3 deg).  PA_twist_j = SIGN * (PA_j - pa_deg),
where PA_j is the Gaussian's major-axis PA on the sky (N through E).  SIGN is pinned by
tests/test_export.py::test_dynamite_roundtrip against DYNAMITE's own projected surface density.
All exports here have PA_twist = 0 (D31): the model major axis is the aperture frame.

DYNAMITE's loader sets q > 0.9999 to 0.9999 (MGE.validate_q_values).  The exporter applies the same clip
(at fixed peak I) so the file holds exactly what DYNAMITE will use; the change in the model is < 1e-4.
The older CLI (v3/v4r/v5 exports, outer-twist variant, unit check, export plot) is in _archive/scripts/export_mge_legacy_cli.py.
"""
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REFIT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from legacy import counts_to_Lsun_pc2, CENTRE, D_KPC  # noqa: E402

SIGN = -1.0  # PA_twist = SIGN * (PA_j - pa_deg); pinned by test_dynamite_roundtrip
Q_MAX = 0.9999  # dynamite.mges.MGE.validate_q_values
PA_APERTURE = 104.3


PA_PHOT = 105.22905684453298  # fit_FIDUCIAL.npz pa_deg (find_galaxy, DECam <= 180")
DYN = os.path.expanduser("~/research/dynamite")


def peak_sb_adu(sol):
    """Peak SB per Gaussian [ADU/arcsec^2] from total light, sigma, q."""
    L, s, q = np.asarray(sol, float)[:3]
    return L / (2 * np.pi * q * s ** 2)


def gaussian_table(sol, pa_deg, twist, zp, Msun):
    """(I [Lsun/pc^2], sigma, q_clipped, PA_twist_file, PA_sky) for the exported Gaussians."""
    sol = np.asarray(sol, float)
    twist = np.broadcast_to(np.asarray(twist, float), sol.shape[1:]).copy()
    I = counts_to_Lsun_pc2(peak_sb_adu(sol), zp, Msun)
    q = np.minimum(sol[2], Q_MAX)
    return I, sol[1].copy(), q, SIGN * twist, pa_deg + twist


def our_surface_density(sol, pa_deg, twist, pts, zp, Msun):
    """Independent sky-frame model [Lsun/pc^2] at pts (N,2) = (x_West, y_North) arcsec.

    Gaussian j: major-axis PA_j = pa_deg + twist_j (N through E), sigma_minor = q sigma.  Uses the clipped q
    that is written to the file."""
    I, s, q, _, pa = gaussian_table(sol, pa_deg, twist, zp, Msun)
    pts = np.atleast_2d(np.asarray(pts, float))
    out = np.zeros(len(pts))
    for Ij, sj, qj, pj in zip(I, s, q, pa):
        p = np.radians(pj)
        u = -pts[:, 0] * np.sin(p) + pts[:, 1] * np.cos(p)   # along the major axis
        v = -pts[:, 0] * np.cos(p) - pts[:, 1] * np.sin(p)   # along the minor axis
        out += Ij * np.exp(-0.5 * (u ** 2 + (v / qj) ** 2) / sj ** 2)
    return out


def git_hash(path):
    try:
        h = subprocess.check_output(["git", "-C", path, "log", "--oneline", "-1"], text=True).strip()
        dirty = subprocess.check_output(["git", "-C", path, "status", "--short", "--untracked-files=no"], text=True).strip()
        return h + (" (+ uncommitted changes in working tree)" if dirty else "")
    except Exception as e:  # pragma: no cover
        return f"unknown ({e})"


def export(sol, pa_deg, twist, zp, Msun, path, comments=()):
    """Write a DYNAMITE mge.ecsv (columns I [solLum/pc2], sigma [arcsec], q, PA_twist); returns the path."""
    import astropy.units as u
    from astropy.table import Table
    I, s, q, pat, _ = gaussian_table(sol, pa_deg, twist, zp, Msun)
    t = Table()
    t["I"] = I * (u.Lsun / u.pc ** 2)
    t["sigma"] = s * u.arcsec
    t["q"] = q
    t["PA_twist"] = pat + 0.0
    t.meta["comments"] = list(comments)
    t.write(str(path), format="ascii.ecsv", overwrite=True)
    return path


def header(variant, source, dnums, zpd, twisted=False):
    return [
        "MGE of omega Cen (NGC 5139), numdens/mge/refit Task 9a. Input frame: x East (DYNAMITE); Gaussians are orientation-free here.",
        f"variant: {variant}",
        f"source: {source}",
        f"decisions: {dnums}",
        f"band: DECam r calibrated to SDSS r (AB) via Gaia DR3 XP synthetic photometry (D12); total-flux zero point "
        f"zp = {zpd['zp_mag']:.4f} mag (zp_sys = {zpd['zp_sys']}, D13); m = zp - 2.5 log10(ADU), ADU = total counts in 920 s",
        f"Msun = {zpd['Msun_r']} (SDSS r AB; Willmer 2018, ApJS 236, 47, table 'Magnitudes of the Sun'); I in Lsun/pc2 = peak SB of each Gaussian",
        f"distance D = {D_KPC} kpc (sigma in arcsec is distance-independent)",
        f"centre (fixed, AvdM10): RA = {CENTRE.ra.deg:.7f} deg, Dec = {CENTRE.dec.deg:.7f} deg",
        (f"PA_twist = {SIGN:+.0f} * (PA_j - {PA_PHOT:.2f}) (outer twist, D45/D47): core Gaussians PA_twist = 0 as in the v3 files (D31; photometric PA {PA_PHOT:.2f} "
         f"vs aperture {PA_APERTURE} not applied), the outermost Gaussian is twisted relative to the fit PA to its fitted PA."
         if twisted else
         f"PA_twist = 0 for all Gaussians (D24/D31): model major axis = aperture frame PA = {PA_APERTURE} deg. "
         f"Photometric PA = {PA_PHOT:.2f} deg; photometric minus kinematic offset = {PA_PHOT - PA_APERTURE:.2f} deg (not applied; D25)."),
        f"Twist sign convention (pinned by tests/test_export.py): PA_twist = {SIGN:+.0f} * (PA_sky - aperture PA).",
        "q values > 0.9999 are clipped to 0.9999 (DYNAMITE's own clip, peak I kept)",
        f"numdens git: {git_hash(os.path.join(REFIT, '..'))}",
        f"dynamite git: {git_hash(DYN)}",
        f"shape inputs: {SHAPE_INPUTS}",
        f"date: {DATE}",
    ]

SHAPE_INPUTS = DATE = ""     # set by run_direct.export before header() is called
