"""The sky frame DYNAMITE input must be written in, and the converter for it.

This module is the single authority for the sky-coordinate convention of every
file DYNAMITE reads. If you are about to hand-edit an ``aperture.dat`` angle, or
add a new kinematic dataset, read this docstring first.

TL;DR
-----
DYNAMITE input is written **x-East, y-North, v positive = receding**.
Everything else in this repo is **x-West** (a display convention; see
``../CLAUDE.md``). The flip happens exactly once, here, at the writer boundary,
via :func:`convert_datapack`. Do not flip it anywhere else.


Why: DYNAMITE's projection is right-handed and its LOS is the cross product
-------------------------------------------------------------------------
DYNAMITE inherits the projection matrix of van den Bosch et al. (2008), MNRAS
385, 647, eq. 4, reproduced verbatim in ``legacy_fortran/orblib_f_new_mirror.f90``
``project_n`` (lines ~1076-1101)::

    x'     = -sin(phi) x + cos(phi) y
    y'     = -cos(theta)cos(phi) x - cos(theta)sin(phi) y + sin(theta) z
    losvel = +sin(theta)cos(phi) vx + sin(theta)sin(phi) vy + cos(theta) vz
    pm_x   = -sin(phi) vx + cos(phi) vy                    <- same row as x'
    pm_y   = -cos(theta)cos(phi) vx - ... + sin(theta) vz   <- same row as y'

Two facts follow, and together they fix the input frame completely:

1. ``x_hat' cross y_hat' == +z_hat'`` **exactly**, for all (theta, phi). The
   triad is right-handed; ``det P = +1``. (Checked in ``_check()`` below.)
2. ``pm_x``, ``pm_y`` and ``losvel`` are the three components of one velocity
   vector in that one triad -- they use the same matrix rows as ``x'``, ``y'``
   and ``z'``.

So whatever sky frame we hand DYNAMITE, the data's own ``(x, y, v_los)`` must be
right-handed in the same sense: ``v_los`` must be measured along
``x_hat cross y_hat``.

Take North for y (universal) and receding-positive for v (universal; see
"Sources" below -- no paper in this lineage ever flips the LOS sign). Then:

===============  ====================  ==================  =========
data x-axis      x_hat cross y_hat     v must be           verdict
===============  ====================  ==================  =========
East             away from observer    receding-positive   CONSISTENT
West             toward the observer   approaching         inconsistent
===============  ====================  ==================  =========

``East cross North = away from observer``; ``West cross North = toward the
observer``. Hence **x-East**.

This is not a departure from astronomical convention -- it is the only way to
*keep* it. The raw catalogues are already East-native: Gaia and HST give
``pmra`` East-positive and every radial velocity is receding-positive, so
``(East, North, receding)`` is right-handed as delivered and matches DYNAMITE
with no conversion at all. "x increases West" is how a sky *image* is
displayed (East to the left), i.e. a matplotlib concern -- handle it with
``ax.invert_xaxis()`` at plot time, never in stored data. Promoting that
display convention to a storage convention is what made this repo's triad
left-handed, and a left-handed triad is invisible in LOS-only data (see the
parity note below), so it survived undetected until proper motions were added.


The aperture angle: measured in the file's OWN frame
---------------------------------------------------
DYNAMITE's documented rule (``docs/getting_started/code_overview.rst``, and the
reference implementation ``dynamite/data_prep/generate_kin_input.py`` lines
296-316) is::

    angle_deg, _, _ = pafit.fit_kinematic_pa(x, y, vel)   # the DATA's own frame
    angle_deg = 90 - angle_deg

``pafit`` returns ``theta_maj + 90`` (mod 180), where ``theta_maj`` is the
receding major axis measured counter-clockwise from ``+x`` **in whatever frame
you pass it** (calibrated against synthetic fields in ``_check()``). So the rule
reduces to

    angle_deg = -theta_maj                       (mod 360)

which is exactly the docstring in ``dynamite/data.py``: "angle in degrees
measured counter clockwise from the galaxy major axis to the X-axis of the input
data". It is **frame-agnostic**: correct for x-East and x-West alike, because
``theta_maj`` is measured in the frame you wrote. It says nothing about
East/West -- it only aligns the major axis. The handedness above is a separate,
independent constraint.

Verified on DYNAMITE's own shipped reference dataset (NGC 6278):
``theta_maj = 36.2 deg``, ``aperture.dat`` carries ``-35.5`` -> agreement 0.7 deg.

**The bug this caused.** All four notebooks substituted the *astronomical* PA
(``PA_KIN = 104.3``, measured North-through-East on the sky) into a slot that
wants ``pafit``'s *data-frame* angle. In an x-West frame those agree mod 180 but
differ by 180 in branch: ``pafit`` on our own ``veldist`` data returns 106.0
(mod 180), numerically ~= 104.7, which is precisely why the substitution looked
right -- while its full-circle value is ``theta_maj + 90 = 284.7``, giving
``90 - 284.7 = -194.7 == 165.3``. Hence ``270 - PA_KIN`` happened to be the
correct number *for x-West data*, for a reason unrelated to the one recorded in
CLAUDE.md at the time.

In the x-East frame written here, ``theta_maj = 90 - PA_KIN``, so

    angle_deg = PA_KIN - 90 = 14.3 deg

:func:`convert_datapack` recomputes this from the data it is writing and asserts
it against the measured LOS dipole, so no hard-coded PA is trusted.


Why a wrong frame is nearly invisible: parity
---------------------------------------------
A 180 deg error in ``angle_deg`` is a point reflection, and an East/West flip is
a mirror. Both leave every **even** quantity untouched -- surface brightness,
sigma, and ellipse orientation (defined only mod 180) all still match, which is
why bad frames survive review. Only **odd** quantities flip: the velocity
dipole, and ``mu_T`` (``mu_R`` does not). So:

- LOS-only data cannot detect a sky mirror at all: a mirror and a v sign flip
  produce identical mean-velocity maps. This is why ``90 - PA`` sufficed for
  fifteen years of galaxy modelling with this code.
- Add proper motions and the two separate: a mirror flips ``mu_T`` but not the
  LOS sign; a v sign flip does the opposite. That is what makes the frame
  finally measurable -- and what made a half-corrected datapack show *perfect*
  PM maps alongside an exactly-inverted LOS field.

The cheapest confirmation that a re-run is correct is therefore: ``mu_T`` and the
LOS dipole must agree with the data **simultaneously**.


Sources
-------
- van den Bosch et al. 2008, MNRAS 385, 647 (arXiv:0712.0113) -- eq. 4, the
  projection matrix DYNAMITE uses. Right-handed, ``det = +1``.
- van de Ven et al. 2006, A&A 445, 513 (astro-ph/0509228) -- omega Cen with
  LOS + PM. Uses ``x'' = -d(alpha)cos(delta)`` (**x-West**) and states in a
  footnote: "In the common (mathematical) definition of a Cartesian coordinate
  system the z'-axis would point towards us, but here we adopt the astronomical
  convention to have positive line-of-sight away from us." Their projection is
  therefore **left-handed** (``det = -1``, checked in ``_check()``).
- Watkins et al. 2013, MNRAS 436, 2598 (arXiv:1308.4789) -- same lineage, says
  it outright: "while the intrinsic coordinates describe a right-handed system,
  the sky coordinates describe a *left-handed* system". They absorb a 180 deg
  PA choice by negating the MGE rotation parameters, footnoted in their Table 1.

Note the trap in the literature itself: van de Ven uses PA = 100 deg and Watkins
PA = -80 deg for the *same cluster and the same reduced data*, paired with
opposite signs on the rotation term. Both are right; only a one-line footnote
keeps them distinguishable.

Those papers own their projection matrices, so they made the *model*
left-handed to match the data. DYNAMITE's is hard-coded right-handed in Fortran,
so we must instead adapt the *data* -- which is what this module does.

DYNAMITE itself documents none of this: a grep of its ``docs/`` tree for
East/West/North/receding/handedness returns nothing, and the ``ProperMotions``
docstring (``dynamite/kinematics.py``) lists ``PM_2dhist``, ``vxrange``,
``vyrange``, ``xbin``, ``ybin`` without ever saying which way vx and vy point.
Proper-motion support landed 2026-06-03 (``9ccc416``, "2d histograms" #442) with
no documented frame, so there is no upstream convention to defer to.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

__all__ = [
    "PA_KIN",
    "aperture_angle_deg",
    "measure_theta_maj",
    "convert_datapack",
    "check_datapack",
]

# Kinematic position angle of omega Cen's RECEDING side, degrees, measured on
# the sky North-through-East. A sky quantity: independent of any file's x-axis
# convention. Consistent with van de Ven+2006 (100 deg) and Watkins+2013
# (-80 deg == 280 deg, the opposite end) for the same major axis.
PA_KIN = 104.3

# Datasets in a production datapack: (aperture file, bins file, data file, kind).
# 'kind' selects how the data file is transformed -- see _convert_* below.
DATASETS = [
    ("veldist_aperture.dat", "veldist_bins.dat", "veldist_kinematics.ecsv", "losvd"),
    ("lvm_aperture.dat", "lvm_bins.dat", "lvm_kins.ecsv", "gh"),
    ("hst_veldist_aperture.dat", "hst_veldist_bins.dat", "hst_veldist_pm_2dhist.npz", "pm"),
    ("gaia_veldist_aperture.dat", "gaia_veldist_bins.dat", "gaia_veldist_pm_2dhist.npz", "pm"),
]

# Outer relative-PM fields (relative-PM scheme only; plan 2026-10-16) and Gaia DR4 RVS.
# Optional: converted and checked when present in a pack, so packs without them still pass.
OUTER_PM_DATASETS = [
    (f"{n}_veldist_aperture.dat", f"{n}_veldist_bins.dat", f"{n}_veldist_pm_2dhist.npz", "pm")
    for n in ("ziliotto", "scalco_f2f3", "bellini_f1", "gaia_dr4")
] + [
    ("rvs_veldist_aperture.dat", "rvs_veldist_bins.dat", "rvs_veldist_kinematics.ecsv", "losvd"),
]


def datasets_in(pack_dir) -> list:
    """DATASETS plus every outer PM set whose aperture file is in ``pack_dir``."""
    return DATASETS + [d for d in OUTER_PM_DATASETS if (Path(pack_dir) / d[0]).exists()]


def aperture_angle_deg(pa_kin: float = PA_KIN) -> float:
    """``angle_deg`` for the fourth line of ``aperture.dat``, x-East frame.

    In an x-East frame a sky position angle ``p`` sits at file angle ``90 - p``,
    so ``theta_maj = 90 - pa_kin`` and DYNAMITE's rule ``angle_deg = -theta_maj``
    gives ``pa_kin - 90``. For omega Cen: ``104.3 - 90 = 14.3`` deg.

    (For reference, the x-West value is ``270 - pa_kin = 165.7`` deg -- correct
    for x-West data, which is not what we write. See the module docstring.)
    """
    return (pa_kin - 90.0) % 360.0


def measure_theta_maj(x, y, v) -> float:
    """File-frame angle of the receding side, degrees in [0, 360).

    Least-squares dipole ``v ~ a*x + b*y + c``; the receding direction is
    ``atan2(b, a)``. Unlike ``pafit`` this resolves the full circle rather than
    mod 180, which is the whole point -- the 180 deg branch is exactly what has
    been got wrong here before.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    v = np.asarray(v, float)
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(v)
    A = np.column_stack([x[ok], y[ok], np.ones(int(ok.sum()))])
    a, b, _ = np.linalg.lstsq(A, v[ok], rcond=None)[0]
    return float(np.degrees(np.arctan2(b, a)) % 360.0)


def _angular_sep(u: float, w: float) -> float:
    """Unsigned separation between two angles in degrees, in [0, 180]."""
    return float(abs((u - w + 180.0) % 360.0 - 180.0))


def _rewrite_aperture(src: Path, dst: Path, angle_deg: float) -> dict:
    """Mirror the aperture box in x and set the new angle.

    Under ``x -> -x`` the box ``[x_start, x_start + x_size]`` maps to
    ``[-(x_start + x_size), -x_start]``, so only ``x_start`` changes; the extent,
    the y values and the pixel counts are untouched.
    """
    lines = [ln for ln in src.read_text().splitlines() if ln.strip()]
    body = [ln for ln in lines if not ln.strip().startswith("#")]
    x_start, y_start = (float(t) for t in body[0].split())
    x_size, y_size = (float(t) for t in body[1].split())
    nx, ny = (int(t) for t in body[3].split())

    new_x_start = -(x_start + x_size)
    with open(dst, "w") as f:
        f.write("#counter_rotation_boxed_aperturefile_version_2 \n")
        f.write(f"\t{new_x_start:f}\t{y_start:f} \n")
        f.write(f"\t{x_size:f}\t{y_size:f} \n")
        f.write(f"\t{angle_deg:f} \n")
        f.write(f"\t{nx}\t{ny} \n")
    return {"nx": nx, "ny": ny}


def _rewrite_bins(src: Path, dst: Path, nx: int, ny: int) -> None:
    """Mirror the pixel->bin grid in x.

    ``bins.dat`` is a flattened ``(ny, nx)`` row-major grid (x varies fastest),
    so mirroring x is ``grid[:, ::-1]``. Bin IDs themselves are unchanged: the
    same stars are in the same bin, the bin just sits at mirrored x.
    """
    lines = [ln for ln in src.read_text().splitlines() if ln.strip()]
    body = [ln for ln in lines if not ln.strip().startswith("#")]
    n_total = int(body[0].split()[0])
    ids = np.array([int(t) for ln in body[1:] for t in ln.split()], dtype=int)
    if ids.size != n_total or n_total != nx * ny:
        raise ValueError(f"{src.name}: {ids.size} ids, header {n_total}, nx*ny={nx * ny}")

    mirrored = ids.reshape(ny, nx)[:, ::-1].ravel()
    with open(dst, "w") as f:
        f.write("#Counterrotation_binning_version_1\n")
        f.write(f"{n_total}\n")
        for start in range(0, n_total, 10):
            f.write("\t" + "\t".join(str(v) for v in mirrored[start : start + 10]) + "\n")


def _convert_losvd(src: Path, dst: Path) -> tuple:
    """BayesLOSVD table: negate ``xbin``. ``v`` and ``losvd_*`` are untouched.

    The LOSVD histograms live on a velocity axis, which a sky mirror does not
    touch. Only positions move.
    """
    from astropy.table import Table

    t = Table.read(src)
    theta_before = measure_theta_maj(t["xbin"], t["ybin"], t["v"])
    t["xbin"] = -np.asarray(t["xbin"], float)
    t.write(dst, format="ascii.ecsv", overwrite=True)
    side = src.with_name(src.stem + "_stars.npz")  # veldist 1D star_data sidecar
    if side.exists():  # LOS velocities are untouched by the mirror: copy as is
        import shutil
        shutil.copyfile(side, dst.with_name(dst.stem + "_stars.npz"))
    return theta_before, measure_theta_maj(t["xbin"], t["ybin"], t["v"])


def _convert_gh(src: Path, dst: Path) -> tuple:
    """Gauss-Hermite table: negate ``x``. ``v``, ``sigma``, ``h3..h6`` untouched.

    GH coefficients describe the LOSVD's shape in velocity, which a sky mirror
    does not affect. In particular ``h3``/``h5`` are odd in *v*, not in *x*, so
    they do not flip here.
    """
    from astropy.table import Table

    t = Table.read(src)
    theta_before = measure_theta_maj(t["x"], t["y"], t["v"])
    t["x"] = -np.asarray(t["x"], float)
    t.write(dst, format="ascii.ecsv", overwrite=True)
    return theta_before, measure_theta_maj(t["x"], t["y"], t["v"])


def _pm_hist_means(h, vxrange: float, vyrange: float) -> tuple:
    """Per-aperture (mean pm1, mean pm2) of a written PM 2D histogram.

    Grids are symmetric about zero, so centres are plain linspace
    midpoints; empty apertures come back NaN. Used only to assert the
    mirror did what the docstring says (pm1 invariant, pm2 flipped).
    """
    h = np.asarray(h, dtype=float)
    kx, ky = h.shape[1], h.shape[2]
    cx = np.linspace(-vxrange, vxrange, 2 * kx + 1)[1::2]
    cy = np.linspace(-vyrange, vyrange, 2 * ky + 1)[1::2]
    s = h.sum(axis=(1, 2))
    w = np.where(s[:, None, None] > 0, h / s[:, None, None], np.nan)
    m1 = np.nansum(w * cx[None, :, None], axis=(1, 2))
    m2 = np.nansum(w * cy[None, None, :], axis=(1, 2))
    return m1, m2


def _convert_pm(src: Path, dst: Path) -> None:
    """Proper-motion 2D histograms: negate ``xbin``, and mirror the vy axis.

    ``PM_2dhist`` has shape ``(n_bins, n_vx, n_vy)`` where ``vx`` is the
    component along the major axis (``pm1``) and ``vy`` along the minor axis
    (``pm2``). Under ``x -> -x``:

    - ``pm1`` is **invariant**. It is ``pm . a_hat``, a projection of one
      physical vector onto one physical direction; mirroring flips the
      components of both, and the dot product is unchanged.
    - ``pm2`` **flips sign**. It is the component along ``a_hat`` rotated +90 deg
      *in the data frame*, and that rotation sense reverses under a mirror.

      Concretely, with ``a_hat = (sin PA, cos PA)`` in (East, North) components,
      the required minor axis is ``a_hat`` rotated +90 deg in the East->North
      sense, ``(-cos PA, sin PA)``. The x-West pipeline produced
      ``(+cos PA, -sin PA)`` -- exactly its negative.

    Since the vy grid is ``linspace(-vyrange, +vyrange)`` and symmetric about
    zero, negating ``pm2`` is a reversal of the vy index axis. ``vxrange`` and
    ``vyrange`` are unchanged.

    Getting this one sign wrong reintroduces the original bug with PM maps that
    still look plausible, so :func:`convert_datapack` asserts it below.
    """
    d = dict(np.load(src))
    n_vy = d["PM_2dhist"].shape[2]
    if n_vy % 2 == 0:
        raise ValueError(
            f"{src.name}: n_vy={n_vy} is even; a symmetric-grid reversal assumes "
            "an odd number of velocity bins (DYNAMITE requires odd)."
        )
    m1_before, m2_before = _pm_hist_means(
        d["PM_2dhist"], float(d["vxrange"]), float(d["vyrange"]))
    d["xbin"] = -np.asarray(d["xbin"], float)
    d["PM_2dhist"] = d["PM_2dhist"][:, :, ::-1].copy()
    d["PM_2dhist_sigma"] = d["PM_2dhist_sigma"][:, :, ::-1].copy()
    if "PM_lap_h0" in d:  # veldist star_data export: same cells, same mirror
        d["PM_lap_h0"] = d["PM_lap_h0"][:, :, ::-1].copy()
    if "PM_star_cell" in d:
        # cell = ix * n_vy + iy -> ix * n_vy + (n_vy - 1 - iy); re-sort each
        # star's entries so the CSR rows keep ascending cell indices
        ptr = d["PM_star_indptr"]
        cell = np.asarray(d["PM_star_cell"], np.int64)
        cell = (cell // n_vy) * n_vy + (n_vy - 1 - cell % n_vy)
        mass = np.asarray(d["PM_star_mass"]).copy()
        for r in range(len(ptr) - 1):
            o = np.argsort(cell[ptr[r]:ptr[r + 1]], kind="stable") + ptr[r]
            cell[ptr[r]:ptr[r + 1]], mass[ptr[r]:ptr[r + 1]] = cell[o], mass[o]
        d["PM_star_cell"] = cell.astype(d["PM_star_cell"].dtype)
        d["PM_star_mass"] = mass
    m1_after, m2_after = _pm_hist_means(
        d["PM_2dhist"], float(d["vxrange"]), float(d["vyrange"]))
    # The pm2 sign is the one that silently reintroduces the frame bug
    # (2026-08-17), so it is asserted, not trusted: pm1 (major-axis
    # projection) is invariant under the mirror, pm2 flips sign exactly.
    # Tolerance is float noise, not science: the transform is an exact
    # index reversal on an unchanged grid.
    ok = np.isfinite(m1_before) & np.isfinite(m1_after)
    bad1 = np.abs(m1_after[ok] - m1_before[ok]).max(initial=0.0)
    bad2 = np.abs(m2_after[ok] + m2_before[ok]).max(initial=0.0)
    if bad1 > 1e-6:
        raise AssertionError(
            f"{src.name}: pm1 not invariant under the mirror "
            f"(max |d| = {bad1:.3e} km/s) -- the vy reversal is wrong"
        )
    if bad2 > 1e-6:
        raise AssertionError(
            f"{src.name}: pm2 did not flip sign under the mirror "
            f"(max |d| = {bad2:.3e} km/s) -- the vy reversal is wrong"
        )
    np.savez(dst, **d)


def convert_datapack(src_dir, dst_dir, pa_kin: float = PA_KIN, tol_deg: float = 8.0, partial: bool = False):
    """Convert a whole x-West datapack into the x-East frame DYNAMITE wants.

    This is the writer boundary. Everything upstream of it stays x-West; nothing
    downstream of it is x-West. Run it after regenerating any dataset.

    The new ``angle_deg`` is derived from ``pa_kin`` via
    :func:`aperture_angle_deg` and then **checked against the LOS dipole
    actually present in the converted files** -- so a stale or mis-signed PA is
    caught here rather than surviving into a 90-core model run.

    Parameters
    ----------
    src_dir, dst_dir : path-like
        Input (x-West) and output (x-East) directories. ``dst_dir`` is created.
        ``src_dir`` is never modified.
    pa_kin : float
        Receding-side kinematic PA on the sky, degrees N through E.
    tol_deg : float
        Allowed disagreement between the PA-derived angle and each LOS
        dataset's measured dipole. The LVM dipole is noisy (few bins, wide
        errors) so this is loose by design; it is a blunder detector, not a fit.

    Returns
    -------
    dict
        ``{'angle_deg': float, 'checks': [...]}`` -- the report also printed.
    """
    src_dir = Path(src_dir)
    dst_dir = Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    angle_deg = aperture_angle_deg(pa_kin)
    theta_maj_expected = (90.0 - pa_kin) % 360.0
    checks = []

    print(f"x-West -> x-East:  {src_dir}  ->  {dst_dir}")
    print(f"  PA_KIN = {pa_kin} deg  ->  theta_maj(x-East) = {theta_maj_expected:.1f} deg"
          f"  ->  angle_deg = {angle_deg:.1f} deg")

    datasets = datasets_in(src_dir)
    if partial:  # single-dataset packs (e.g. gaia_dr4_rvs_veldist): convert what is there; a full pack keeps the missing-file error
        datasets = [d for d in datasets if (src_dir / d[0]).exists()]
        assert datasets, f"no known dataset in {src_dir}"
    for ap_name, bins_name, data_name, kind in datasets:
        ap_src, bins_src, data_src = (src_dir / n for n in (ap_name, bins_name, data_name))
        for p in (ap_src, bins_src, data_src):
            if not p.exists():
                raise FileNotFoundError(p)

        geom = _rewrite_aperture(ap_src, dst_dir / ap_name, angle_deg)
        _rewrite_bins(bins_src, dst_dir / bins_name, geom["nx"], geom["ny"])

        if kind == "losvd":
            before, after = _convert_losvd(data_src, dst_dir / data_name)
        elif kind == "gh":
            before, after = _convert_gh(data_src, dst_dir / data_name)
        else:
            _convert_pm(data_src, dst_dir / data_name)
            before = after = None

        if after is None:
            print(f"  {data_name:34} PM: xbin negated, vy axis mirrored (pm2 -> -pm2)")
            continue

        # A mirror must send theta -> 180 - theta, and the result must match the
        # angle we wrote. Both are checked: the first catches a broken transform,
        # the second a wrong PA.
        mirror_ok = _angular_sep(after, 180.0 - before)
        agrees = _angular_sep(after, theta_maj_expected)
        checks.append({"dataset": data_name, "theta_before": before,
                       "theta_after": after, "vs_expected": agrees})
        print(f"  {data_name:34} theta_maj {before:6.1f} -> {after:6.1f} deg "
              f"(mirror residual {mirror_ok:.2f}, vs PA {agrees:.1f})")
        if mirror_ok > 1e-6:
            raise AssertionError(
                f"{data_name}: mirror did not send theta -> 180-theta "
                f"({after:.3f} vs {180.0 - before:.3f})"
            )
        if agrees > tol_deg:
            raise AssertionError(
                f"{data_name}: measured receding axis {after:.1f} deg disagrees with "
                f"PA_KIN={pa_kin} (expects {theta_maj_expected:.1f} deg) by "
                f"{agrees:.1f} deg > tol {tol_deg}. Either PA_KIN is stale or the "
                "data's frame is not what this converter assumes."
            )

    # veldist_gh_kinematics.ecsv rides on veldist_aperture.dat/veldist_bins.dat
    # (already rewritten above with the losvd entry), so it is not in DATASETS
    # -- but it carries its own x/y columns, and copying it unchanged left an
    # x-West table sitting inside the x-East pack. DYNAMITE itself takes bin
    # positions from the aperture/bins files, not from these columns, so that
    # was never a modelling bug; it is a trap for anything downstream that
    # plots or re-derives geometry from the table. Mirror it like any other GH
    # table, and let the dipole check apply to it too.
    gh_extra = "veldist_gh_kinematics.ecsv"
    if (src_dir / gh_extra).exists():
        before, after = _convert_gh(src_dir / gh_extra, dst_dir / gh_extra)
        agrees = _angular_sep(after, theta_maj_expected)
        checks.append({"dataset": gh_extra, "theta_before": before,
                       "theta_after": after, "vs_expected": agrees})
        print(f"  {gh_extra:34} theta_maj {before:6.1f} -> {after:6.1f} deg "
              f"(vs PA {agrees:.1f})")
        if agrees > tol_deg:
            raise AssertionError(
                f"{gh_extra}: measured receding axis {after:.1f} deg disagrees "
                f"with PA_KIN={pa_kin} (expects {theta_maj_expected:.1f} deg)"
            )

    for extra in ("mge.ecsv",):
        p = src_dir / extra
        if p.exists():
            shutil.copy2(p, dst_dir / extra)
            print(f"  {extra:34} copied unchanged (MGE is orientation-free: PA_twist=0)")

    print(f"  done: angle_deg = {angle_deg:.6f} in all {len(datasets)} aperture files")
    return {"angle_deg": angle_deg, "checks": checks}


def check_datapack(datapack_dir, pa_kin: float = PA_KIN, tol_deg: float = 8.0) -> bool:
    """Validate any datapack, x-West or x-East, without modifying it.

    One tool instead of an assert copy-pasted into every notebook. Run it after
    regenerating anything::

        python dynamite_frame.py --check NGC5139_production_input_xeast

    Checks, per dataset that has a measurable LOS dipole:

    - ``angle_deg == -theta_maj`` in that file's own frame (the actual DYNAMITE
      rule, and the thing bug #1 got wrong);
    - which frame the file is in, by comparing ``theta_maj`` against the x-East
      prediction ``90 - PA`` and the x-West one ``90 + PA`` -- for PA=104.3 those
      are 345.7 and 194.3, never ambiguous;
    - that all apertures in the pack agree on one angle. A mixed pack is exactly
      the state that produced good PM maps beside an inverted LOS field.

    Returns True if everything is consistent, and prints a line per dataset.
    """
    from astropy.table import Table

    datapack_dir = Path(datapack_dir)
    east = (90.0 - pa_kin) % 360.0
    west = (90.0 + pa_kin) % 360.0
    ok = True
    angles = {}

    print(f"checking {datapack_dir}")
    for ap_name, _bins, data_name, kind in datasets_in(datapack_dir):
        ap = datapack_dir / ap_name
        if not ap.exists():
            print(f"  {ap_name:34} MISSING")
            ok = False
            continue
        body = [ln for ln in ap.read_text().splitlines()
                if ln.strip() and not ln.strip().startswith("#")]
        angles[ap_name] = float(body[2].strip())

        if kind == "pm":
            print(f"  {data_name:34} angle={angles[ap_name]:8.3f}  "
                  "(no LOS velocity: frame not checkable from this file alone)")
            continue

        xcol, ycol = ("xbin", "ybin") if kind == "losvd" else ("x", "y")
        t = Table.read(datapack_dir / data_name)
        theta = measure_theta_maj(t[xcol], t[ycol], t["v"])
        d_rule = _angular_sep(angles[ap_name], -theta)
        frame = "x-East" if _angular_sep(theta, east) < _angular_sep(theta, west) else "x-WEST"
        verdict = "ok" if d_rule <= tol_deg else "MISMATCH"
        if d_rule > tol_deg:
            ok = False
        print(f"  {data_name:34} angle={angles[ap_name]:8.3f}  theta_maj={theta:6.1f}  "
              f"wants {(-theta) % 360:7.1f}  [{frame}]  {verdict}")

    if len(set(round(a, 6) for a in angles.values())) > 1:
        print(f"  !! apertures disagree on the angle: {angles}")
        ok = False
    print("  RESULT:", "consistent" if ok else "INCONSISTENT -- do not run models")
    return ok


def _check() -> None:
    """Self-check for every claim in the module docstring that is checkable.

    ponytail: asserts in __main__ rather than a pytest file -- the durable
    version of this lives in dynamite_analysis/tests/test_dynamite_frame.py.
    """
    rng = np.random.default_rng(0)

    # 1. DYNAMITE's projection is right-handed: x' cross y' == +z'.
    for _ in range(20):
        th, ph = rng.uniform(0.1, 3.0), rng.uniform(0, 2 * np.pi)
        st, ct, sp, cp = np.sin(th), np.cos(th), np.sin(ph), np.cos(ph)
        P = np.array([[-sp, cp, 0.0],
                      [-ct * cp, -ct * sp, st],
                      [st * cp, st * sp, ct]])
        assert np.allclose(np.cross(P[0], P[1]), P[2]), "vdB08 P: x' x y' != z'"
        assert np.isclose(np.linalg.det(P), 1.0), "vdB08 P should be right-handed"

    # 2. van de Ven+2006 / Watkins+2013 really are left-handed (det = -1).
    for i in np.radians([15.0, 50.0, 90.0]):
        W = np.array([[1.0, 0, 0], [0, -np.cos(i), np.sin(i)], [0, np.sin(i), np.cos(i)]])
        assert np.isclose(np.linalg.det(W), -1.0), "Watkins+13 should be left-handed"

    # 3. Sky handedness: East x North is away from the observer, West x North
    #    is toward it. (+X screen = right = West, +Y = up = North, +Z = toward.)
    W_, N_, T_ = np.eye(3)
    assert np.allclose(np.cross(W_, N_), T_)          # West  x North = toward
    assert np.allclose(np.cross(-W_, N_), -T_)        # East  x North = away

    # 4. pafit returns theta_maj + 90 (mod 180) in the frame it is given, so
    #    90 - pafit == -theta_maj. This is what makes the documented rule
    #    frame-agnostic.
    try:
        import matplotlib
        matplotlib.use("Agg")
        from pafit.fit_kinematic_pa import fit_kinematic_pa
    except ImportError:
        print("  (skipped pafit calibration: pafit/matplotlib unavailable)")
    else:
        px = rng.uniform(-100, 100, 3000)
        py = rng.uniform(-100, 100, 3000)
        for th_true in [0.0, 36.0, 150.0, 194.7, 330.0]:
            d = np.radians(th_true)
            v = 0.1 * (px * np.cos(d) + py * np.sin(d))
            assert _angular_sep(measure_theta_maj(px, py, v), th_true) < 1.0
            got = fit_kinematic_pa(px, py, v, plot=False, quiet=True)[0]
            assert min(_angular_sep(got, th_true + 90.0),
                       _angular_sep(got, th_true - 90.0)) < 2.0, (th_true, got)

    # 5. The dipole fit resolves the full circle, not mod 180 -- the property
    #    pafit lacks and the reason this module does not use pafit directly.
    px = rng.uniform(-100, 100, 2000)
    py = rng.uniform(-100, 100, 2000)
    for th_true in [30.0, 210.0]:
        d = np.radians(th_true)
        v = 0.1 * (px * np.cos(d) + py * np.sin(d))
        assert _angular_sep(measure_theta_maj(px, py, v), th_true) < 1.0
    assert _angular_sep(measure_theta_maj(px, py, v), 30.0) > 170.0, "must not fold mod 180"

    # 6. A mirror sends theta -> 180 - theta, and the aperture angle follows.
    d = np.radians(194.7)
    v = 0.1 * (px * np.cos(d) + py * np.sin(d))
    assert _angular_sep(measure_theta_maj(-px, py, v), 180.0 - 194.7) < 1.0

    # 7. angle_deg == -theta_maj in the written (x-East) frame.
    assert _angular_sep(aperture_angle_deg(PA_KIN), -(90.0 - PA_KIN)) < 1e-9
    assert np.isclose(aperture_angle_deg(104.3), 14.3)

    # 8. NGC 6278, DYNAMITE's own shipped reference: angle_deg == -theta_maj.
    assert _angular_sep(-35.5, -36.2) < 1.0

    # 9. The pm2 sign claim in _convert_pm, which is the one frame statement
    #    that no dipole check can reach (the PM files carry no LOS velocity).
    #    Work in (East, North) throughout and let the x-West frame appear only
    #    where the notebooks introduce it.
    pa = np.radians(PA_KIN)
    major_en = np.array([np.sin(pa), np.cos(pa)])           # receding major axis
    minor_en = np.array([-np.cos(pa), np.sin(pa)])          # major rotated +90 E->N
    assert np.isclose(np.dot(major_en, minor_en), 0.0)
    cross_z = major_en[0] * minor_en[1] - major_en[1] * minor_en[0]
    assert np.isclose(cross_z, 1.0)                         # right-handed in (E, N)

    # What the x-West notebooks build: a_hat = (-sin PA, cos PA) in (x_West,
    # North), minor = a_hat rotated +90 in THAT frame, i.e. (-uy, ux).
    ux, uy = -np.sin(pa), np.cos(pa)
    to_en = np.array([-1.0, 1.0])                           # x_West -> East
    assert np.allclose(np.array([ux, uy]) * to_en, major_en), "pm1 axis"
    minor_west_en = np.array([-uy, ux]) * to_en
    assert np.allclose(minor_west_en, -minor_en), "x-West minor axis should be the negative"

    # Hence the mirror must flip pm2 and leave pm1 alone -- exactly what
    # _convert_pm does by reversing the vy index axis.
    assert np.allclose(-minor_west_en, minor_en)

    # 10. Reversing an odd, zero-centred velocity axis IS negation.
    for k in (15, 25, 63):
        c = 0.5 * (np.linspace(-50.0, 50.0, k + 1)[1:] + np.linspace(-50.0, 50.0, k + 1)[:-1])
        assert np.allclose(c[::-1], -c), "vy reversal is only negation on a symmetric grid"

    print("dynamite_frame: all self-checks passed")


if __name__ == "__main__":
    import sys

    if "--check" in sys.argv:
        target = sys.argv[sys.argv.index("--check") + 1]
        raise SystemExit(0 if check_datapack(target) else 1)
    if "--convert" in sys.argv:
        i = sys.argv.index("--convert")
        convert_datapack(sys.argv[i + 1], sys.argv[i + 2])
        raise SystemExit(0 if check_datapack(sys.argv[i + 2]) else 1)
    _check()
