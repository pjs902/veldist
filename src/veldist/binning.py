"""Spatial binning targets based on information content rather than star count.

Voronoi binning conventionally equalises signal-to-noise across bins, and for
discrete tracers that is usually implemented as equalising the star count.
Star count is a proxy for information, and it is the wrong proxy whenever
measurement errors vary across the field: a hundred stars measured to 20 km/s
constrain a 10 km/s dispersion far less than a hundred measured to 1 km/s.

This module does not implement tessellation. ``vorbin``'s
``voronoi_2d_binning`` already accepts an ``sn_func(index, signal, noise)``
callback, documented as computing "any quantity the user wishes to equalize
across the bins", so all that is needed is the right callback and the right
target value.

Usage::

    from vorbin.voronoi_2d_binning import voronoi_2d_binning
    from veldist.binning import make_ivar_sn_func, target_ivar

    bin_id, *_ = voronoi_2d_binning(
        x, y,
        signal=np.zeros_like(err),   # unused by this sn_func
        noise=err,                   # per-star velocity errors, km/s
        target_sn=target_ivar(1.0),  # want v_mean to 1 km/s
        sn_func=make_ivar_sn_func(sigma=10.0),
        plot=False,
    )

Choosing ``sigma``: use a representative LOSVD dispersion for the field. The
result is insensitive to it wherever ``sigma`` dominates the errors, which is
exactly where ivar binning and star-count binning agree anyway. It matters in
the outer regions where errors approach the dispersion, which is the regime
this module exists for.
"""

from __future__ import annotations

from pathlib import Path

import contourpy
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree

__all__ = [
    "extract_footprint_path_arrays",
    "linear_power_polygons",
    "load_bin_geometry",
    "make_ivar_sn_func",
    "pack_polygons",
    "power_diagram_polygons",
    "recover_power_diagram",
    "save_bin_geometry",
    "target_ivar",
    "unpack_polygons",
]


def make_ivar_sn_func(sigma):
    """Build a ``vorbin`` ``sn_func`` that equalises information content.

    The returned callback computes ``sum_i 1/(sigma^2 + err_i^2)`` over the
    stars in a bin. Note the ``sigma^2``: a star's velocity constrains the
    LOSVD centroid only up to the intrinsic spread it was drawn from, so the
    relevant variance is that of the *observed* velocity. Using ``1/err_i^2``
    instead would claim unbounded information from perfectly measured stars
    and produce absurdly small bins.

    Parameters
    ----------
    sigma : float
        Representative LOSVD dispersion for the field, km/s. Must be positive.

    Returns
    -------
    callable
        ``f(index, signal, noise) -> float``, matching vorbin's ``sn_func``
        protocol. ``signal`` is accepted and ignored.

    Raises
    ------
    ValueError
        If *sigma* is not positive.
    """
    if not (np.isfinite(sigma) and sigma > 0):
        msg = "sigma must be finite and positive"
        raise ValueError(msg)

    var = float(sigma) ** 2

    def ivar_sn_func(index, signal, noise):  # noqa: ARG001 - vorbin's protocol
        err = np.asarray(noise, dtype=float)[index]
        return float(np.sum(1.0 / (var + err**2)))

    return ivar_sn_func


def target_ivar(precision):
    """Information content needed for a given precision on ``v_mean``.

    The Cramer-Rao bound on the mean velocity is ``1/sqrt(ivar)``, so this is
    just its inverse. The point is that it turns a science requirement
    ("mean velocities good to 1 km/s") into the number handed to vorbin,
    instead of a star count picked by eye.

    This bounds ``v_mean`` only. ``sigma`` and the shape statistics need more
    information, by a factor that depends on the LOSVD shape and is not
    analytic for this model. Use ``calibration.recovery_curve`` and its
    ``threshold`` method to measure it.

    Parameters
    ----------
    precision : float
        Desired 1 sigma uncertainty on ``v_mean``, km/s. Must be positive.

    Returns
    -------
    float

    Raises
    ------
    ValueError
        If *precision* is not positive.
    """
    if not (np.isfinite(precision) and precision > 0):
        msg = "precision must be finite and positive"
        raise ValueError(msg)
    return 1.0 / float(precision) ** 2


def _clip_poly_halfplane(poly: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    """Clip a 2D polygon to the closed half-plane ``a * x + b * y <= c``."""
    n = len(poly)
    if n == 0:
        return poly
    out: list[np.ndarray] = []
    for i in range(n):
        p1 = poly[i]
        p2 = poly[(i + 1) % n]
        d1 = a * p1[0] + b * p1[1] - c
        d2 = a * p2[0] + b * p2[1] - c
        if d1 <= 0.0:
            out.append(p1)
        if (d1 <= 0.0) != (d2 <= 0.0):
            t = d1 / (d1 - d2)
            out.append(p1 + t * (p2 - p1))
    return np.asarray(out, dtype=np.float64) if out else np.empty((0, 2), dtype=np.float64)


def _initial_bounding_polygon(
    centers: np.ndarray,
    bounds: tuple[float, float, float, float] | None,
    r_max: float | None,
) -> np.ndarray:
    """Construct the convex starting polygon before half-plane clipping."""
    if r_max is not None:
        th = np.linspace(0.0, 2.0 * np.pi, 128, endpoint=False)
        return np.column_stack([r_max * np.cos(th), r_max * np.sin(th)])
    if bounds is not None:
        x0, x1, y0, y1 = bounds
    else:
        span = max(float(np.ptp(centers[:, 0])), float(np.ptp(centers[:, 1])), 1.0)
        pad = 0.25 * span
        x0, x1 = float(centers[:, 0].min()) - pad, float(centers[:, 0].max()) + pad
        y0, y1 = float(centers[:, 1].min()) - pad, float(centers[:, 1].max()) + pad
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)


def linear_power_polygons(
    power_a: np.ndarray,
    power_d: np.ndarray,
    *,
    centers: np.ndarray | None = None,
    bounds: tuple[float, float, float, float] | None = None,
    r_max: float | None = None,
    max_neighbors: int = 48,
) -> list[np.ndarray]:
    """Compute exact convex Laguerre-Voronoi (Power Diagram) cell polygons.

    Each cell ``i`` is the intersection of the half-planes
    ``(a_j - a_i) . p <= d_i - d_j`` for all neighboring cells ``j != i``.
    """
    a = np.asarray(power_a, dtype=np.float64)
    d = np.asarray(power_d, dtype=np.float64)
    nb = len(d)
    if nb == 0:
        return []
    if centers is None:
        # Recover representative generator positions from linear scores: a_k = 2 * alpha * c_k
        centers = 0.5 * a
    cen = np.asarray(centers, dtype=np.float64)
    base = _initial_bounding_polygon(cen, bounds, r_max)
    if nb == 1:
        return [base.copy()]

    k_nbr = min(nb, max_neighbors + 1)
    _, nbrs = cKDTree(cen).query(cen, k=k_nbr)
    if k_nbr == 1:
        nbrs = nbrs[:, None]

    polys: list[np.ndarray] = []
    for i in range(nb):
        poly = base.copy()
        ai, di = a[i], d[i]
        for j in nbrs[i]:
            if j == i:
                continue
            da = a[j] - ai
            if da[0] == 0.0 and da[1] == 0.0:
                continue
            poly = _clip_poly_halfplane(poly, float(da[0]), float(da[1]), float(di - d[j]))
            if len(poly) < 3:
                break
        polys.append(poly)
    return polys


def power_diagram_polygons(
    gen_xy: np.ndarray,
    rbin: np.ndarray | None = None,
    *,
    bounds: tuple[float, float, float, float] | None = None,
    r_max: float | None = None,
    max_neighbors: int = 48,
) -> list[np.ndarray]:
    """Compute exact convex polygons for a PowerBin or Voronoi tessellation.

    A Power Diagram cell minimizes ``||p - c_i||^2 - r_i^2``, which reduces
    identically to a standard Euclidean Voronoi diagram when ``rbin`` is None
    or zero.
    """
    xy = np.asarray(gen_xy, dtype=np.float64)
    r = np.zeros(len(xy), dtype=np.float64) if rbin is None else np.asarray(rbin, dtype=np.float64)
    power_a = 2.0 * xy
    power_d = r * r - (xy * xy).sum(axis=1)
    return linear_power_polygons(
        power_a,
        power_d,
        centers=xy,
        bounds=bounds,
        r_max=r_max,
        max_neighbors=max_neighbors,
    )


def extract_footprint_path_arrays(
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    active_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract a matplotlib-compatible compound ``(verts, codes)`` footprint path.

    Traces the exact level-0.5 contour around active pixels (including any
    inner holes or disconnected islands) using ``contourpy`` with
    ``FillType.ChunkCombinedCode``.
    """
    xe = np.asarray(x_edges, dtype=np.float64)
    ye = np.asarray(y_edges, dtype=np.float64)
    mask = np.asarray(active_mask, dtype=bool)
    dx = float(xe[1] - xe[0])
    dy = float(ye[1] - ye[0])
    # Zero-pad by 1 pixel on all sides so boundaries at grid edges close cleanly
    z = np.pad(mask.astype(np.float64), 1, mode="constant", constant_values=0.0).T
    xc = np.concatenate([[xe[0] - 0.5 * dx], 0.5 * (xe[:-1] + xe[1:]), [xe[-1] + 0.5 * dx]])
    yc = np.concatenate([[ye[0] - 0.5 * dy], 0.5 * (ye[:-1] + ye[1:]), [ye[-1] + 0.5 * dy]])
    cg = contourpy.contour_generator(x=xc, y=yc, z=z, fill_type=contourpy.FillType.ChunkCombinedCode)
    verts_list, codes_list = cg.filled(0.5, 1.5)
    if not verts_list or verts_list[0] is None:
        return np.empty((0, 2), dtype=np.float64), np.empty(0, dtype=np.uint8)
    verts = np.vstack([v for v in verts_list if v is not None]).astype(np.float64)
    codes = np.concatenate([c for c in codes_list if c is not None]).astype(np.uint8)
    return verts, codes


def _build_pixel_rivals(pts: np.ndarray, truth: np.ndarray, c0: np.ndarray, k_neighbors: int) -> np.ndarray:
    """For each active pixel, return its true bin in column 0 and nearest rivals in columns 1..K-1."""
    k_nbr = min(len(c0), k_neighbors)
    _, cand = cKDTree(c0).query(pts, k=k_nbr)
    if k_nbr == 1:
        cand = cand[:, None]
    rivals = np.empty((len(pts), k_nbr), dtype=np.int64)
    rivals[:, 0] = truth
    for i in range(len(pts)):
        row = cand[i][cand[i] != truth[i]][: k_nbr - 1]
        rivals[i, 1 : 1 + len(row)] = row
        if len(row) < k_nbr - 1:
            rivals[i, 1 + len(row) :] = truth[i]
    return rivals


def _fit_convex_power_params(
    pts: np.ndarray,
    rivals: np.ndarray,
    c0: np.ndarray,
    r0: np.ndarray,
    maxiter: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit exact linear Power-Diagram parameters via strictly convex logsumexp loss."""
    nb = len(c0)
    s_norm = 5.0 / max(float(np.median(r0 * r0)), 1e-8)
    a0 = s_norm * 2.0 * c0
    d0 = s_norm * (r0 * r0 - (c0 * c0).sum(axis=1))
    p0 = np.concatenate([a0.ravel(), d0])
    lam = 1e-6

    def fg(params: np.ndarray) -> tuple[float, np.ndarray]:
        a = params[: 2 * nb].reshape(nb, 2)
        d = params[2 * nb :]
        sc = np.einsum("ni,nki->nk", pts, a[rivals]) + d[rivals]
        m = sc.max(axis=1, keepdims=True)
        ex = np.exp(sc - m)
        s = ex.sum(axis=1, keepdims=True)
        loss = float(np.mean(m[:, 0] + np.log(s[:, 0]) - sc[:, 0]))
        loss += 0.5 * lam * float(np.sum((a - a0) ** 2) + np.sum((d - d0) ** 2)) / nb
        p = ex / s
        p[:, 0] -= 1.0
        p /= len(pts)
        gd = np.zeros(nb, dtype=np.float64)
        ga0 = np.zeros(nb, dtype=np.float64)
        ga1 = np.zeros(nb, dtype=np.float64)
        np.add.at(gd, rivals, p)
        np.add.at(ga0, rivals, p * pts[:, 0:1])
        np.add.at(ga1, rivals, p * pts[:, 1:2])
        ga = np.column_stack([ga0, ga1]) + lam * (a - a0) / nb
        gd += lam * (d - d0) / nb
        return loss, np.concatenate([ga.ravel(), gd])

    res = minimize(fg, p0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter})
    a1 = res.x[: 2 * nb].reshape(nb, 2)
    d1 = res.x[2 * nb :]
    return a1 / s_norm, d1 / s_norm


def recover_power_diagram(
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    bin_grid: np.ndarray,
    *,
    k_neighbors: int = 24,
    maxiter: int = 100,
    r_max: float | None = None,
) -> dict[str, object]:
    """Recover exact Power-Diagram polygons and footprint from a DYNAMITE pixel bin map.

    Parameters
    ----------
    x_edges, y_edges : 1D ndarray
        Pixel grid edges of shape ``(nx + 1,)`` and ``(ny + 1,)``.
    bin_grid : 2D int ndarray
        Shape ``(nx, ny)`` array of 1-based bin IDs (0 = empty pixel).
    """
    xe = np.asarray(x_edges, dtype=np.float64)
    ye = np.asarray(y_edges, dtype=np.float64)
    b = np.asarray(bin_grid, dtype=np.int64)
    dx, dy = float(xe[1] - xe[0]), float(ye[1] - ye[0])
    xc = 0.5 * (xe[:-1] + xe[1:])
    yc = 0.5 * (ye[:-1] + ye[1:])
    xx, yy = np.meshgrid(xc, yc, indexing="ij")

    nb = int(b.max())
    active = b > 0
    scale = max(float(xe[-1] - xe[0]), float(ye[-1] - ye[0]), 1.0)
    pts_phys = np.column_stack([xx[active], yy[active]])
    pts = pts_phys / scale
    truth = b[active] - 1

    c0 = np.zeros((nb, 2), dtype=np.float64)
    r0 = np.zeros(nb, dtype=np.float64)
    for k in range(nb):
        mk = truth == k
        if np.any(mk):
            c0[k] = pts[mk].mean(axis=0)
            r0[k] = np.sqrt(mk.sum() * (dx / scale) * (dy / scale) / np.pi)

    rivals = _build_pixel_rivals(pts, truth, c0, k_neighbors)
    a_unit, d_unit = _fit_convex_power_params(pts, rivals, c0, r0, maxiter=maxiter)
    # Convert back to physical coordinates: score(p_phys) = (a_unit / scale) . p_phys + d_unit
    power_a = a_unit / scale
    power_d = d_unit
    gen_xy = 0.5 * a_unit * scale
    w_phys = d_unit * (scale * scale) + (gen_xy * gen_xy).sum(axis=1)
    rbin = np.sqrt(np.maximum(w_phys - float(w_phys.min()), 0.0))

    sc = np.einsum("ni,nki->nk", pts_phys, power_a[rivals]) + power_d[rivals]
    accuracy = float(np.mean(sc.argmax(axis=1) == 0))

    pad = max(dx, dy)
    bounds = (float(xe[0] - pad), float(xe[-1] + pad), float(ye[0] - pad), float(ye[-1] + pad))
    polygons = linear_power_polygons(
        power_a,
        power_d,
        centers=c0 * scale,
        bounds=None if r_max is not None else bounds,
        r_max=r_max,
    )
    fp_verts, fp_codes = extract_footprint_path_arrays(xe, ye, active)
    return {
        "polygons": polygons,
        "gen_xy": gen_xy,
        "rbin": rbin,
        "power_a": power_a,
        "power_d": power_d,
        "footprint_verts": fp_verts,
        "footprint_codes": fp_codes,
        "pixel_accuracy": accuracy,
    }


def pack_polygons(polygons: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Pack a list of ``(V_i, 2)`` polygon vertex arrays into flat CSR arrays."""
    counts = np.array([len(p) for p in polygons], dtype=np.int64)
    indptr = np.zeros(len(polygons) + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])
    non_empty = [np.asarray(p, dtype=np.float64).reshape(-1, 2) for p in polygons if len(p) > 0]
    xy = np.vstack(non_empty) if non_empty else np.empty((0, 2), dtype=np.float64)
    return indptr, xy


def unpack_polygons(poly_indptr: np.ndarray, poly_xy: np.ndarray) -> list[np.ndarray]:
    """Unpack flat CSR polygon arrays into a list of ``(V_i, 2)`` float64 arrays."""
    ptr = np.asarray(poly_indptr, dtype=np.int64)
    xy = np.asarray(poly_xy, dtype=np.float64)
    return [xy[ptr[i] : ptr[i + 1]] for i in range(len(ptr) - 1)]


def build_geometry_payload(
    voronoi_bin_metadata: dict,
    solved_indices: list[int],
) -> dict[str, np.ndarray]:
    """Extract clean geometric tessellation arrays aligned to ``solved_indices``.

    Preserves explicit ``bin_polygons``, ``powerbin`` (``xybin``/``rbin``),
    ``bin_gen_xy``/``bin_rbin``, or falls back to exact footprint extraction
    from ``aperture`` + ``pixel_bin_ids`` when provided.
    """
    payload: dict[str, np.ndarray] = {}
    pb = voronoi_bin_metadata.get("powerbin")
    gen_xy = voronoi_bin_metadata.get("bin_gen_xy", None if pb is None else getattr(pb, "xybin", None))
    rbin = voronoi_bin_metadata.get("bin_rbin", None if pb is None else getattr(pb, "rbin", None))
    raw_polys = voronoi_bin_metadata.get("bin_polygons")

    ap = voronoi_bin_metadata.get("aperture")
    pix = voronoi_bin_metadata.get("pixel_bin_ids")
    bounds = None
    if ap is not None and pix is not None:
        nx, ny = int(ap["nx"]), int(ap["ny"])
        xe = np.linspace(float(ap["x_start"]), float(ap["x_start"]) + float(ap["x_size"]), nx + 1)
        ye = np.linspace(float(ap["y_start"]), float(ap["y_start"]) + float(ap["y_size"]), ny + 1)
        pad = max(float(xe[1] - xe[0]), float(ye[1] - ye[0]))
        bounds = (float(xe[0] - pad), float(xe[-1] + pad), float(ye[0] - pad), float(ye[-1] + pad))
        p_arr = np.asarray(pix, dtype=np.int64)
        # pixel_bin_ids in voronoi_bin_metadata is (ny, nx) row-major
        kept_ids = np.asarray(solved_indices, dtype=np.int64) + 1
        active_t = np.isin(p_arr, kept_ids).T
        fp_v, fp_c = extract_footprint_path_arrays(xe, ye, active_t)
        payload["footprint_verts"] = fp_v
        payload["footprint_codes"] = fp_c

    if raw_polys is not None:
        polys = [np.asarray(raw_polys[i], dtype=np.float64) for i in solved_indices]
        payload["poly_indptr"], payload["poly_xy"] = pack_polygons(polys)
    elif gen_xy is not None:
        xy_sel = np.asarray(gen_xy, dtype=np.float64)[solved_indices]
        payload["bin_gen_xy"] = xy_sel
        r_sel = None if rbin is None else np.asarray(rbin, dtype=np.float64)[solved_indices]
        if r_sel is not None:
            payload["bin_rbin"] = r_sel
        polys = power_diagram_polygons(xy_sel, r_sel, bounds=bounds)
        payload["poly_indptr"], payload["poly_xy"] = pack_polygons(polys)
    return payload


def save_bin_geometry(
    path: str | Path,
    polygons: list[np.ndarray],
    *,
    bin_ids: np.ndarray | None = None,
    gen_xy: np.ndarray | None = None,
    rbin: np.ndarray | None = None,
    footprint_verts: np.ndarray | None = None,
    footprint_codes: np.ndarray | None = None,
) -> Path:
    """Save clean geometric tessellation boundaries to a ``.npz`` archive."""
    out = Path(path)
    indptr, xy = pack_polygons(polygons)
    data: dict[str, np.ndarray] = {"poly_indptr": indptr, "poly_xy": xy}
    if bin_ids is not None:
        data["binID_dynamite"] = np.asarray(bin_ids, dtype=np.int64)
    if gen_xy is not None:
        data["bin_gen_xy"] = np.asarray(gen_xy, dtype=np.float64)
    if rbin is not None:
        data["bin_rbin"] = np.asarray(rbin, dtype=np.float64)
    if footprint_verts is not None and footprint_codes is not None:
        data["footprint_verts"] = np.asarray(footprint_verts, dtype=np.float64)
        data["footprint_codes"] = np.asarray(footprint_codes, dtype=np.uint8)
    np.savez(out, **data)
    return out


def load_bin_geometry(path: str | Path) -> dict[str, object]:
    """Load saved geometric bin polygons and optional footprint from a ``.npz`` file."""
    with np.load(path, allow_pickle=False) as z:
        out: dict[str, object] = {"polygons": unpack_polygons(z["poly_indptr"], z["poly_xy"])}
        for key in ("binID_dynamite", "bin_gen_xy", "bin_rbin", "footprint_verts", "footprint_codes"):
            if key in z.files:
                out[key] = np.asarray(z[key])
    return out
