"""Tests for exact Power-Diagram / Voronoi polygon preservation in veldist.binning."""

from __future__ import annotations

import types

import numpy as np
import pytest

from veldist.binning import (
    build_geometry_payload,
    extract_footprint_path_arrays,
    load_bin_geometry,
    pack_polygons,
    power_diagram_polygons,
    recover_power_diagram,
    save_bin_geometry,
    unpack_polygons,
)


def _poly_area(poly: np.ndarray) -> float:
    if len(poly) < 3:
        return 0.0
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def test_power_diagram_tiles_box_exact() -> None:
    """Both Voronoi (rbin=None) and weighted Power Diagrams tile a box with zero gaps/overlaps."""
    rng = np.random.default_rng(42)
    xy = rng.uniform(-8.0, 8.0, size=(24, 2))
    bounds = (-10.0, 10.0, -10.0, 10.0)
    box_area = 400.0

    vor_polys = power_diagram_polygons(xy, bounds=bounds)
    assert len(vor_polys) == len(xy)
    assert sum(_poly_area(p) for p in vor_polys) == pytest.approx(box_area, rel=1e-9)

    rbin = rng.uniform(0.5, 2.5, size=len(xy))
    pow_polys = power_diagram_polygons(xy, rbin=rbin, bounds=bounds)
    assert sum(_poly_area(p) for p in pow_polys) == pytest.approx(box_area, rel=1e-9)
    # Largest weight must strictly enlarge its cell compared to unweighted Voronoi
    imax = int(np.argmax(rbin))
    assert _poly_area(pow_polys[imax]) > _poly_area(vor_polys[imax])


def test_recover_power_diagram_from_grid_annulus() -> None:
    """Convex recovery reproduces a synthetic Power Diagram on an annular grid to >99.5%."""
    rng = np.random.default_rng(7)
    xe = np.linspace(-10.0, 10.0, 41)
    ye = np.linspace(-10.0, 10.0, 41)
    xc = 0.5 * (xe[:-1] + xe[1:])
    yc = 0.5 * (ye[:-1] + ye[1:])
    xx, yy = np.meshgrid(xc, yc, indexing="ij")
    rr = np.hypot(xx, yy)
    active = (rr >= 3.0) & (rr <= 9.5)

    # Generate 18 sites in the annulus with varying weights
    th = np.linspace(0.0, 2.0 * np.pi, 18, endpoint=False)
    rad = 6.2 + rng.uniform(-1.5, 1.5, size=18)
    gen = np.column_stack([rad * np.cos(th), rad * np.sin(th)])
    rbin = rng.uniform(1.0, 2.5, size=18)

    pts = np.column_stack([xx[active], yy[active]])
    d2 = ((pts[:, None, :] - gen[None, :, :]) ** 2).sum(-1) - rbin[None, :] ** 2
    grid = np.zeros_like(xx, dtype=np.int64)
    grid[active] = d2.argmin(axis=1) + 1

    rec = recover_power_diagram(xe, ye, grid, maxiter=80)
    assert rec["pixel_accuracy"] > 0.995
    assert len(rec["polygons"]) == 18
    assert len(rec["footprint_verts"]) > 20
    assert len(rec["footprint_codes"]) == len(rec["footprint_verts"])


def test_pack_save_load_roundtrip(tmp_path) -> None:
    """CSR packing and .npz save/load roundtrip with allow_pickle=False."""
    xy = np.array([[-2.0, -2.0], [2.0, -2.0], [0.0, 2.5]])
    rbin = np.array([1.0, 1.5, 0.8])
    polys = power_diagram_polygons(xy, rbin=rbin, bounds=(-5.0, 5.0, -5.0, 5.0))
    ptr, flat = pack_polygons(polys)
    unpacked = unpack_polygons(ptr, flat)
    for p0, p1 in zip(polys, unpacked, strict=True):
        np.testing.assert_allclose(p0, p1)

    xe = np.linspace(-5.0, 5.0, 11)
    ye = np.linspace(-5.0, 5.0, 11)
    fp_v, fp_c = extract_footprint_path_arrays(xe, ye, np.ones((10, 10), dtype=bool))
    out = save_bin_geometry(
        tmp_path / "geom.npz",
        polys,
        bin_ids=np.array([1, 2, 3]),
        gen_xy=xy,
        rbin=rbin,
        footprint_verts=fp_v,
        footprint_codes=fp_c,
    )
    loaded = load_bin_geometry(out)
    assert len(loaded["polygons"]) == 3
    np.testing.assert_allclose(loaded["bin_gen_xy"], xy)
    np.testing.assert_allclose(loaded["bin_rbin"], rbin)
    np.testing.assert_allclose(loaded["footprint_verts"], fp_v)


def test_build_geometry_payload_filters_solved_indices() -> None:
    """PowerBin metadata is filtered to solved_indices cleanly."""
    pb = types.SimpleNamespace(
        xybin=np.array([[0.0, 0.0], [3.0, 0.0], [0.0, 3.0], [3.0, 3.0]]),
        rbin=np.array([1.0, 1.2, 1.1, 0.9]),
    )
    meta = {
        "powerbin": pb,
        "aperture": {"x_start": -2.0, "y_start": -2.0, "x_size": 7.0, "y_size": 7.0, "nx": 7, "ny": 7},
        "pixel_bin_ids": np.ones((7, 7), dtype=int),
    }
    payload = build_geometry_payload(meta, solved_indices=[0, 2, 3])
    assert payload["bin_gen_xy"].shape == (3, 2)
    assert payload["bin_rbin"].shape == (3,)
    polys = unpack_polygons(payload["poly_indptr"], payload["poly_xy"])
    assert len(polys) == 3
