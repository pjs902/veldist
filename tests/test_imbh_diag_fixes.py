"""Fast pure-NumPy regression tests for Bug Hunter 2 & 4 fixes under experiments/fitstat/imbh_diag/."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.table import Table
from scipy.integrate import quad
from scipy.special import erf

ROOT = Path(__file__).resolve().parents[1]
DIAG_DIR = ROOT / "experiments/fitstat/imbh_diag"
T4_DIR = DIAG_DIR / "t4_injection"
T3_DIR = DIAG_DIR / "t3_pack_nomember"
DIAG_PATHS = (T4_DIR, T3_DIR, DIAG_DIR / "core_tail", DIAG_DIR / "equipartition", DIAG_DIR / "hybrid")


def _load_module(name: str, path: Path):
    for d in DIAG_PATHS:
        s = str(d)
        if s not in sys.path:
            sys.path.insert(0, s)
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_pot(
    infil: Path,
    stars: list[tuple[float, float, float, float]],
    remnants: list[tuple[float, float, float, float]],
    *,
    dist_mpc: float = 0.005494,
    theta: float = 34.27,
    phi: float = 45.0,
    psi: float = 90.0,
    ml: float = 2.3789,
    bh: float = 30000.0,
) -> Path:
    infil.mkdir(parents=True, exist_ok=True)
    rows = stars + remnants
    lines = [str(len(rows))]
    lines.extend(f"{i:10.2f} {s:10.5f} {q:10.5f} {t:10.2f}" for i, s, q, t in rows)
    lines.extend(
        [
            f"{dist_mpc}",
            f"{theta:06.9f} {phi:06.9f} {psi:06.9f}",
            f"{ml}",
            f"{bh}",
            "0.01",
        ]
    )
    (infil / "parameters_pot.in").write_text("\n".join(lines) + "\n")
    return infil


def test_potfile_read_pot_9_gaussians_theta_and_n_stars(tmp_path: Path) -> None:
    potfile = _load_module("potfile_test", T4_DIR / "potfile.py")
    stars_9 = [(1000.0 / (k + 1), 10.0 * (2**k), 0.87 if k < 8 else 0.99, 0.0) for k in range(9)]
    remnants_4 = [(500.0, 5.0 * (k + 1), 0.99999, 0.0) for k in range(4)]
    infil = _write_pot(tmp_path / "infil", stars_9, remnants_4, theta=36.5, ml=2.3456, bh=25000.0)

    pot = potfile.read_pot(infil)
    assert len(pot.stars) == 9
    assert len(pot.remnants) == 4
    assert pot.theta == pytest.approx(36.5)
    assert pot.ml == pytest.approx(2.3456)
    assert pot.bh == pytest.approx(25000.0)

    pot_explicit = potfile.read_pot(infil, n_stars=7)
    assert len(pot_explicit.stars) == 7
    assert len(pot_explicit.remnants) == 6

    with pytest.raises(ValueError, match="out of range"):
        potfile.read_pot(infil, n_stars=99)

    bh, rem, st = potfile.profile(infil)
    assert bh == pytest.approx(25000.0)
    assert rem.shape == potfile.R.shape
    assert st.shape == potfile.R.shape


def test_potfile_inside_spherical_parity_and_empty() -> None:
    potfile = _load_module("potfile_sph_test", T4_DIR / "potfile.py")
    g_sph = np.array([[500.0, 20.0, 0.99999, 0.0], [120.0, 85.0, 1.0, 0.0]])
    pot = potfile.Pot(stars=g_sph, remnants=np.empty((0, 4)), ml=2.4, bh=0.0, pc=0.0266, theta=34.3)
    radii = np.array([1.0, 10.0, 25.0, 100.0, 500.0])

    got = potfile.inside(g_sph, pot, radii)
    u = radii[:, None] / g_sph[:, 1]
    want = (potfile.masses(g_sph, pot) * (erf(u / np.sqrt(2.0)) - np.sqrt(2.0 / np.pi) * u * np.exp(-0.5 * u**2))).sum(1)
    assert np.allclose(got, want, rtol=1e-13, atol=0.0)
    assert np.all(potfile.inside(pot.remnants, pot, radii) == 0.0)


def test_potfile_inside_oblate_vs_exact_quad_and_3d_mc() -> None:
    potfile = _load_module("potfile_oblate_test", T4_DIR / "potfile.py")
    rng = np.random.default_rng(42)

    for theta_deg, q_obs, sigma in [(34.27, 0.864, 130.0), (60.0, 0.72, 45.0), (90.0, 0.55, 25.0)]:
        g = np.array([[2500.0, sigma, q_obs, 0.0]])
        pot = potfile.Pot(stars=g, remnants=np.empty((0, 4)), ml=2.3, bh=0.0, pc=0.0266, theta=theta_deg)
        m_tot = float(potfile.masses(g, pot)[0])
        th = np.radians(theta_deg)
        q_intr = float(np.sqrt((q_obs**2 - np.cos(th) ** 2) / np.sin(th) ** 2))

        radii = np.array([0.2 * sigma, 0.5 * sigma, sigma, 2.0 * sigma, 5.0 * sigma])
        got = potfile.inside(g, pot, radii)

        # 1. Exact 1D numerical quadrature reference
        for r_val, g_val in zip(radii, got, strict=True):
            def integrand(mu: float, r_v: float = float(r_val), q_i: float = q_intr, sig: float = sigma) -> float:
                alpha = np.sqrt(1.0 + (1.0 / q_i**2 - 1.0) * mu**2)
                u = (r_v / sig) * alpha
                fsph = erf(u / np.sqrt(2.0)) - np.sqrt(2.0 / np.pi) * u * np.exp(-0.5 * u**2)
                return float(fsph / (q_i * alpha**3))

            ref_frac, _ = quad(integrand, 0.0, 1.0, epsabs=1e-12, epsrel=1e-12)
            assert g_val == pytest.approx(m_tot * ref_frac, rel=1e-10)

        # 2. Direct 3D spherical Monte Carlo check (N = 400_000 draws from 3D oblate Gaussian)
        n_mc = 400_000
        xyz = rng.standard_normal((n_mc, 3))
        xyz[:, 0] *= sigma
        xyz[:, 1] *= sigma
        xyz[:, 2] *= q_intr * sigma
        r_mc = np.linalg.norm(xyz, axis=1)
        for r_val, g_val in zip(radii, got, strict=True):
            p_mc = float(np.mean(r_mc < r_val))
            se = np.sqrt(max(p_mc * (1.0 - p_mc), 1e-12) / n_mc)
            assert abs(g_val / m_tot - p_mc) < 4.0 * se + 1e-4

        # 3. Verify spherical approximation would have underestimated by >= 10% at r = sigma
        u1 = 1.0
        sph_frac = float(erf(u1 / np.sqrt(2.0)) - np.sqrt(2.0 / np.pi) * u1 * np.exp(-0.5 * u1**2))
        assert got[2] / m_tot > sph_frac * 1.10


def test_decomp_pm_moments_rotation_algebra() -> None:
    decomp = _load_module("decomp_test1_rot", T3_DIR / "decomp_test1.py")
    # Build a synthetic 2D Gaussian histogram with distinct sigma_maj=20, sigma_min=10, cov=30
    k0, k1 = 31, 25  # deliberately non-square
    vxr, vyr = 80.0, 80.0
    ex = np.linspace(-vxr, vxr, k0 + 1)
    ey = np.linspace(-vyr, vyr, k1 + 1)
    cx = 0.5 * (ex[:-1] + ex[1:])
    cy = 0.5 * (ey[:-1] + ey[1:])
    xx, yy = np.meshgrid(cx, cy, indexing="ij")
    cov_true = np.array([[400.0, 40.0], [40.0, 100.0]])
    inv_cov = np.linalg.inv(cov_true)
    quad_form = inv_cov[0, 0] * xx**2 + 2 * inv_cov[0, 1] * xx * yy + inv_cov[1, 1] * yy**2
    h_base = np.exp(-0.5 * quad_form)
    h_base /= h_base.sum()

    # Measure discrete histogram moments directly
    px, py = h_base.sum(axis=1), h_base.sum(axis=0)
    vx2 = float((px * cx**2).sum())
    vy2 = float((py * cy**2).sum())
    cxy = float((h_base * (cx[:, None] * cy[None, :])).sum())

    pa = np.radians(decomp.PA_KIN_DEG)
    # Place 3 apertures in separate tension shells:
    #   shell <60 (r=30): along kinematic major axis (PA = PA_KIN_DEG)
    #   shell 60-120 (r=90): along kinematic minor axis (PA = PA_KIN_DEG - 90)
    #   shell 120-240 (r=180): at 45 deg CCW from kinematic major axis
    th_maj = np.radians(90.0 - decomp.PA_KIN_DEG)
    angles = [th_maj, th_maj + np.pi / 2.0, th_maj + np.pi / 4.0]
    radii = [30.0, 90.0, 180.0]
    xbin = np.array([r * np.cos(a) for r, a in zip(radii, angles, strict=True)])
    ybin = np.array([r * np.sin(a) for r, a in zip(radii, angles, strict=True)])
    # Cross-check major axis sky vector matches (sin(PA), cos(PA))
    assert np.isclose(xbin[0], 30.0 * np.sin(pa)) and np.isclose(ybin[0], 30.0 * np.cos(pa))

    h3d = np.broadcast_to(h_base[None, :, :], (3, k0, k1)).copy()
    mom = decomp._pm_moments_by_shell(h3d, xbin, ybin, np.ones(3), vxr, vyr)

    # Major/minor must NEVER be rotated again
    for sh in ("<60", "60-120", "120-240"):
        assert mom[sh]["smaj"] == pytest.approx(np.sqrt(vx2), abs=1e-3)
        assert mom[sh]["smin"] == pytest.approx(np.sqrt(vy2), abs=1e-3)
        assert mom[sh]["sR"] ** 2 + mom[sh]["sT"] ** 2 == pytest.approx(vx2 + vy2, abs=1e-2)

    # Along major axis: radial = major, tangential = minor
    assert mom["<60"]["sR"] == pytest.approx(np.sqrt(vx2), abs=1e-3)
    assert mom["<60"]["sT"] == pytest.approx(np.sqrt(vy2), abs=1e-3)
    # Along minor axis: radial = minor, tangential = major
    assert mom["60-120"]["sR"] == pytest.approx(np.sqrt(vy2), abs=1e-3)
    assert mom["60-120"]["sT"] == pytest.approx(np.sqrt(vx2), abs=1e-3)
    # At 45 deg from major axis: var_R = 0.5*(vx2 + vy2) + cxy, var_T = 0.5*(vx2 + vy2) - cxy
    assert mom["120-240"]["sR"] == pytest.approx(np.sqrt(0.5 * (vx2 + vy2) + cxy), abs=1e-3)
    assert mom["120-240"]["sT"] == pytest.approx(np.sqrt(0.5 * (vx2 + vy2) - cxy), abs=1e-3)


def test_decomp_find_star_npz_priority(tmp_path: Path) -> None:
    decomp = _load_module("decomp_test1_find", T3_DIR / "decomp_test1.py")
    pack_dir = tmp_path / "variant/pack"
    work_dir = tmp_path / "work"
    pack_dir.mkdir(parents=True)
    (work_dir / "muse_xeast").mkdir(parents=True)
    fallback = work_dir / "muse_xeast/veldist_kinematics_stars.npz"
    fallback.write_bytes(b"fallback")
    assert decomp._find_star_npz(pack_dir, work_dir, "muse_xeast", "veldist_kinematics_stars.npz") == fallback

    parent_file = pack_dir.parent / "veldist_kinematics_stars.npz"
    parent_file.write_bytes(b"parent")
    assert decomp._find_star_npz(pack_dir, work_dir, "muse_xeast", "veldist_kinematics_stars.npz") == parent_file

    pack_file = pack_dir / "veldist_kinematics_stars.npz"
    pack_file.write_bytes(b"pack")
    assert decomp._find_star_npz(pack_dir, work_dir, "muse_xeast", "veldist_kinematics_stars.npz") == pack_file


def test_eta_groups_fit_d_concave_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "equip_scan", SimpleNamespace(ETA_SD=0.05))
    eta_groups = _load_module("eta_groups_test", T4_DIR / "eta_groups.py")
    t_obj = object.__new__(eta_groups.Terms)

    # Case 1: clean convex quadratic with minimum at d = -0.025 (including prior)
    # core_q(d) + (d / ETA_SD)^2 = 100 * (d + 0.025)^2 + 10
    t_obj.core_q = lambda _h, d: 100.0 * (d + 0.025) ** 2 + 10.0 - (d / eta_groups.ETA_SD) ** 2
    d_best, q_best = t_obj.fit_d(None)
    assert d_best == pytest.approx(-0.025, abs=1e-12)
    assert q_best == pytest.approx(10.0, abs=1e-12)

    # Case 2: concave monotone curve (a - 2b + c < 0) with minimum at left boundary d = -0.15
    t_obj.core_q = lambda _h, d: -50.0 * (d + 0.15) ** 2 + 200.0 * (d + 0.15) - (d / eta_groups.ETA_SD) ** 2
    d_best2, q_best2 = t_obj.fit_d(None)
    assert d_best2 == pytest.approx(-0.15, abs=1e-12)
    assert q_best2 == pytest.approx(0.0, abs=1e-12)


def test_resolve_linked_helpers(tmp_path: Path) -> None:
    rl = _load_module("resolve_linked_test", T4_DIR / "resolve_linked.py")

    # Exact row lookup handles shared orblib_000_000/ and non-000 iteration dirs
    tbl = Table({"directory": ["orblib_000_000/ml02.30/", "orblib_000_000/ml02.40/", "orblib_001_000/ml02.50/"]})
    assert rl._select_lib_row(tbl, "0", "a5_lib99", real=True, any_lib=False) == 0
    assert rl._select_lib_row(tbl, "1", "a5_lib99", real=True, any_lib=False) == 1
    assert rl._select_lib_row(tbl, "2", "a5_lib99", real=True, any_lib=False) == 2
    assert rl._select_lib_row(tbl, "orblib_001_000/ml02.50/", "a5_lib99", real=True, any_lib=False) == 2

    # Input hash sensitivity
    pot = tmp_path / "parameters_pot.in"
    term = tmp_path / "eta_terms_real_0.npz"
    pot.write_text("pot_v1")
    term.write_bytes(b"terms_v1")
    oset = {"nE": 33, "nI2": 23, "nI3": 20, "random_seed": 4243}
    h1 = rl._compute_input_hash("fullreal", pot, oset, [term])
    assert h1 == rl._compute_input_hash("fullreal", pot, oset, [term])
    assert h1 != rl._compute_input_hash("hstreal", pot, oset, [term])
    assert h1 != rl._compute_input_hash("fullreal", pot, {**oset, "random_seed": 9999}, [term])
    pot.write_text("pot_v2")
    assert h1 != rl._compute_input_hash("fullreal", pot, oset, [term])

    # hst_q re-raises non-kinchi2 AssertionErrors
    decomp = _load_module("decomp_test1", T3_DIR / "decomp_test1.py")
    sys.modules["decomp_test1"] = decomp
    fake_r = SimpleNamespace(decompose=lambda _cfg, _i: (_ for _ in ()).throw(AssertionError("unexpected shape mismatch")))
    with pytest.raises(AssertionError, match="unexpected shape mismatch"):
        rl.hst_q(fake_r, tmp_path / "config.yaml", np.zeros((1, 1, 1)), np.zeros((1, 1)), np.zeros((1, 1)))


def test_resolve_t3_lock_certified_and_symlink_exclusion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rt3 = _load_module("resolve_t3_test", T3_DIR / "resolve_t3.py")
    assert rt3._is_certified({"certified": True}) is True
    assert rt3._is_certified({"certified": False}) is False
    assert rt3._is_certified({"admm_converged": False}) is False
    assert rt3._is_certified({}) is True

    # Lock prevents concurrent acquisition and cleans up after exit
    run_dir = tmp_path / "resolve/v/mod0"
    with rt3._run_lock(run_dir), pytest.raises(RuntimeError, match="Concurrent run lock"), rt3._run_lock(run_dir):
        pass
    # Re-acquiring after exit succeeds
    with rt3._run_lock(run_dir):
        pass

    # link_library excludes orblib_input.sha256
    g3_out = tmp_path / "g3_out"
    orb_src = g3_out / "models/orblib_000_000"
    (orb_src / "datfil").mkdir(parents=True)
    (orb_src / "infil").mkdir()
    (orb_src / "ml02.40").mkdir()
    (orb_src / "orblib_input.sha256").write_text("stale_root_hash")
    (orb_src / "datfil/orblib_input.sha256").write_text("stale_datfil_hash")
    (orb_src / "datfil/orblib_pm_hist.dat.bz2").write_bytes(b"data")
    (g3_out / "mass_aper.ecsv").write_text("x\n1\n")
    monkeypatch.setattr(rt3, "G3_OUT", g3_out)

    out = rt3.link_library({"directory": "orblib_000_000/ml02.40/"}, tmp_path / "run_link")
    mod = out / "models/orblib_000_000"
    assert (mod / "datfil/orblib_pm_hist.dat.bz2").is_symlink()
    assert not (mod / "datfil/orblib_input.sha256").exists()
    assert not (mod / "orblib_input.sha256").exists()


def test_score_start_grid_and_mock_refit_overwrite_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "equip_scan", SimpleNamespace(ETA_SD=0.05))
    eta_groups = _load_module("eta_groups", T4_DIR / "eta_groups.py")
    monkeypatch.setitem(sys.modules, "eta_groups", eta_groups)
    score = _load_module("score", T4_DIR / "score.py")
    monkeypatch.setitem(sys.modules, "score", score)
    mock_refit = _load_module("mock_refit_test", T4_DIR / "mock_refit.py")
    radial_trend = _load_module("radial_trend_test", T4_DIR / "radial_trend.py")

    # score._start_grid reads config.yaml
    lib_dir = tmp_path / "a5_lib99/part0"
    lib_dir.mkdir(parents=True)
    (lib_dir / "config.yaml").write_text("orblib_settings:\n  nE: 33\n  nI2: 23\n  nI3: 20\n  random_seed: 4243\n")
    monkeypatch.setattr(score.t4, "HERE", tmp_path)
    assert score._start_grid("a5_lib99:0@fullreal") == (33, 23, 20, 4243)
    assert score._start_grid("missing_lib:0") is None

    # mock_refit.draw refuses overwrite unless forced
    monkeypatch.setattr(mock_refit.E, "OUT", tmp_path)
    (tmp_path / "mock_n99.npz").write_bytes(b"existing")
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        mock_refit.draw("n99")

    # radial_trend.by_likelihood asserts concave curvature a < 0
    monkeypatch.setattr(radial_trend, "log_density", lambda v, cov, f, h, e: np.full((len(v), 1), float(f[0]) ** 2))
    with pytest.raises(AssertionError, match="concave"):
        radial_trend.by_likelihood(
            np.zeros((2, 2)),
            np.tile(np.eye(2), (2, 1, 1)),
            np.ones(2),
            np.zeros(2, dtype=int),
            np.ones((1, 23, 23)) / 529.0,
            np.linspace(-80, 80, 24),
        )


def test_veldist_fitstat_imports_without_numpyro() -> None:
    import subprocess

    code = (
        "import sys; sys.modules['numpyro'] = None; sys.modules['jax'] = None; "
        "import veldist.fitstat as F; assert hasattr(F, 'pack_terms')"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
