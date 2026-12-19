"""Unit tests verifying the 4 Round-2 review fixes in grid_v3_driver.py & run_grid_v3_pocomc.py."""

from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import logsumexp

GRID_V3_DIR = Path(__file__).resolve().parents[1] / "experiments/fitstat/node_workspace/dr4std/grid_v3"
DYNAMITE_ANALYSIS_DIR = Path("/Users/pesmith/research/dynamite_analysis")
FAST_STARS_PATH = (
    Path(__file__).resolve().parents[1] / "experiments/fitstat/node_workspace/dr4std/inference/fast_stars_goold26.ecsv"
)

if str(GRID_V3_DIR) not in sys.path:
    sys.path.insert(0, str(GRID_V3_DIR))

import run_grid_v3_pocomc as rvp  # noqa: E402


class _FakeAdapter:
    """Minimal ParAdapter stand-in for fast local unit tests."""

    def __init__(
        self,
        names: list[str],
        lo: list[float],
        hi: list[float],
        *,
        qobs: float = 0.88,
        log_mask: list[bool] | None = None,
    ) -> None:
        self.names = list(names)
        self.lo = np.asarray(lo, dtype=np.float64)
        self.hi = np.asarray(hi, dtype=np.float64)
        self.dim = len(names)
        self.qobs = float(qobs)
        self.log_mask = np.asarray(log_mask if log_mask is not None else [False] * self.dim, dtype=bool)
        self.qpu_idx = {n.split("-")[0]: j for j, n in enumerate(self.names) if n.split("-")[0] in ("q", "p", "u")}

    def unit_to_raw(self, u: np.ndarray) -> np.ndarray:
        return self.lo + u * (self.hi - self.lo)

    def raw_to_phys(self, raw: np.ndarray) -> np.ndarray:
        return np.where(self.log_mask, 10.0**raw, raw)

    def to_gp_features(self, X_u: np.ndarray) -> np.ndarray:
        return np.atleast_2d(np.asarray(X_u, dtype=np.float64))

    def feasible_mask(self, X_u: np.ndarray) -> np.ndarray:
        return np.all((X_u >= 0.0) & (X_u <= 1.0), axis=1)


# ---------------------------------------------------------------------------
# Fix 1: torch.set_num_interop_threads(1) crash, __main__ re-import, & top_idx[-200:]
# ---------------------------------------------------------------------------


def test_import_run_grid_v3_pocomc_does_not_import_driver_or_pocomc() -> None:
    """Importing build_escape_fn from run_grid_v3_pocomc must not re-import grid_v3_driver."""
    code = (
        f"import sys; sys.path.insert(0, {str(GRID_V3_DIR)!r}); "
        "from run_grid_v3_pocomc import build_escape_fn; "
        "assert 'grid_v3_driver' not in sys.modules; "
        "assert 'pocomc' not in sys.modules; "
        "assert 'dynamite' not in sys.modules"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stdout + res.stderr


def test_grid_v3_driver_import_after_interop_threads_set() -> None:
    """Importing grid_v3_driver & run_grid_v3_pocomc after torch.set_num_interop_threads(1) must not crash."""
    pytest.importorskip("torch")
    pytest.importorskip("botorch")
    code = f"""
import sys
sys.path.insert(0, {str(GRID_V3_DIR)!r})
import numpy  # noqa: F401
import scipy.stats  # noqa: F401
import torch

# First call sets interop threads; launching a parallel op locks interop threads
torch.set_num_interop_threads(1)
_ = (torch.randn(64, 64) @ torch.randn(64, 64)).sum().item()

# Confirm raw second call really DOES raise RuntimeError in this PyTorch build
raised = False
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    raised = True
assert raised, "Expected raw second set_num_interop_threads(1) to raise RuntimeError"

# Importing grid_v3_driver and run_grid_v3_pocomc after interop threads are locked must succeed
import grid_v3_driver
from run_grid_v3_pocomc import build_escape_fn
assert callable(build_escape_fn)
assert hasattr(grid_v3_driver, "select_joint_escape_batch")
"""
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stdout + res.stderr


def test_grid_v3_driver_main_guard_avoids_double_module_load() -> None:
    """Running grid_v3_driver.py as __main__ registers sys.modules['grid_v3_driver'] to avoid re-load."""
    pytest.importorskip("torch")
    pytest.importorskip("botorch")
    code = f"""
import importlib.util, sys
sys.path.insert(0, {str(GRID_V3_DIR)!r})
import numpy  # noqa: F401
import scipy.stats  # noqa: F401

spec = importlib.util.spec_from_file_location("__main__", {str(GRID_V3_DIR / "grid_v3_driver.py")!r})
mod = importlib.util.module_from_spec(spec)
sys.modules["__main__"] = mod
src = open({str(GRID_V3_DIR / "grid_v3_driver.py")!r}).read()
body, tail = src.split('if __name__ == "__main__":')
exec(compile(body, {str(GRID_V3_DIR / "grid_v3_driver.py")!r}, "exec"), mod.__dict__)
assert 'sys.modules.setdefault("grid_v3_driver", sys.modules[__name__])' in tail
sys.modules.setdefault("grid_v3_driver", sys.modules["__main__"])
import grid_v3_driver
assert grid_v3_driver is mod
from run_grid_v3_pocomc import build_escape_fn
assert callable(build_escape_fn)
"""
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stdout + res.stderr


def test_select_joint_escape_batch_logs_highest_200_sd(monkeypatch: pytest.MonkeyPatch) -> None:
    """select_joint_escape_batch must return median sd_g of top_idx[-200:], not top_idx[:200]."""
    pytest.importorskip("torch")
    pytest.importorskip("botorch")
    import grid_v3_driver as g3d

    adapter = _FakeAdapter(["x0", "x1"], [0.0, 0.0], [1.0, 1.0])
    rng = np.random.default_rng(7)
    n_cand = 600
    cand = rng.uniform(0.0, 1.0, size=(n_cand, 2))
    # First 200 candidates have high log_joint (mu_dy=0) AND large sd_g=100;
    # remaining 400 have terrible log_joint (mu_dy=500) AND tiny sd_g=1.
    mu_g_pool = np.concatenate([np.zeros(200), np.full(400, 500.0)])
    sd_g_pool = np.concatenate([np.full(200, 100.0), np.full(400, 1.0)])

    class _StubGP:
        sigma_mc = 5.0

        def inv(self, g: np.ndarray) -> np.ndarray:
            return g

        def predict_g(self, X_f: np.ndarray, *, full_cov: bool = False) -> tuple[np.ndarray, np.ndarray]:
            if not full_cov:
                return mu_g_pool, sd_g_pool
            # Match rows back to pool to return diagonal variance
            n = len(X_f)
            return np.zeros(n), np.eye(n) * 100.0

    monkeypatch.setattr(rvp, "build_escape_fn", lambda *a, **kw: lambda theta: np.zeros(len(theta)))
    monkeypatch.setattr(g3d, "build_candidate_pool", lambda *a, **kw: cand)

    chosen, sd_med = g3d.select_joint_escape_batch(
        _StubGP(),  # type: ignore[arg-type]
        adapter,  # type: ignore[arg-type]
        config=None,
        X_tr=cand[:10],
        y_tr=np.arange(10, dtype=float),
        batch_size=4,
        kappa_escape=6.0,
        seed=123,
    )
    assert chosen.shape == (4, 2)
    assert sd_med == pytest.approx(100.0)


# ---------------------------------------------------------------------------
# Fix 2: _epistemic_marginalise unbiased with-replacement resampling & full-rank cov_g
# ---------------------------------------------------------------------------


def test_epistemic_marginalise_unbiased_under_skewed_weights() -> None:
    """With-replacement resampling + w0 weighting eliminates replace=False bias when GP uncertainty is zero."""
    rng = np.random.default_rng(1234)
    n_samples = 1000
    # Narrow weighted core (sigma=0.05) embedded in wide low-weight cloud (sigma=0.4)
    x = rng.normal(0.5, 0.25, size=(n_samples, 1))
    x = np.clip(x, 0.0, 1.0)
    log_w = -0.5 * ((x[:, 0] - 0.5) / 0.05) ** 2
    log_w -= logsumexp(log_w)
    w = np.exp(log_w)

    adapter = _FakeAdapter(["x0"], [0.0], [1.0])
    queried_shapes: list[int] = []
    has_duplicates: list[bool] = []

    class _ZeroVarGP:
        def inv(self, g: np.ndarray) -> np.ndarray:
            return g

        def predict_g(self, X_f: np.ndarray, *, full_cov: bool = False) -> tuple[np.ndarray, np.ndarray]:
            assert full_cov
            queried_shapes.append(len(X_f))
            # Check strict deduplication of rows passed into GP covariance
            has_duplicates.append(len(np.unique(X_f, axis=0)) != len(X_f))
            mu = np.zeros(len(X_f), dtype=np.float64)
            cov = np.zeros((len(X_f), len(X_f)), dtype=np.float64)
            return mu, cov

    # Zero-noise GP + zero floor: patch _sample_mvn_eigh? No, use tiny cov=0 -> floor=1e-8 -> sd=1e-4 << kappa=10
    s_mean = rvp._weighted_quantiles(x[:, 0], w)
    hw_mean = 0.5 * (s_mean[2] - s_mean[0])

    hws = []
    for seed in range(20):
        res = rvp._epistemic_marginalise(
            _ZeroVarGP(),  # type: ignore[arg-type]
            adapter,  # type: ignore[arg-type]
            x,
            w,
            kappa=10.0,
            n_gp_draws=32,
            rng=np.random.default_rng(seed),
            max_sub=1024,
        )
        assert not has_duplicates[-1], "Duplicate points were passed to gp.predict_g(full_cov=True)"
        assert res["n_unique"] == queried_shapes[-1]
        assert res["n_unique"] < res["n_sub"]
        assert np.sum(res["w0"]) == pytest.approx(1.0)
        assert np.sum(res["w_marg"]) == pytest.approx(1.0)
        assert res["logz_epistemic_sd"] < 1e-4
        s_marg = rvp._weighted_quantiles(res["sub_theta"][:, 0], res["w_marg"])
        hws.append(0.5 * (s_marg[2] - s_marg[0]))

    # Under the buggy replace=False code, hw_marg was ~0.25 (~5x hw_mean)!
    # With replace=True + w0 weighting, mean hw_marg must match hw_mean within 3%.
    assert abs(float(np.mean(hws)) - hw_mean) / hw_mean < 0.03


def test_epistemic_marginalise_matches_expanded_multiplicity_exactly() -> None:
    """Deduplicated w0 weighting must equal brute-force expanded-multiplicity GP importance weights."""
    samples = np.linspace(0.1, 0.9, 50)[:, None]
    w = np.exp(-0.5 * ((samples[:, 0] - 0.5) / 0.1) ** 2)
    w /= w.sum()
    adapter = _FakeAdapter(["x0"], [0.0], [1.0])
    kappa = 4.0

    # Deterministic GP with smooth RBF covariance (strictly PD on unique points)
    class _SmoothGP:
        def inv(self, g: np.ndarray) -> np.ndarray:
            return g

        def predict_g(self, X_f: np.ndarray, *, full_cov: bool = False) -> tuple[np.ndarray, np.ndarray]:
            assert full_cov
            diff = X_f[:, 0:1] - X_f[:, 0:1].T
            cov = 16.0 * np.exp(-0.5 * (diff / 0.25) ** 2) + 1e-6 * np.eye(len(X_f))
            mu = 2.0 * (X_f[:, 0] - 0.5) ** 2
            return mu, cov

    # Draw indices with exact same RNG seed to compare deduplicated vs expanded calculation
    seed = 777
    res = rvp._epistemic_marginalise(
        _SmoothGP(),  # type: ignore[arg-type]
        adapter,  # type: ignore[arg-type]
        samples,
        w,
        kappa=kappa,
        n_gp_draws=16,
        rng=np.random.default_rng(seed),
        max_sub=200,
    )

    # Reconstruct exact same draws manually and expand each unique point by its integer multiplicity
    rng_ref = np.random.default_rng(seed)
    idx_sub = rng_ref.choice(len(samples), size=200, replace=True, p=w)
    uniq_idx, counts = np.unique(idx_sub, return_counts=True)
    gp = _SmoothGP()
    mu_g, cov_g = gp.predict_g(samples[uniq_idx], full_cov=True)
    g_draws = rvp._sample_mvn_eigh(mu_g, cov_g, 16, rng_ref)
    # Expand draws across all 200 duplicated draws with uniform 1/200 weight
    g_exp = np.repeat(g_draws, counts, axis=1)
    mu_exp = np.repeat(mu_g, counts)
    log_r_exp = -0.5 * (g_exp - mu_exp[None, :]) / kappa
    dlogz_exp = logsumexp(log_r_exp, axis=1) - np.log(200.0)

    np.testing.assert_allclose(res["dlogz_draws"], dlogz_exp, rtol=1e-12, atol=1e-12)
    assert res["logz_epistemic_sd"] == pytest.approx(float(np.std(dlogz_exp, ddof=1)), rel=1e-12)


def test_epistemic_marginalise_deduplicates_identical_particle_rows() -> None:
    """Duplicate coordinate rows at distinct indices (e.g. rejected pocoMC steps) must be merged."""
    # Indices 0, 1, 2 share the exact same theta coordinate [0.5]
    samples = np.array([[0.5], [0.5], [0.5], [0.2], [0.8]], dtype=np.float64)
    w = np.array([0.2, 0.2, 0.2, 0.2, 0.2], dtype=np.float64)
    adapter = _FakeAdapter(["x0"], [0.0], [1.0])
    seen_X: list[np.ndarray] = []

    class _CheckUniqueGP:
        def inv(self, g: np.ndarray) -> np.ndarray:
            return g

        def predict_g(self, X_f: np.ndarray, *, full_cov: bool = False) -> tuple[np.ndarray, np.ndarray]:
            assert full_cov
            seen_X.append(X_f.copy())
            assert len(np.unique(X_f, axis=0)) == len(X_f), "Duplicate coordinate rows passed to GP!"
            return np.zeros(len(X_f)), np.eye(len(X_f)) * 1e-6

    res = rvp._epistemic_marginalise(
        _CheckUniqueGP(),  # type: ignore[arg-type]
        adapter,  # type: ignore[arg-type]
        samples,
        w,
        kappa=5.0,
        n_gp_draws=16,
        rng=np.random.default_rng(123),
        max_sub=500,
    )
    assert res["n_unique"] == 3
    assert len(seen_X[-1]) == 3
    # Combined weight on [0.5] should be close to 0.6 (= 0.2 + 0.2 + 0.2)
    idx_mid = int(np.argmin(np.abs(res["sub_theta"][:, 0] - 0.5)))
    assert abs(float(res["w0"][idx_mid]) - 0.6) < 0.08


def test_epistemic_width_frac_paired_eliminates_resampling_false_failures() -> None:
    """Paired epi_frac (vs w0 on the same subsample) must be ~0% for a zero-variance GP."""
    rng = np.random.default_rng(42)
    samples = rng.normal(0.5, 0.1, size=(4096, 1))
    w = np.ones(len(samples), dtype=np.float64) / len(samples)
    adapter = _FakeAdapter(["x0"], [0.0], [1.0])

    class _ZeroGP:
        def inv(self, g: np.ndarray) -> np.ndarray:
            return g

        def predict_g(self, X_f: np.ndarray, *, full_cov: bool = False) -> tuple[np.ndarray, np.ndarray]:
            return np.zeros(len(X_f)), np.zeros((len(X_f), len(X_f)))

    efs = []
    for seed in range(30):
        res = rvp._epistemic_marginalise(
            _ZeroGP(),  # type: ignore[arg-type]
            adapter,  # type: ignore[arg-type]
            samples,
            w,
            kappa=10.0,
            n_gp_draws=32,
            rng=np.random.default_rng(seed),
            max_sub=1024,
        )
        efs.append(rvp._epistemic_width_frac(res["sub_theta"][:, 0], res["w0"], res["w_marg"]))
    # Previously unpaired epi_frac failed the <10% gate ~46% of the time on a zero-variance GP!
    assert float(np.max(efs)) < 1e-2


def test_epistemic_marginalise_edge_cases() -> None:
    """Verify empty/invalid inputs, single positive-weight sample, and n_gp_draws=1."""
    adapter = _FakeAdapter(["x0"], [0.0], [1.0])

    class _UnitGP:
        def inv(self, g: np.ndarray) -> np.ndarray:
            return g

        def predict_g(self, X_f: np.ndarray, *, full_cov: bool = False) -> tuple[np.ndarray, np.ndarray]:
            return np.zeros(len(X_f)), np.eye(len(X_f))

    with pytest.raises(ValueError, match="non-empty"):
        rvp._epistemic_marginalise(
            _UnitGP(),  # type: ignore[arg-type]
            adapter,  # type: ignore[arg-type]
            np.empty((0, 1)),
            np.empty(0),
            kappa=5.0,
            n_gp_draws=4,
            rng=np.random.default_rng(0),
        )

    for bad_w in (np.array([-0.1, 1.1]), np.array([np.nan, 1.0]), np.array([0.0, 0.0])):
        with pytest.raises(ValueError, match="weights"):
            rvp._epistemic_marginalise(
                _UnitGP(),  # type: ignore[arg-type]
                adapter,  # type: ignore[arg-type]
                np.array([[0.2], [0.8]]),
                bad_w,
                kappa=5.0,
                n_gp_draws=4,
                rng=np.random.default_rng(0),
            )

    with pytest.raises(ValueError, match="kappa"):
        rvp._epistemic_marginalise(
            _UnitGP(),  # type: ignore[arg-type]
            adapter,  # type: ignore[arg-type]
            np.array([[0.2], [0.8]]),
            np.array([0.5, 0.5]),
            kappa=0.0,
            n_gp_draws=4,
            rng=np.random.default_rng(0),
        )

    # Single positive-weight particle + n_gp_draws=1
    samples = np.array([[0.2], [0.5], [0.8]])
    w = np.array([0.0, 1.0, 0.0])
    res = rvp._epistemic_marginalise(
        _UnitGP(),  # type: ignore[arg-type]
        adapter,  # type: ignore[arg-type]
        samples,
        w,
        kappa=5.0,
        n_gp_draws=1,
        rng=np.random.default_rng(0),
        max_sub=32,
    )
    assert res["n_unique"] == 1
    assert res["w0"].tolist() == [1.0]
    assert res["w_marg"].tolist() == [1.0]
    assert res["logz_epistemic_sd"] == 0.0


# ---------------------------------------------------------------------------
# Fix 3: build_escape_fn passes imbh_offset without mutating stars["r_arcsec"]
# ---------------------------------------------------------------------------


def test_build_escape_fn_passes_imbh_offset_without_mutating_r_arcsec(monkeypatch: pytest.MonkeyPatch) -> None:
    """--bh-offset-arcsec must pass imbh_offset to EscapeFeasibility and leave stars['r_arcsec'] untouched."""
    pytest.importorskip("torch")
    if not DYNAMITE_ANALYSIS_DIR.is_dir() or not FAST_STARS_PATH.is_file():
        pytest.skip("Local dynamite_analysis or fast_stars_goold26.ecsv not available")

    if str(DYNAMITE_ANALYSIS_DIR) not in sys.path:
        sys.path.insert(0, str(DYNAMITE_ANALYSIS_DIR))

    # Stub dynamite & active_gp_inference_v2 so we can test EscapeFeasibility.__init__ directly
    import types

    from astropy.table import Table

    orig_tbl = Table.read(str(FAST_STARS_PATH))
    orig_r = np.asarray(orig_tbl["r_arcsec"], dtype=float)
    orig_dx = np.asarray(orig_tbl["dx_arcsec"], dtype=float)
    orig_dy = np.asarray(orig_tbl["dy_arcsec"], dtype=float)

    # Provide lightweight stub dynamite module only if not installed
    if "dynamite" not in sys.modules:
        dyn_mod = types.ModuleType("dynamite")
        dyn_mod.constants = SimpleNamespace(ARC_KM=lambda d: 1.0, GRAV_CONST_KM=1.0)
        dyn_mod.physical_system = SimpleNamespace()
        monkeypatch.setitem(sys.modules, "dynamite", dyn_mod)

    ef_mod = importlib.import_module("dynamite_analysis.escape_feasibility")
    captured: list[object] = []
    real_ef_cls = ef_mod.EscapeFeasibility

    class _SpyEF(real_ef_cls):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            captured.append(self)

        def setup(self, config) -> None:  # noqa: ARG002
            return

    monkeypatch.setattr(ef_mod, "EscapeFeasibility", _SpyEF)

    ag2_stub = types.ModuleType("active_gp_inference_v2")

    class _StubWrapper:
        def __init__(self, ef, config, r_t_arcsec: float) -> None:
            self.ef = ef
            self.r_t_arcsec = r_t_arcsec

        def log_p_torch(self, phys_dict):
            import torch

            ref = next(iter(phys_dict.values()))
            return torch.zeros_like(ref)

    ag2_stub._TidalEscapeWrapper = _StubWrapper
    monkeypatch.setitem(sys.modules, "active_gp_inference_v2", ag2_stub)

    tbl = Table({"all_done": [True], "m-bh": [20000.0]})
    param = SimpleNamespace(name="m-bh", par_value=20000.0)
    cfg = SimpleNamespace(
        system=SimpleNamespace(distMPc=0.005494),
        all_models=SimpleNamespace(table=tbl),
        parspace=[param],
    )
    adapter = _FakeAdapter(["m-bh"], [2.0], [5.0], log_mask=[True])

    # Nonzero BH offset (Goold+26 minimum-mass center)
    import torch

    prev_threads = torch.get_num_threads()
    dx_off, dy_off = -0.372, 0.408
    fn_shifted = rvp.build_escape_fn(
        cfg, adapter, FAST_STARS_PATH, r_t_arcsec=2904.0, bh_offset_arcsec=(dx_off, dy_off)
    )
    assert torch.get_num_threads() == prev_threads
    ef_shifted = captured[-1]
    assert ef_shifted.imbh_offset == (dx_off, dy_off)
    # Stellar/sBH/seg radii MUST stay at unshifted AvdM10 center!
    np.testing.assert_allclose(ef_shifted.r, orig_r, rtol=0.0, atol=1e-15)
    # Only Plummer IMBH radii r_bh are shifted!
    expected_r_bh = np.hypot(orig_dx - dx_off, orig_dy - dy_off)
    np.testing.assert_allclose(ef_shifted.r_bh, expected_r_bh, rtol=1e-14, atol=1e-14)
    assert not np.allclose(ef_shifted.r, ef_shifted.r_bh)
    # 1D and 2D batch inputs both work cleanly
    assert fn_shifted(np.array([4.0])).shape == (1,)
    assert fn_shifted(np.array([[3.5], [4.5]])).shape == (2,)

    # Zero BH offset -> imbh_offset=None and r_bh == r
    rvp.build_escape_fn(cfg, adapter, FAST_STARS_PATH, r_t_arcsec=2904.0, bh_offset_arcsec=(0.0, 0.0))
    ef_zero = captured[-1]
    assert ef_zero.imbh_offset is None
    np.testing.assert_allclose(ef_zero.r, orig_r, rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(ef_zero.r_bh, orig_r, rtol=0.0, atol=1e-15)


def test_escape_feasibility_log_p_torch_offset_moves_only_imbh(monkeypatch: pytest.MonkeyPatch) -> None:
    """With imbh_offset set, M_BH=0 log_p_torch is bit-identical to unshifted while M_BH>0 changes."""
    torch = pytest.importorskip("torch")
    if not DYNAMITE_ANALYSIS_DIR.is_dir() or not FAST_STARS_PATH.is_file():
        pytest.skip("Local dynamite_analysis or fast_stars_goold26.ecsv not available")
    if str(DYNAMITE_ANALYSIS_DIR) not in sys.path:
        sys.path.insert(0, str(DYNAMITE_ANALYSIS_DIR))

    import types

    if "dynamite" not in sys.modules:
        dyn_mod = types.ModuleType("dynamite")
        dyn_mod.constants = SimpleNamespace(ARC_KM=lambda d: 1.0, GRAV_CONST_KM=1.0)
        dyn_mod.physical_system = SimpleNamespace()
        monkeypatch.setitem(sys.modules, "dynamite", dyn_mod)

    ef_mod = importlib.import_module("dynamite_analysis.escape_feasibility")
    from dynamite_analysis.escape import load_fast_stars

    stars = dict(load_fast_stars(str(FAST_STARS_PATH)))
    ef0 = ef_mod.EscapeFeasibility(fast_stars=stars, imbh_offset=None)
    ef1 = ef_mod.EscapeFeasibility(fast_stars=stars, imbh_offset=(-0.372, 0.408))

    # Populate minimal surrogate attributes mirroring EscapeFeasibility.setup
    to_km = 8.219e11  # ~5.494 kpc in km/arcsec
    for ef in (ef0, ef1):
        ef._fixed = {"ml": 2.5, "m-bh": 0.0}
        ef._const = np.zeros_like(ef.r)
        ef._stars_poly = None
        # Stellar potential (~65 km/s escape speed like omega Cen stars) depends ONLY on unshifted ef.r!
        ef._stars_const = 850.0 / (1.0 + 0.05 * ef.r)
        ef._plummer = [("m-bh", 0.001 * to_km)]
        ef._sbh = []
        ef._G = 1.3271244e11
        ef._r_km = ef.r * to_km
        ef._rbh_km = ef.r_bh * to_km

    # At M_BH = 0: stellar potential is untouched -> bit-identical log P
    p0_zero = ef0.log_p_torch({"m-bh": torch.tensor([0.0], dtype=torch.double)}).item()
    p1_zero = ef1.log_p_torch({"m-bh": torch.tensor([0.0], dtype=torch.double)}).item()
    assert p1_zero == pytest.approx(p0_zero, rel=0.0, abs=1e-14)

    # At M_BH = 15,000 M_sun: Plummer term uses r_bh -> log P changes substantially!
    p0_bh = ef0.log_p_torch({"m-bh": torch.tensor([15_000.0], dtype=torch.double)}).item()
    p1_bh = ef1.log_p_torch({"m-bh": torch.tensor([15_000.0], dtype=torch.double)}).item()
    assert abs(p1_bh - p0_bh) > 1.0


# ---------------------------------------------------------------------------
# Fix 4: _isotropic_angle_weights central-diff Jacobian accuracy & no 99.5% cap
# ---------------------------------------------------------------------------


def _exact_iso_jacobian_ref(q: float, p: float, u: float, qobs: float, h: float = 1e-8) -> float:
    """High-precision reference |det d(-cos theta, phi, psi) / d(q, p, u)|."""

    def f(qq: float, pp: float, uu: float) -> np.ndarray:
        th, ph, ps = rvp._pqu_to_angles_rad(np.array([qq]), np.array([pp]), np.array([uu]), qobs)
        return np.array([-np.cos(th[0]), ph[0], ps[0]])

    cols = [
        (f(q + h, p, u) - f(q - h, p, u)) / (2.0 * h),
        (f(q, p + h, u) - f(q, p - h, u)) / (2.0 * h),
        (f(q, p, u + h) - f(q, p, u - h)) / (2.0 * h),
    ]
    return float(abs(np.linalg.det(np.column_stack(cols))))


def test_isotropic_angle_weights_central_diff_accuracy_near_u1() -> None:
    """At p=0.9985, u=1-1e-6, Jacobian must match high-precision reference to <1e-6 (not 2.00x off)."""
    qobs = 0.88
    adapter = _FakeAdapter(["q-stars", "p-stars", "u-stars"], [0.2, 0.9, 0.95], [0.75, 0.999, 0.9999], qobs=qobs)
    pts = np.array(
        [
            [0.5, 0.9985, 1.0 - 1e-6],
            [0.5, 0.9985, 0.9992],
            [0.5, 0.95, 0.97],
        ],
        dtype=np.float64,
    )
    base_w = np.ones(len(pts), dtype=np.float64) / len(pts)
    w_iso = rvp._isotropic_angle_weights(adapter, pts, base_w)  # type: ignore[arg-type]
    assert w_iso is not None
    assert float(np.sum(w_iso)) == pytest.approx(1.0)

    refs = np.array([_exact_iso_jacobian_ref(*row, qobs, h=1e-9) for row in pts])
    expected = refs / np.sum(refs)
    rel_err = np.abs(w_iso - expected) / expected
    assert float(np.max(rel_err)) < 1e-6, f"Expected <1e-6 error at u=1-1e-6, got {rel_err}"


def test_isotropic_angle_weights_prolate_and_oblate_limits_no_cancellation() -> None:
    """Exact analytic Jacobian avoids finite-difference blowup at q->p and clipping error at p->1."""
    qobs = 0.88
    adapter = _FakeAdapter(["q-stars", "p-stars", "u-stars"], [0.2, 0.2, 0.2], [0.999, 0.9999999, 1.0], qobs=qobs)
    # Include prolate q = p - 1e-6 (where eps=1e-7 central diff exploded by 152,651x!),
    # ultra-oblate p = 0.9999999 (where central diff had 32% error), and normal interior anchor.
    pts = np.array(
        [
            [0.5, 0.95, 0.97],
            [0.7, 0.7 + 1e-6, 0.7 / qobs + 5e-7],
            [0.5, 0.9999999, 0.99999995],
            [0.5, 0.9985, 1.0 - 1e-8],
        ],
        dtype=np.float64,
    )
    w_iso = rvp._isotropic_angle_weights(adapter, pts, np.ones(len(pts)) / len(pts))  # type: ignore[arg-type]
    assert w_iso is not None
    # Verify against high-precision tiny-h central differences on each point
    refs = np.array(
        [
            _exact_iso_jacobian_ref(0.5, 0.95, 0.97, qobs, h=1e-8),
            _exact_iso_jacobian_ref(0.7, 0.7 + 1e-6, 0.7 / qobs + 5e-7, qobs, h=1e-10),
            _exact_iso_jacobian_ref(0.5, 0.9999999, 0.99999995, qobs, h=1e-11),
            _exact_iso_jacobian_ref(0.5, 0.9985, 1.0 - 1e-8, qobs, h=1e-11),
        ]
    )
    expected = refs / np.sum(refs)
    rel_err = np.abs(w_iso - expected) / expected
    assert float(np.max(rel_err)) < 1e-3, f"Prolate/oblate limit mismatch: {rel_err}"

    # Infeasible point (q >= p or u > 1) receives strictly zero weight without crashing
    pts_infeas = np.array([[0.5, 0.95, 0.97], [0.8, 0.7, 0.9], [0.5, 0.95, 1.05]], dtype=np.float64)
    w_inf = rvp._isotropic_angle_weights(adapter, pts_infeas, np.ones(3) / 3.0)  # type: ignore[arg-type]
    assert w_inf is not None
    assert w_inf.tolist() == pytest.approx([1.0, 0.0, 0.0])


def test_isotropic_angle_weights_no_99p5_percentile_cap() -> None:
    """High-p oblate tail points (>99.5th pct) must NOT be clipped by a posterior-dependent cap."""
    qobs = 0.88
    adapter = _FakeAdapter(["q-stars", "p-stars", "u-stars"], [0.2, 0.9, 0.95], [0.75, 0.999, 0.9999], qobs=qobs)
    low_pt = np.array([0.5, 0.92, 0.96])
    high_pt = np.array([0.5, 0.9985, 0.9992])
    # 998 moderate-p points + 2 oblate high-p points (top 0.2% -> previously clipped by 99.5th pct cap!)
    samples = np.vstack([np.tile(low_pt, (998, 1)), np.tile(high_pt, (2, 1))])
    base_w = np.ones(len(samples), dtype=np.float64) / len(samples)

    w_iso = rvp._isotropic_angle_weights(adapter, samples, base_w)  # type: ignore[arg-type]
    assert w_iso is not None
    actual_ratio = float(w_iso[-1] / w_iso[0])
    ref_ratio = _exact_iso_jacobian_ref(*high_pt, qobs) / _exact_iso_jacobian_ref(*low_pt, qobs)
    assert ref_ratio > 20.0
    assert actual_ratio == pytest.approx(ref_ratio, rel=1e-4)


def test_isotropic_angle_weights_boundary_and_edge_cases() -> None:
    """Boundary clamping (u=p, u=1, u=p/qobs), low qobs, ultra-narrow strip, and empty inputs."""
    # Low qobs = 0.35 tests 2*eps/qobs padding so q±eps and p±eps stay strictly feasible
    for qobs in (0.88, 0.35):
        adapter = _FakeAdapter(["q-stars", "p-stars", "u-stars"], [0.1, 0.2, 0.3], [0.9, 0.9999, 1.0], qobs=qobs)
        q_v, p_v = 0.25, 0.30 if qobs < 0.5 else 0.95
        u_min = max(p_v, q_v / qobs)
        u_max = min(p_v / qobs, 1.0)
        pts = np.array(
            [
                [q_v, p_v, u_min],
                [q_v, p_v, u_max],
                [q_v, p_v, 0.5 * (u_min + u_max)],
            ],
            dtype=np.float64,
        )
        w_iso = rvp._isotropic_angle_weights(adapter, pts, np.ones(3) / 3.0)  # type: ignore[arg-type]
        assert w_iso is not None
        assert np.all(np.isfinite(w_iso))
        assert np.all(w_iso > 0.0)
        assert float(np.sum(w_iso)) == pytest.approx(1.0)

    # Empty samples & missing qpu & zero base_w -> None
    adapter = _FakeAdapter(["q-stars", "p-stars", "u-stars"], [0.2, 0.9, 0.95], [0.75, 0.999, 0.9999], qobs=0.88)
    assert rvp._isotropic_angle_weights(adapter, np.empty((0, 3)), np.empty(0)) is None  # type: ignore[arg-type]
    assert rvp._isotropic_angle_weights(adapter, np.array([[0.5, 0.95, 0.97]]), np.array([0.0])) is None  # type: ignore[arg-type]
    no_qpu = _FakeAdapter(["m-bh"], [2.0], [5.0])
    assert rvp._isotropic_angle_weights(no_qpu, np.array([[3.0]]), np.array([1.0])) is None  # type: ignore[arg-type]
