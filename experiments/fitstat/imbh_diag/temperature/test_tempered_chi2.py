"""Small checks for tempered_chi2 (uv run pytest experiments/fitstat/imbh_diag/temperature -q)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tempered_chi2 as tc  # noqa: E402


def test_tau_one_is_plain_chi2() -> None:
    chi = {"hst_pm": {"<10": 3.0, "10-30": 5.0}, "gaia_pm": {">300": 2.0}}
    assert tc.tempered_m2lnl(chi, {}) == 10.0
    assert tc.tempered_m2lnl(chi, {"hst_pm": {"10-30": 5.0}}) == 6.0


def test_delta_scales_by_tau() -> None:
    a, b = {"hst_pm": {"30-100": 120.0}}, {"hst_pm": {"30-100": 20.0}}
    assert tc.tempered_delta(a, b, {"hst_pm": {"30-100": 4.0}}) == 25.0


def test_calibrate_on_production_inputs() -> None:
    import json

    ex = json.loads((tc.HERE / "shells_extract.json").read_text())
    cal = tc.calibrate(ex, json.loads((tc.AUDIT / "audit_summary.json").read_text()))
    taus = [t for shs in cal["tau"].values() for t in shs.values()]
    assert all(t >= 1.0 for t in taus)
    assert len(cal["models"]) >= 19
    no_twin = cal["tau_variants"]["no_twin"]
    assert all(cal["tau"][ds][sh] >= no_twin[ds][sh] for ds in cal["tau"] for sh in cal["tau"][ds])
