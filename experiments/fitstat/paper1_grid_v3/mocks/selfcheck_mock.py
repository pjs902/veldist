"""Seconds-long consistency test of the mock draw + builder kernel path on ONE aperture per kind.

For a truth cell distribution p, mock stars (n real-sized) are drawn with the production draw
functions and their kernels built by the REAL builder functions. The statistic is the solver's
per-star term  -2 ln q_s,  q_s = sum_c K_sc p_c  (see eval_dataset_ext_nll_and_grad). Its mean on
the mock must match its mean on a large independent mock of the same errors (z within +-4); a
control with p displaced by 1.5 sigma must fail (|z| > 8), so the test has power.

Run (node, tiny):  python selfcheck_mock.py
"""

from __future__ import annotations

import numpy as np

from make_mock_pack import REAL_PACK, load_builder
from mock_draw import mock_los_velocities, mock_pm_bins, recover_gaussian_1d


def _m2lnq(star: dict[str, np.ndarray], prefix: str, p: np.ndarray) -> np.ndarray:
    ptr, cell, mass = star[f"{prefix}_star_indptr"], star[f"{prefix}_star_cell"], star[f"{prefix}_star_mass"]
    q = np.add.reduceat(mass.astype(np.float64) * p[cell], ptr[:-1])
    return -2.0 * np.log(q + 1e-300)


def _z(mock: np.ndarray, ref: np.ndarray) -> float:
    return float(
        (mock.mean() - ref.mean())
        / np.hypot(mock.std(ddof=1) / np.sqrt(mock.size), ref.std(ddof=1) / np.sqrt(ref.size))
    )


def _ctrl(wrong: np.ndarray, ref: np.ndarray) -> float:
    """Control: displacement of the wrong-model mean from the reference mean in reference standard errors."""
    return float((wrong.mean() - ref.mean()) / (ref.std(ddof=1) / np.sqrt(wrong.size)))


def check_los(bld) -> tuple[float, float]:  # noqa: ANN001
    from astropy.table import Table  # noqa: PLC0415

    tbl = Table.read(REAL_PACK / "veldist_kinematics.ecsv")
    vcent, dv = np.asarray(tbl.meta["vcent"], dtype=float), float(tbl.meta["dv"])
    z = np.load(REAL_PACK / "stars_xeast/veldist_kinematics_stars.npz")
    ap, ptr, cell, mass = z["LOS_star_aperture"], z["LOS_star_indptr"], z["LOS_star_cell"], z["LOS_star_mass"]
    a = int(np.bincount(ap).argmax())
    idx = np.flatnonzero(ap == a)
    p = np.zeros(len(vcent))
    err = np.empty(idx.size)
    for j, i in enumerate(idx):
        c, m = cell[ptr[i] : ptr[i + 1]], mass[ptr[i] : ptr[i + 1]]
        p[c] += m
        err[j] = recover_gaussian_1d(c, m, vcent, dv)[1]
    p /= p.sum()  # truth proxy: the aperture's summed real kernels (smooth, real width)
    h = p[None, :]
    rng = np.random.default_rng(7)

    def stat(n: int, model: np.ndarray) -> np.ndarray:
        e = np.resize(err, n)
        v = mock_los_velocities(np.zeros(n, dtype=int), e, h, vcent, dv, rng)
        s, *_ = bld._build_exact_1d_csr(np.zeros(n, dtype=int), v, e, vcent, dv, 1)  # noqa: SLF001
        return _m2lnq(s, "LOS", model)

    mock, ref = stat(idx.size, p), stat(20000, p)
    sd = np.sqrt(np.sum(p * (np.arange(p.size) - np.sum(p * np.arange(p.size))) ** 2))
    shifted = np.roll(p, round(1.5 * sd))  # control: model displaced by 1.5 sigma_cells
    return _z(mock, ref), _ctrl(stat(idx.size, shifted), ref)


def check_pm(bld) -> tuple[float, float]:  # noqa: ANN001
    z = np.load(REAL_PACK / "hst_veldist_pm_2dhist.npz")
    k = int(z["PM_2dhist"].shape[1])
    width = 2.0 * float(z["vxrange"])
    ap, ptr, cell, mass = z["PM_star_aperture"], z["PM_star_indptr"], z["PM_star_cell"], z["PM_star_mass"]
    a = int(np.bincount(ap).argmax())
    idx = np.flatnonzero(ap == a)
    p = np.zeros(k * k)
    for i in idx:
        p[cell[ptr[i] : ptr[i + 1]]] += mass[ptr[i] : ptr[i + 1]]
    p /= p.sum()
    rng = np.random.default_rng(11)

    def stars(n: int) -> list[dict[str, np.ndarray]]:
        s = rng.uniform(3.0, 9.0, (n, 2))
        rho = rng.uniform(-0.4, 0.4, n)  # exercises both the factorised and the correlated builder branches
        cov = np.zeros((n, 2, 2))
        cov[:, 0, 0], cov[:, 1, 1] = s[:, 0] ** 2, s[:, 1] ** 2
        cov[:, 0, 1] = cov[:, 1, 0] = rho * s[:, 0] * s[:, 1]
        return [{"pm1": np.zeros(n), "pm2": np.zeros(n), "cov": cov}]

    def stat(n: int, model: np.ndarray) -> np.ndarray:
        bins = mock_pm_bins(stars(n), p[None, :], width, k, flip_vx=True, rng=rng)
        d = bld._build_exact_2d_csr(bins, width, k, flip_vx=True)  # noqa: SLF001
        return _m2lnq(d, "PM", model)

    mock, ref = stat(idx.size, p), stat(4000, p)
    sd = np.sqrt(np.sum(p.reshape(k, k).sum(1) * (np.arange(k) - np.sum(p.reshape(k, k).sum(1) * np.arange(k))) ** 2))
    shifted = np.roll(p.reshape(k, k), round(1.5 * sd), axis=0).ravel()
    return _z(mock, ref), _ctrl(stat(idx.size, shifted), ref)


if __name__ == "__main__":
    b = load_builder()
    for name, fn in (("LOS", check_los), ("PM", check_pm)):
        ok_z, ctrl_z = fn(b)
        print(f"{name}: z(consistent)={ok_z:+.2f}  z(shifted control)={ctrl_z:+.1f}")
        assert abs(ok_z) < 4.0, f"{name} mock not consistent with its truth"
        assert abs(ctrl_z) > 8.0, f"{name} control has no power"
    print("SELFCHECK OK")
