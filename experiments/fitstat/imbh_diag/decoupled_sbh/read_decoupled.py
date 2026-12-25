#!/usr/bin/env python3
"""Test 2 reader: per model kinchi2 (total, per dataset, per radial shell), M(<r), beta(r).

- chi2 decomposition: grid_v3/audit_diag/decompose_grid_v3_chi2.score_one_model (asserts the
  reconstructed kinchi2 matches all_models.ecsv to < 0.05), run on our configs.
- M(<r): sphericalised MGE masses: stars (pack mge.ecsv x ml) + the variant sBH MGE + M_BH.
- beta(r) = 1 - (sig_th^2 + sig_ph^2) / (2 sig_r^2), mass-weighted per radial shell of DYNAMITE's
  intrinsic (r, th, ph) grid, as plotter.anisotropy_single, but streamed orbit by orbit from
  orblib{,box}_qgrid.dat(.bz2) with the solved orbit_weights (the full intmoms array is ~90 GB).
Output: results.json + a printed table. Usage: python read_decoupled.py [--workers 4] [--tags 0,0p5,1,2]
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from astropy.table import Table

HERE = Path(__file__).resolve().parent
W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
sys.path[:0] = [str(HERE), str(W / "dr4std/grid_v3/audit_diag")]
import decompose_grid_v3_chi2 as dec  # noqa: E402
from make_variants import mge_mass_within  # noqa: E402

LBZIP2 = dec.LBZIP2
R_BETA = [2.0, 5.0, 10.0, 20.0, 50.0, 100.0]
R_MASS = [2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 300.0]
GV3_BEST = 10830.1227  # Grid v3 best kinchi2 (orblib_026_006/ml02.45), the base model


def _records(path: Path):
    """Yield raw Fortran sequential records (4-byte markers) from a plain or .bz2 file."""
    if path.suffix == ".bz2":
        proc = subprocess.Popen([LBZIP2, "-dc", "-n", "2", str(path)], stdout=subprocess.PIPE, bufsize=1 << 24)
        f = proc.stdout
    else:
        proc, f = None, open(path, "rb")  # noqa: SIM115
    try:
        while len(h := f.read(4)) == 4:
            n = int.from_bytes(h, "little")
            b = f.read(n)
            assert len(b) == n and int.from_bytes(f.read(4), "little") == n, f"bad record in {path}"
            yield b
    finally:
        f.close()
        if proc is not None:
            proc.wait()


def _accumulate(path: Path, w_even, w_odd, S):
    """S[cell, 0] += w_e d ; S[cell, k] += w d m_k (w = w_odd for v_x,v_y,v_z, else w_even)."""
    it = _records(path)
    norb = int(np.frombuffer(next(it), np.int32)[0])
    sizes = np.frombuffer(next(it), np.int32)  # size_ql, size_qph, size_qth, size_qlr
    edges = [np.frombuffer(next(it), np.float64).copy() for _ in range(3)]  # r, th, ph
    assert sizes[0] == 16, f"{path}: size_ql={sizes[0]} (light-only library, no intrinsic moments)"
    shape = tuple(int(s) for s in sizes[::-1])  # (r, th, ph, 16)
    assert len(w_even) == norb, (path, norb, len(w_even))
    for j in range(norb):
        next(it)
        next(it)
        b = next(it)
        if w_even[j] == 0.0 and w_odd[j] == 0.0:
            continue
        q = np.frombuffer(b, np.float64).reshape(shape)
        d = q[..., 0]
        S[..., 0] += w_even[j] * d
        S[..., 1:4] += (w_even[j] * d)[..., None] * q[..., 1:4]
        S[..., 4:7] += (w_odd[j] * d)[..., None] * q[..., 4:7]
        S[..., 7:13] += (w_even[j] * d)[..., None] * q[..., 7:13]
    return shape, edges


def beta_profile(datfil: Path, w, n_tube, dist_mpc, vscale):
    from dynamite.constants import PARSEC_KM  # noqa: PLC0415

    def pick(stem):
        plain = datfil / f"{stem}_qgrid.dat"
        return plain if plain.is_file() else datfil / f"{stem}_qgrid.dat.bz2"

    S = None
    for stem, we, wo in (("orblib", w[0:2 * n_tube:2] + w[1:2 * n_tube:2], w[0:2 * n_tube:2] - w[1:2 * n_tube:2]),
                         ("orblibbox", w[2 * n_tube:], w[2 * n_tube:])):
        if S is None:  # grid shape from the first file header
            hdr = _records(pick(stem))
            next(hdr)
            sz = np.frombuffer(next(hdr), np.int32)
            hdr.close()
            S = np.zeros((int(sz[3]), int(sz[2]), int(sz[1]), 13))
        _, edges = _accumulate(pick(stem), we, wo, S)
    m = S[..., 0]
    ok = m > 0
    mean = np.where(ok[..., None], S[..., 1:] / np.where(ok, m, 1.0)[..., None], 0.0)
    cf = dist_mpc * 1e6 * np.tan(np.pi / 648000.0) * PARSEC_KM  # as orblib.read_orbit_intrinsic_moments
    x, y, z = (mean[..., i] / cf for i in range(3))
    v1 = mean[..., 3:6] * vscale
    vxx, vyy, vzz, vxy, vyz, vzx = (mean[..., 6 + i] * vscale**2 for i in range(6))
    v2 = np.stack([np.stack([vxx, vxy, vzx], -1), np.stack([vxy, vyy, vyz], -1), np.stack([vzx, vyz, vzz], -1)], -2)
    C = v2 - v1[..., :, None] * v1[..., None, :]
    R = np.hypot(x, y)
    r = np.sqrt(R**2 + z**2)
    Rs, rs = np.where(R > 0, R, 1.0), np.where(r > 0, r, 1.0)
    e_r = np.stack([x / rs, y / rs, z / rs], -1)
    e_th = np.stack([x * z / (Rs * rs), y * z / (Rs * rs), -R / rs], -1)
    e_ph = np.stack([-y / Rs, x / Rs, np.zeros_like(x)], -1)
    sig = [np.einsum("...i,...ij,...j->...", e, C, e) for e in (e_r, e_th, e_ph)]
    good = ok & (R > 0)
    mw = np.where(good, m, 0.0)
    s_r, s_t, s_p = ((mw * s).sum((1, 2)) for s in sig)
    msh = mw.sum((1, 2))
    r_sh = np.where(msh > 0, (mw * r).sum((1, 2)) / np.where(msh > 0, msh, 1.0), np.nan)
    beta = 1.0 - 0.5 * (s_t + s_p) / np.where(s_r > 0, s_r, np.nan)
    fin = np.isfinite(beta) & np.isfinite(r_sh) & (r_sh > 0)
    at = np.interp(np.log(R_BETA), np.log(r_sh[fin]), beta[fin]).tolist()
    return {"r_arcsec": R_BETA, "beta": at, "profile_r": r_sh.tolist(), "profile_beta": beta.tolist(),
            "edges_r_over_cf": (edges[0] / cf).tolist()}


def one(i):
    res = dec.score_one_model((i, False))
    cfg = dec._G["cfg"]
    row = cfg.all_models.table[i]
    mdir = Path(cfg.settings.io_settings["output_directory"]) / "models" / str(row["directory"]).strip()
    w = np.asarray(Table.read(mdir / "orbit_weights.ecsv")["weights"], np.float64)
    o = cfg.settings.orblib_settings
    n_tube = int(o["nE"]) * int(o["nI2"]) * int(o["nI3"])
    vs = float(cfg.all_models.get_model_velocity_scaling_factor(model_id=i))
    res["beta"] = beta_profile(mdir.parent / "datfil", w, n_tube, float(cfg.system.distMPc), vs)
    return res


def masses(cfg, row):
    inp = Path(cfg.settings.io_settings["input_directory"])
    d_pc = float(cfg.system.distMPc) * 1e6
    st = Table.read(inp / "mge.ecsv")
    sb = cfg.system.get_sbh_component().mge_pot.data  # the variant file, used with mscale = rscale = 1
    r = np.array(R_MASS)
    m_st = float(row["ml"]) * mge_mass_within(r, *(np.asarray(st[k], float) for k in ("I", "sigma", "q")), d_pc)
    m_sb = mge_mass_within(r, *(np.asarray(sb[k], float) for k in ("I", "sigma", "q")), d_pc)
    m_bh = float(row["m-bh"])
    return {"r_arcsec": R_MASS, "stars": m_st.tolist(), "sbh": m_sb.tolist(), "bh": m_bh, "total": (m_st + m_sb + m_bh).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tags", default="0,0p5,1,2")
    args = ap.parse_args()
    out = {}
    for tag in args.tags.split(","):
        cpath = HERE / f"config_fin{tag}.yaml"
        dec._init_worker(str(cpath), str(W / "dr4std/grid_v3/audit_diag/libaudit_contract.so"), 2)
        cfg = dec._G["cfg"]
        t = cfg.all_models.table
        rows = [i for i in range(len(t)) if bool(t["all_done"][i])]
        print(f"f_in={tag}: {len(rows)}/{len(t)} models done", flush=True)
        if not rows:
            continue
        with mp.get_context("fork").Pool(min(args.workers, len(rows))) as pool:
            for i, res in zip(rows, pool.map(one, rows), strict=True):
                res["f_in_tag"] = tag
                res["M_enc"] = masses(cfg, t[i])
                out[f"fin{tag}_mbh{int(round(float(t['m-bh'][i])))}"] = res
        (HERE / "results.json").write_text(json.dumps(out, indent=1))
    ref = out.get("fin1_mbh100", {}).get("recon_kinchi2", np.nan)
    print(f"\nreference: f_in=1, M_BH=100 kinchi2={ref:.2f} (Grid v3 base 165 Msun: {GV3_BEST:.2f})")
    shells = [s[0] for s in dec.RADIAL_SHELLS]
    print("key                 kinchi2   d_ref | hst " + " ".join(f"{s:>8s}" for s in shells)
          + " | gaia  muse  rvs | M<5 M<10 M<20 [k] | beta@" + ",".join(f"{r:g}" for r in R_BETA))
    for k, v in sorted(out.items()):
        ds = v["datasets"]
        hs = " ".join(f"{ds['hst_pm']['shells'].get(s, {}).get('chi2_kin', np.nan):8.1f}" for s in shells)
        me = v["M_enc"]["total"]
        print(f"{k:18s} {v['recon_kinchi2']:9.1f} {v['recon_kinchi2'] - ref:+7.1f} | {hs} | "
              f"{ds['gaia_pm']['chi2_kin']:6.1f} {ds['veldist']['chi2_kin']:5.1f} {ds['rvs']['chi2_kin']:4.1f} | "
              f"{me[1] / 1e3:4.1f} {me[2] / 1e3:4.1f} {me[3] / 1e3:4.1f} | " + " ".join(f"{b:+.2f}" for b in v["beta"]["beta"]))
    print("wrote", HERE / "results.json")


if __name__ == "__main__":
    main()
