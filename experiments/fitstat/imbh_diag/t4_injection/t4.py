#!/usr/bin/env python3
"""IMBH diagnosis Test 4: injection-recovery through the full Paper 1 pipeline (veldist -> DYNAMITE re-solve).

Stages (run_t4.sh drives them; nothing in grid_v3, pack_v2_gg_floor or t3_pack_nomember is written):
  truth  NAME           model cell masses h[ap, cell] per dataset of a solved Grid v3 model, captured inside the
                        Grid v3 audit contractor (decomp_test1.score_one_model, which asserts its kinchi2 equals the
                        grid table to < 0.05). h is the un-convolved model LOSVD/PM histogram on the data grid, in the
                        pack (x-East) frame. Check: chi2 of h vs the real pack, recomputed here, vs the grid kinchi2.
  draw   NAME SEED      mock stars: every production-selection HST star (same position, same 2x2 error covariance)
                        gets a true PM drawn from its aperture's h (cell ~ h, uniform within the cell) plus its own
                        Gaussian error; same for every production MUSE star (1D). Gaia PM and RVS are NOT mocked
                        (copied from the real pack).
  hst    NAME SEED k n  veldist gg_core fits of HST shard k of n (production settings via build_t3_pack.fit_bins)
  muse   NAME SEED      veldist fits of all MUSE bins (production builder build_muse_los_pack.main, velocities swapped)
  pack   NAME SEED      assemble HST (production writer + checks) + mock MUSE + real Gaia/RVS -> mocks/<v>/pack
  resolve V k n         weight re-solve of the 20 Test 3 models (top 10 IMBH + top 10 no-IMBH, includes both truths)
                        on mock pack V, part k of n, then the per-dataset/shell decomposition (resolve_t3 machinery)
  read                  compare_t4.py
Variant name V = <NAME>_s<SEED>, NAME in {imbh, null}.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
HERE = W / "dr4std/imbh_diag/t4_injection"
T3 = W / "dr4std/imbh_diag/t3_pack_nomember"
PROD_PACK = W / "dr4std/pack_v2_gg_floor"
MUSE_CSV = W / "dr4std/inv/rvs/muse_all.csv"
TRUTH = {"imbh": 311, "null": 318}  # Grid v3 rows: orblib_025_011 (M_BH 3.86e4), orblib_026_006 (M_BH 165)
K_HST = 23
for p in (str(T3), str(W / "dr4std/pack_v2_scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)


def vdir(name: str, seed: int) -> Path:
    return HERE / "mocks" / f"{name}_s{seed}"


# ---------------------------------------------------------------- truth
def truth(name: str) -> dict:
    import resolve_t3 as R3

    R3.HERE = HERE  # link_original writes its symlink tree under HERE/resolve/orig, not under t3
    import decomp_test1 as D

    cfg = R3.link_original(TRUTH[name])
    captured: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    suite = D.exact_star_nll_suite

    def spy(mm, h_norm, m_ratio):  # called once per dataset with the normalised un-zeroed model histogram
        kname = next(k for k, v in D._G["star_meta"].items() if v is mm)
        captured[kname] = (np.array(h_norm, dtype=np.float64), np.array(m_ratio, dtype=np.float64))
        return suite(mm, h_norm, m_ratio)

    D.exact_star_nll_suite = spy
    D._G.clear()
    D._init_worker(str(cfg), str(R3.SO), 2)
    dec = D.score_one_model((0, False))
    # independent check: chi2 of the captured h (x mass ratio) against the observed pack values DYNAMITE reads
    check = {"grid_kinchi2": dec["table_kinchi2"], "contractor_kinchi2": dec["recon_kinchi2"], "datasets": {}}
    tot = 0.0
    for si, kins in enumerate(D._G["stars"].kinematic_data):
        h, mr = captured[kins.name]
        obs, err = (np.asarray(a, dtype=np.float64) for a in D._G["obs_values"][si])
        mod = h * mr[:, None]
        c = float(np.sum(np.divide(mod - obs, err, out=np.zeros_like(mod), where=err != 0) ** 2))
        tot += c
        check["datasets"][kins.name] = {"chi2_from_h": c, "chi2_contractor": dec["datasets"][kins.name]["chi2_kin"],
                                        "n_ap": int(h.shape[0]), "n_cells": int(h.shape[1])}
    check["kinchi2_from_h"] = tot
    # layout check: DYNAMITE's observed PM vector vs the npz PM_2dhist flattened as [ap, pm1, pm2] (C order)
    z = np.load(PROD_PACK / "hst_veldist_pm_2dhist.npz")
    si_h = [k.name for k in D._G["stars"].kinematic_data].index("hst_pm")
    o = np.asarray(D._G["obs_values"][si_h][0], dtype=np.float64)
    hz = np.asarray(z["PM_2dhist"], dtype=np.float64)
    hz = hz / hz.sum(axis=(1, 2), keepdims=True)
    check["hst_layout_corr_C"] = float(np.corrcoef(o.ravel(), hz.reshape(len(hz), -1).ravel())[0, 1])
    check["hst_layout_corr_T"] = float(np.corrcoef(o.ravel(), hz.transpose(0, 2, 1).reshape(len(hz), -1).ravel())[0, 1])
    out = HERE / "truth"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"truth_{name}.npz", **{f"h_{k}": v[0] for k, v in captured.items()},
             **{f"mratio_{k}": v[1] for k, v in captured.items()})
    (out / f"truth_{name}.json").write_text(json.dumps({"row": TRUTH[name], "params": dec["params"], "check": check},
                                                       indent=1))
    return check


# ---------------------------------------------------------------- draw
def _draw_cells(rng, p: np.ndarray, n: int, edges: list[np.ndarray]) -> np.ndarray:
    """n draws from cell masses p (shape of the grid) with a uniform position inside the cell."""
    p = np.maximum(p, 0.0).ravel()
    c = np.unravel_index(rng.choice(p.size, size=n, p=p / p.sum()), tuple(len(e) - 1 for e in edges))
    return np.stack([e[i] + rng.uniform(size=n) * (e[i + 1] - e[i]) for e, i in zip(edges, c, strict=True)], axis=1)


def hst_stars(sel: str = "prod") -> tuple[dict, list[np.ndarray]]:
    """HST stars of a build_t3_pack selection and, per aperture, the indices of its stars (stars_to_bins with the index as pm1)."""
    import build_t3_pack as B

    st = B.load_hst_stars(B.selection_mask(sel))
    n = len(st["x"])
    bins, _ = B.stars_to_bins(st["x"], st["y"], np.arange(n, dtype=np.float64), np.zeros(n), st["cov"])
    return st, [b["pm1"].astype(np.int64) for b in bins]


def muse_stars():
    import build_muse_los_pack as M

    ref = M.read_ref_pack_grid(PROD_PACK)
    bins, _, _ = M.prepare_muse_data(M.load_muse_catalog(MUSE_CSV), ref)
    return bins, ref


def draw(name: str, seed: int) -> dict:
    import build_t3_pack as B

    t = np.load(HERE / "truth" / f"truth_{name}.npz")
    rng = np.random.default_rng([seed, TRUTH[name]])
    st, members = hst_stars()
    h = t["h_hst_pm"].reshape(-1, K_HST, K_HST)[:, :, ::-1]  # x-East -> x-West: pm2 axis reversed (dynamite_frame._convert_pm)
    assert len(h) == len(members)
    half = B.R0.GRID_KWARGS["width"][0] / 2.0
    e = np.linspace(-half, half, K_HST + 1)
    true = np.full((len(st["x"]), 2), np.nan)
    for a, idx in enumerate(members):
        if len(idx):
            true[idx] = _draw_cells(rng, h[a], len(idx), [e, e])
    assert not np.isnan(true).any(), "star without aperture"
    obs = true + np.einsum("nij,nj->ni", np.linalg.cholesky(st["cov"]), rng.standard_normal(true.shape))
    mb, ref = muse_stars()
    hm = t["h_veldist"]
    em = np.append(ref["vcent"] - ref["dv"] / 2.0, ref["vcent"][-1] + ref["dv"] / 2.0)
    mv_true, mv_obs, mptr = [], [], [0]
    for a, b in enumerate(mb):
        v = _draw_cells(rng, hm[a], len(b["vel"]), [em])[:, 0] if len(b["vel"]) else np.zeros(0)
        mv_true.append(v)
        mv_obs.append(v + rng.standard_normal(len(v)) * b["err"])
        mptr.append(mptr[-1] + len(v))
    d = vdir(name, seed)
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / "mock_stars.npz", hst_true=true, hst_obs=obs, muse_true=np.concatenate(mv_true),
             muse_obs=np.concatenate(mv_obs), muse_ptr=np.asarray(mptr))
    # frame check: per-aperture mean of the mock vs the real stars (rotation pattern must correlate, pm2 included)
    n = np.array([len(i) for i in members])
    ok = n >= 100
    corr = {}
    for j, k in enumerate(("pm1", "pm2")):
        mm = np.array([obs[i, j].mean() if len(i) else np.nan for i in members])
        mr = np.array([st[k][i].mean() if len(i) else np.nan for i in members])
        corr[k] = float(np.corrcoef(mm[ok], mr[ok])[0, 1])
    summ = {"variant": d.name, "n_hst": int(len(obs)), "n_muse": int(mptr[-1]), "hst_mean_corr_mock_vs_real": corr,
            "hst_rms_mock": float(np.std(obs, axis=0).mean()),
            "hst_rms_real": float(np.mean([np.std(st["pm1"]), np.std(st["pm2"])]))}
    (d / "draw.json").write_text(json.dumps(summ, indent=1))
    return summ


def mock_hst_bins(name: str, seed: int):
    import build_t3_pack as B

    st = B.load_hst_stars(B.selection_mask("prod"))
    o = np.load(vdir(name, seed) / "mock_stars.npz")["hst_obs"]
    return B.stars_to_bins(st["x"], st["y"], np.ascontiguousarray(o[:, 0]), np.ascontiguousarray(o[:, 1]), st["cov"])


# ---------------------------------------------------------------- veldist
def fit_hst(name: str, seed: int, shard: int, n_shards: int, n_jobs: int) -> None:
    import build_t3_pack as B

    bins, _ = mock_hst_bins(name, seed)
    ckpt = vdir(name, seed) / "hst_ckpt"
    ckpt.mkdir(parents=True, exist_ok=True)
    B.fit_bins(bins, ckpt, list(range(shard, len(bins), n_shards)), n_jobs)


def fit_muse(name: str, seed: int) -> None:
    """Production MUSE builder end to end (gg_core, multinomial floor, CLI-default NUTS), only the velocities swapped."""
    import build_muse_los_pack as M

    z = np.load(vdir(name, seed) / "mock_stars.npz")
    prep = M.prepare_muse_data

    def mock_prep(cat, ref, n_rings=6):
        bins, sys_fit, stats = prep(cat, ref, n_rings=n_rings)
        for a, b in enumerate(bins):
            v = z["muse_obs"][z["muse_ptr"][a]:z["muse_ptr"][a + 1]]
            assert len(v) == len(b["vel"])
            b["vel"] = v
        return bins, sys_fit, stats

    M.prepare_muse_data = mock_prep
    d = vdir(name, seed)
    sys.argv = ["build_muse_los_pack.py", "--input", str(MUSE_CSV), "--ref-pack", str(PROD_PACK),
                "--outdir", str(d / "muse_xwest"), "--xeast-outdir", str(d / "muse_xeast"),
                "--prior", "gg_core", "--multinomial-floor", "--export-stars"]
    M.main()


def make_pack(name: str, seed: int) -> dict:
    import build_t3_pack as B

    d = vdir(name, seed)
    bins, meta = mock_hst_bins(name, seed)
    checks = B.assemble(bins, meta, d / "hst_ckpt", d)
    B.make_pack(d / "xeast", d / "pack")  # real Gaia + RVS + MGEs, mock HST
    for fn in ("veldist_kinematics.ecsv", "veldist_aperture.dat", "veldist_bins.dat"):
        shutil.copy2(d / "muse_xeast" / fn, d / "pack" / fn)
    for fn in ("veldist_aperture.dat", "veldist_bins.dat"):
        assert (d / "pack" / fn).read_bytes() == (PROD_PACK / fn).read_bytes(), f"MUSE {fn} geometry changed"
    s = {"variant": d.name, "pack": str(d / "pack"), "hst_checks": checks, "mocked": ["hst_pm", "veldist"],
         "copied_real": ["gaia_pm", "rvs"]}
    (d / "pack_summary.json").write_text(json.dumps(s, indent=1, default=float))
    return s


# ---------------------------------------------------------------- re-solve
def resolve(variant: str, part: int, nparts: int) -> None:
    if os.environ.get("DYNAMITE_PM_FLOAT32") != "1" or os.environ.get("OMP_PROC_BIND", "").lower() != "false":
        sys.exit("set DYNAMITE_PM_FLOAT32=1 and OMP_PROC_BIND=false (Grid v3 stack)")
    import resolve_t3 as R3

    R3.HERE = HERE  # run dirs under HERE/resolve/<variant>/
    pack = HERE / "mocks" / variant / "pack"
    assert (pack / "hst_veldist_pm_2dhist.npz").exists() and (HERE / "mocks" / variant / "pack_summary.json").exists()
    R3.PACKS = {variant: pack}
    for p in (str(W / "dynamite_analysis-prod"), str(W / "dynamite-prod")):
        sys.path.insert(0, p)
    import dynamite as dyn
    from astropy.table import Table

    rows = sorted(set(R3.select_models(10)) | set(TRUTH.values()))[part::nparts]
    t = Table.read(R3.G3_OUT / "all_models.ecsv")
    res = HERE / "results" / variant
    res.mkdir(parents=True, exist_ok=True)
    for r in rows:
        key = str(t["directory"][r]).strip().rstrip("/").replace("/", "_")
        f = res / f"{key}.json"
        if f.exists():
            continue
        cfg = R3.solve(r, variant, dyn)
        dec = R3.decompose(cfg, 0)
        rec = {"row": r, "directory": key, "variant": variant, "params": {p: float(t[p][r]) for p in R3.PARAMS},
               "grid_v3_kinchi2": float(t["kinchi2"][r]), "solved": json.loads((cfg.parent / "solved.json").read_text()),
               "decomp": dec}
        f.write_text(json.dumps(rec, indent=1, default=float))
        print(f"[{variant}] {key} m_bh={rec['params']['m-bh']:.0f} kin={dec['recon_kinchi2']:.2f}", flush=True)
    print(f"[{variant}] part {part}/{nparts} COMPLETE", flush=True)


def main() -> None:
    a = sys.argv[1:]
    t0 = time.perf_counter()
    if a[0] == "truth":
        print(json.dumps(truth(a[1]), indent=1))
    elif a[0] == "draw":
        print(json.dumps(draw(a[1], int(a[2])), indent=1))
    elif a[0] == "hst":
        fit_hst(a[1], int(a[2]), int(a[3]), int(a[4]), int(a[5]) if len(a) > 5 else 16)
    elif a[0] == "muse":
        fit_muse(a[1], int(a[2]))
    elif a[0] == "pack":
        print(json.dumps(make_pack(a[1], int(a[2])), indent=1, default=float))
    elif a[0] == "resolve":
        resolve(a[1], int(a[2]), int(a[3]))
    else:
        sys.exit(__doc__)
    print(f"[{a[0]}] done in {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
