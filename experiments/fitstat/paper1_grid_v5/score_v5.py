#!/usr/bin/env python3
"""Per-model outputs of Grid v5 that DYNAMITE does not write: kinchi2 per dataset x radial shell (and the exact
per-star -2 ln L, per-shell velocity moments) plus the exact fast-star -2 ln L variants at the model's own (q, p).

Per-shell part = the Grid v3 audit contractor ($W/dr4std/grid_v3/audit_diag/decompose_grid_v3_chi2.py, imported
read only; it asserts its reconstructed kinchi2 equals all_models.ecsv to < 0.05). ~75 s per model per worker.
Idempotent: scores every all_done row whose directory is not yet in <out_dir>/v5_per_model.json.
PM star tables come from the config's own pack (so quality/tail packs are scored on their own stars); MUSE/RVS star
tables from pack_v2_gg_work (those sets are identical in every v5 pack). The tail pack's hst_core set is added
below with the contractor's own PM recipe; its velocity moments are not computed (contractor hard-codes 23x23).
Usage (node): ENV_mkl python score_v5.py --config config_cmc_prod_triax.yaml [--workers 8]
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(W / "dr4std/grid_v3/audit_diag"))
sys.path.insert(0, str(HERE))
import decompose_grid_v3_chi2 as dec  # noqa: E402
from fast_star_table import VARIANTS, _import_lik, load_mges, pfseq  # noqa: E402


def _score(task):
    res = dec.score_one_model(task)
    fsl, mges, fam = _FS["fsl"], _FS["mges"], _FS["family"]
    p = res["params"]
    row = {
        "m_bh": p["m_bh"],
        "ml": p["ml"],
        "mscale_sbh": p["mscale_sbh"],
        "rscale_sbh": p["rscale_sbh"],
        "q": p["q"],
        "p": p["p"],
        "family": fam,
    }
    mges = pfseq.mges_for(mges, fam, row["m_bh"])
    res["fast_star"] = {}
    for k, cfg in VARIANTS.items():
        r = fsl.fast_star_m2lnl(row, mges=mges, v_cut=fsl.V_CUT, **cfg)
        res["fast_star"][k] = {"joint_sel": r["terms"]["joint_sel"], "bound_sel": r["terms"]["bound_sel"]}
    for ds in res["datasets"].values():  # keep the per-shell numbers, drop the bulky moment arrays
        ds.pop("moments", None)
    return res


_FS: dict = {}
_orig_meta = dec._load_star_meta  # noqa: SLF001


def _meta_with_core(pack_dir: Path, work_dir: Path) -> dict:
    """Contractor star meta + hst_core (same fields as its hst_pm branch) when the pack has that set."""
    import numpy as np  # noqa: PLC0415

    meta = _orig_meta(pack_dir, work_dir)
    fn = pack_dir / "hst_core_pm_2dhist.npz"
    if fn.exists():
        z = np.load(fn)
        xb, yb = np.asarray(z["xbin"], float), np.asarray(z["ybin"], float)
        ap = np.asarray(z["PM_star_aperture"], np.int64)
        assert bool(np.all(ap[:-1] <= ap[1:])), "hst_core aperture not sorted"
        ptr = np.zeros(len(xb) + 1, np.int64)
        np.cumsum(np.bincount(ap, minlength=len(xb)), out=ptr[1:])
        k = int(z["PM_2dhist"].shape[1])
        sharp = bool(z["PM_star_sharpened"])
        meta["hst_core"] = {
            "xbin": xb, "ybin": yb, "rbin": np.hypot(xb, yb), "n_stars": np.asarray(z["nstarbin"], float),
            "vxrange": float(z["vxrange"]), "vyrange": float(z["vyrange"]),
            "indptr": np.asarray(z["PM_star_indptr"], np.int64), "cell": np.asarray(z["PM_star_cell"], np.int64),
            "mass": np.asarray(z["PM_star_mass"], np.float32), "ap_ptr": ptr, "sharpened": sharp,
            "S_inv_T": np.ascontiguousarray(np.linalg.inv(dec.sharpen_matrix(k, ndim=2)).T) if sharp else None,
        }  # fmt: skip
    return meta


dec._load_star_meta = _meta_with_core  # noqa: SLF001


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-models", type=int, default=None, help="score at most this many (smoke tests)")
    a = ap.parse_args()
    family = a.config.name.split("_")[1]
    dec._init_worker(str(a.config), str(W / "dr4std/grid_v3/audit_diag/libaudit_contract.so"), 1)  # noqa: SLF001
    _FS.update(fsl=_import_lik(), mges={k: v for k, v in load_mges(family).items() if k != "_ranges"}, family=family)
    cfg = dec._G["cfg"]  # noqa: SLF001
    out = Path(cfg.settings.io_settings["output_directory"]) / "v5_per_model.json"
    done = json.loads(out.read_text()) if out.exists() else {}
    am = cfg.all_models.table
    tasks = [
        (i, False) for i in range(len(am)) if bool(am["all_done"][i]) and str(am["directory"][i]).strip() not in done
    ]
    tasks = tasks[: a.max_models]
    print(f"{len(done)} scored, {len(tasks)} to score", flush=True)
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("fork")) as ex:
        for fut in as_completed([ex.submit(_score, t) for t in tasks]):
            r = fut.result()
            done[r["directory"]] = r
            tmp = out.with_suffix(".tmp")
            tmp.write_text(json.dumps(done, indent=1))
            tmp.replace(out)
            print(
                f"  {r['directory']} kin={r['recon_kinchi2']:.1f} fast={r['fast_star']['base']['joint_sel']:.2f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
