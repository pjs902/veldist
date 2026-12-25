#!/usr/bin/env python3
"""Test O part 2: per-aperture chi2_kin + model/observed histograms for decoupled-sBH models.
Reuses grid_v3/audit_diag/decompose_grid_v3_chi2.score_one_model unchanged except one inserted line that
stores c_ap, h_model, h_obs per dataset (source patched at import; asserts the kinchi2 match as usual).
Usage: python perap_chi2.py TAG MBH [MBH ...]   (TAG in 0,0p5,1,2; one process per TAG)  -> perap_fin{TAG}_mbh{M}.npz
Expected ~1-2 min/model on a quiet node (lbzip2 streams ~740 MB of PM histograms), ~8 GB, 2-3 cores.
"""
import inspect, sys, textwrap
from pathlib import Path
import numpy as np
W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
D = W / "dr4std/imbh_diag/decoupled_sbh"
sys.path[:0] = [str(D), str(W / "dr4std/grid_v3/audit_diag")]
import decompose_grid_v3_chi2 as dec
OUT = Path(__file__).resolve().parent
src = textwrap.dedent(inspect.getsource(dec.score_one_model))
anchor = "        c_kin = float(c_ap.sum())\n"
assert src.count(anchor) == 1
src = src.replace("def score_one_model", "def score_one_model_perap")
src = src.replace("    for si, kins in enumerate(stars.kinematic_data):\n", "    _G['perap'] = {}\n    for si, kins in enumerate(stars.kinematic_data):\n", 1)
src = src.replace(anchor, anchor + "        _G['perap'][kname] = dict(c_ap=c_ap.copy(), h_model=(np.maximum(mod_obs, 0) / np.maximum(np.maximum(mod_obs, 0).sum(1, keepdims=True), 1e-30)).astype(np.float32), h_obs=obs_full.astype(np.float32), rbin=np.asarray(rbin), n_stars=np.asarray(mm['n_stars']), **{k: np.asarray(mm[k]) for k in ('xbin', 'ybin', 'vxrange', 'vyrange', 'vcent') if k in mm})\n")
ns = dec.__dict__
exec(compile(src, "score_patched", "exec"), ns)
tag, ms = sys.argv[1], [int(x) for x in sys.argv[2:]]
dec._init_worker(str(D / f"config_fin{tag}.yaml"), str(W / "dr4std/grid_v3/audit_diag/libaudit_contract.so"), 2)
t = dec._G["cfg"].all_models.table
for m in ms:
    i = [k for k in range(len(t)) if int(round(t["m-bh"][k])) == m][0]
    res = ns["score_one_model_perap"]((i, False))
    flat = {f"{k}__{a}": v for k, d in dec._G["perap"].items() for a, v in d.items()}
    np.savez_compressed(OUT / f"perap_fin{tag}_mbh{m}.npz", **flat)
    print(f"fin{tag} mbh{m}: kinchi2 {res['recon_kinchi2']:.2f} wall {res['wall_s']}s", flush=True)
