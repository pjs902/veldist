#!/usr/bin/env python3
"""Test O part 3 (hypothesis B): re-solve the weights of the existing decoupled-sBH libraries with a different
ridge_kl_lambda, WITHOUT touching the originals (datfil/infil are symlinked read-only into new out dirs).
Usage: python prep_resolve.py LAMBDA [LAMBDA ...]  -> out_resolve_lam{L}_fin{0,1}/ + config_resolve_lam{L}_fin{0,1}.yaml
       then:   python resolve_driver.py config_resolve_lam{L}_fin{tag}.yaml     (weights only, orblib_done=True rows)
Only fin0 (M_BH 100,15000,30000,45000) and fin1 (100) are needed; the driver solves all 4 rows of each table.
"""
import re, sys
from pathlib import Path
import numpy as np
from astropy.table import Table
W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
D = W / "dr4std/imbh_diag/decoupled_sbh"
HERE = Path(__file__).resolve().parent
for lam in sys.argv[1:]:
    for tag in ("0", "1"):
        src_out, dst = D / f"out_fin{tag}", HERE / f"out_resolve_lam{lam}_fin{tag}"
        (dst / "models").mkdir(parents=True, exist_ok=True)
        am = Table.read(src_out / "all_models.ecsv")
        for r in am:
            d = str(r["directory"]).strip().split("/")[0]
            nd = dst / "models" / d; nd.mkdir(exist_ok=True)
            for n in ("datfil", "infil", "interpolgrid_v3", "fort.30"):
                if not (nd / n).exists(): (nd / n).symlink_to(src_out / "models" / d / n)
        am["weights_done"] = False; am["all_done"] = False
        am["chi2"] = np.nan; am["kinchi2"] = np.nan; am["kinmapchi2"] = np.nan; am["directory"] = ""
        am.write(dst / "all_models.ecsv", overwrite=True)
        cfg = (D / f"config_fin{tag}.yaml").read_text()
        cfg = cfg.replace(str(D / f"out_fin{tag}") + "/", str(dst) + "/")
        cfg, n = re.subn(r"ridge_kl_lambda: [0-9.eE+-]+", f"ridge_kl_lambda: {lam}", cfg); assert n == 1
        assert str(dst) in cfg
        (HERE / f"config_resolve_lam{lam}_fin{tag}.yaml").write_text(cfg)
        print("prepared", dst)
# driver = decoupled_driver with the path guard re-pointed and a row reset that keeps orblib_done
s = (D / "decoupled_driver.py").read_text()
s = s.replace('"/dr4std/imbh_diag/decoupled_sbh/out_fin" in str(out)', '"/dr4std/imbh_diag/test_O/out_resolve_" in str(out)')
s = s.replace("HERE = Path(__file__).resolve().parent", f'HERE = Path("{D}")')  # base_and_masses.json lives there
(HERE / "resolve_driver.py").write_text(s)
