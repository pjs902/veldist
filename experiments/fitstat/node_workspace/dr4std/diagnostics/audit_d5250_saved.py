#!/usr/bin/env python3
"""Audit saved cf07_d5250_v2_pareto weights -> d5250_cf07_audit.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
sys.path.insert(0, str(W / "dynamite-v2"))
sys.path.insert(0, str(W / "dr4std/grid_v2_bench"))

import dynamite as dyn
from run_grid_v2_benchmark import audit_model


def main() -> None:
    cfg_p = W / "dr4std/diagnostics/d5250_eval_work/cf07_d5250_v2_pareto/config.yaml"
    c = dyn.config_reader.Configuration(str(cfg_p), reset_logging=False, reset_existing_output=False)
    spec = {"tag": "cf07_d5250_v2_pareto", "dist_kpc": 5.250, "ml": 2.78, "m-bh": 12287.2}
    res = audit_model(c, 0, spec)
    out_p = W / "dr4std/diagnostics/d5250_cf07_audit.json"
    out_p.write_text(json.dumps({"cf07_d5250_v2_pareto": res}, indent=2))
    ev = res["unweighted_eval"]
    print(
        f"SAVED {out_p} | 40-sh max={100*res['shell40_max_abs_err']:.2f}% ap9={res['hst_ap9_sb_ratio']:.4f} "
        f"| unw_kin={ev['kinchi2_unweighted']:.1f} | per_ds={ev['per_ds_kin']}",
        flush=True,
    )
    for gr in ev["gaia_rings_pa_corrected"]:
        print(
            f"  Gaia {gr['ring']}: sigR mod={gr['model']['med_sigR']:.2f} dat={gr['data']['med_sigR']:.2f} "
            f"| sigT mod={gr['model']['med_sigT']:.2f} dat={gr['data']['med_sigT']:.2f} "
            f"| T/R mod={gr['model']['sigT_over_sigR']:.3f} dat={gr['data']['sigT_over_sigR']:.3f} | vR={gr['model']['med_vR']:+.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
