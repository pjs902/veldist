#!/usr/bin/env python3
"""Score saved audit_reg weight vectors with ab_scorecard (read-only on the weights).

Purpose: the running audit_reg jobs write their scorecard only after all 10 variants. This scores the
variants already saved in out/<tag>_weights.npz so the reproduction gate and the per-dataset chi2 are
available now.

Inputs : --config, --model-dir (as in the audit_reg job), --weights out/<tag>_weights.npz,
         optional --variants (comma list; default all keys in the npz).
Outputs: --out-json (ab_scorecard dict + "solve_meta" copied from <tag>_solve_meta.json if present).
Prints : five-dataset unweighted kinchi2 (SB is not part of it) per variant and, with --gate, PASS/FAIL
         for prod_col003 against the saved all_models kinchi2 (tolerance 100).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

W_ROOT = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
KIN = ("hst_pm", "gaia_pm", "veldist", "lvm", "rvs")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--variants", default="")
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--gate", type=float, default=None, help="saved kinchi2 for prod_col003")
    args = ap.parse_args()

    sys.path.insert(0, str(W_ROOT / "dr4std/ab_proto"))
    import ab_gram_study as ab  # puts dynamite-v2 on sys.path

    z = np.load(args.weights)
    names = [v for v in args.variants.split(",") if v] or list(z.files)
    weights = {k: np.asarray(z[k], dtype=np.float64) for k in names}
    card = ab.score_weight_vectors(args.config, args.model_dir, weights)
    meta_path = args.weights.with_name(args.weights.name.replace("_weights.npz", "_solve_meta.json"))
    if meta_path.exists():
        card["solve_meta"] = json.loads(meta_path.read_text())
    args.out_json.write_text(json.dumps(card, indent=1))

    ds = card["datasets"]
    for i, name in enumerate(card["variants"]):
        per = {k: ds[k]["chi2_unw"][i] for k in KIN}
        kin = sum(per.values())
        line = f"[{name:14s}] kinchi2={kin:12.1f} " + " ".join(f"{k}={v:.1f}" for k, v in per.items())
        if args.gate is not None and name == "prod_col003":
            line += f" | gate {args.gate:.1f}: d={kin - args.gate:+.1f} {'PASS' if abs(kin - args.gate) < 100 else 'FAIL'}"
        print(line, flush=True)
    print(f"[score_saved] wrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
