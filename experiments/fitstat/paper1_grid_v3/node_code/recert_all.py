"""Re-certify every Grid v4 exact-LL model under the Lagrange-dual gap (run_one skips already-certified ones).

usage: recert_all.py SHARD NSHARD NWORKERS THREADS
Keeps the pre-fix result as exact_ll_result.pre_v3.json (never overwritten).
"""

import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

G = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid_v4_exact")
PY = "/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python"
FAMILIES = {
    "cored_output": "config_v4_cored.yaml",
    "compact_output": "config_v4_compact.yaml",
    "compact_trunc_output": "config_v4_compact_trunc.yaml",
    "cored_T400_output": "config_v4_cored_T400.yaml",
}


def jobs() -> list[tuple[str, Path]]:
    out = []
    for sub, cfg in FAMILIES.items():
        for res in sorted((G / sub / "models").glob("*/exact_ll_result.json")):
            out.append((cfg, res))
    return out


def run(cfg: str, res: Path, threads: int) -> tuple[str, int]:
    pre = res.with_name("exact_ll_result.pre_v3.json")
    if not pre.exists():
        shutil.copy2(res, pre)
    spec = json.loads(pre.read_text())["spec"]
    env = os.environ | {
        "PATH": f"/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin:{os.environ.get('PATH', '')}",
        "DYNAMITE_PM_FLOAT32": "1", "DYNAMITE_QGRID_LIGHT_ONLY": "1", "DYNAMITE_INTEGRATOR": "dprkn8",
        "MKL_THREADING_LAYER": "GNU", "GOMP_SPINCOUNT": "0", "OMP_WAIT_POLICY": "PASSIVE", "OMP_PROC_BIND": "false",
        "OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads), "OPENBLAS_NUM_THREADS": "1",
    }  # fmt: skip
    cmd = [PY, "-u", str(G / "run_one_orblib.py"), "--config", cfg, "--spec-json", json.dumps(spec), "--mode", "solve",
           "--solve-threads", str(threads), "--max-sqp-iter", "150", "--gap-tol", "0.05", "--warm-from-exact"]  # fmt: skip
    return spec["id"], subprocess.run(cmd, env=env, cwd=G).returncode


def main() -> None:
    shard, nshard, nwork, threads = (int(x) for x in sys.argv[1:5])
    todo = [j for i, j in enumerate(jobs()) if i % nshard == shard]
    print(f"shard {shard}/{nshard}: {len(todo)} models", flush=True)
    with ThreadPoolExecutor(nwork) as ex:
        for mid, rc in ex.map(lambda j: run(j[0], j[1], threads), todo):
            print(f"DONE {mid} rc={rc}", flush=True)


if __name__ == "__main__":
    main()
