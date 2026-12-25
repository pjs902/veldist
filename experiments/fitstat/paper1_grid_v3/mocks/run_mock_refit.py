"""Prepare (and optionally run) mock-data refits of existing Grid v4 models.

For each model id it builds <workdir>/<name>/<id>/ with a config copy (input_directory -> mock pack,
output_directory -> that dir), models/<id>/datfil symlinked to the real orbit library, the real
exact weights copied in as warm start, then calls run_one_orblib.py --mode solve --warm-from-exact
--force-solve. Nothing is written inside the real model directories. Result JSON:
<workdir>/<name>/<id>/out/models/<id>/exact_ll_result.json

  python run_mock_refit.py --mock-pack P --name m001 --config C --model-root R/models \
      --spec-file spec_x.json --ids id1,id2 --workdir W [--max-sqp-iter 35 --gap-tol 0.1] [--run]

Without --run it only prepares the dirs and writes <workdir>/<name>/run_all.sh (launch that
detached via launch.sh, one model at a time per node memory budget).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import sys

from mock_common import prepare_solve_dir

GRID = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid_v4_exact")
PY = "/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock-pack", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--model-root", required=True)
    ap.add_argument("--spec-file", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--solve-threads", type=int, default=32)
    ap.add_argument("--max-sqp-iter", type=int, default=35)
    ap.add_argument("--gap-tol", type=float, default=0.1)
    ap.add_argument("--run", action="store_true")
    a = ap.parse_args()

    specs = {str(s["id"]): s for s in json.loads(Path(a.spec_file).read_text())}
    cmds = []
    for mid in a.ids.split(","):
        real = Path(a.model_root) / mid
        if mid not in specs or not (real / "orbit_weights_exact_ll.ecsv").is_file():
            sys.exit(f"{mid}: missing spec or real exact weights under {real}")
        rdir = Path(a.workdir) / a.name / mid
        cfg, _ = prepare_solve_dir(a.config, real, mid, rdir, Path(a.mock_pack))
        cmd = [
            PY, str(GRID / "run_one_orblib.py"), "--config", str(cfg), "--spec-json", json.dumps(specs[mid]),
            "--mode", "solve", "--solve-threads", str(a.solve_threads), "--max-sqp-iter", str(a.max_sqp_iter),
            "--gap-tol", str(a.gap_tol), "--warm-from-exact", "--force-solve",
        ]  # fmt: skip
        cmds.append(f"{shlex.join(cmd)} > {rdir}/solve.log 2>&1; echo $? > {rdir}/solve.exit")
    script = Path(a.workdir) / a.name / "run_all.sh"
    script.write_text("#!/bin/bash\n" + "\n".join(cmds) + "\n")
    script.chmod(0o755)
    print(f"prepared {len(cmds)} refits; script: {script}")
    if a.run:
        import subprocess  # noqa: PLC0415

        subprocess.run(["bash", str(script)], check=True)  # noqa: S603, S607


if __name__ == "__main__":
    main()
