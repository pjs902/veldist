"""Capture the solver's own per-aperture model cell masses h_a at a model's solved weights.

No solver code is modified or duplicated: solve_model_exact_ll is called with max_sqp_iter=0
and warm_from_exact=True from a scratch solve dir (datfil symlinked, nothing written to the real
model dir), and a thin proxy around the ctypes library copies the `h` array that
`eval_dataset_ext_nll_and_grad` receives at the final evaluation. h is the exact object the
likelihood multiplies the star kernels with (unnormalised, per dataset, shape (n_ap, n_cells)).

Run on an astronode with the full solver memory budget (it loads the whole orbit library).
"""

from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path
import sys

import numpy as np

from mock_common import prepare_solve_dir

GRID = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid_v4_exact")


class _LibProxy:
    def __init__(self, lib: ctypes.CDLL, store: list[tuple[int, int, np.ndarray]]) -> None:
        self._lib, self._store = lib, store

    def __getattr__(self, name: str):  # noqa: ANN204
        return getattr(self._lib, name)

    def eval_dataset_ext_nll_and_grad(self, n_ap: int, n_cells: int, h_ptr: int, *rest):  # noqa: ANN002, ANN201
        n = int(n_ap) * int(n_cells)
        h = np.ctypeslib.as_array((ctypes.c_double * n).from_address(h_ptr)).copy()
        self._store.append((int(n_ap), int(n_cells), h.reshape(int(n_ap), int(n_cells))))
        return self._lib.eval_dataset_ext_nll_and_grad(n_ap, n_cells, h_ptr, *rest)


def capture_h(config: str, truth_dir: Path, workdir: Path, threads: int) -> dict[str, np.ndarray]:
    sys.path.insert(0, str(GRID))
    import run_one_orblib as R  # noqa: PLC0415  (sets solver env vars on import)
    import solve_exact_ll_weights as S  # noqa: PLC0415
    import dynamite as dyn  # noqa: PLC0415

    spec = json.loads((truth_dir / "exact_ll_result.json").read_text())["spec"]
    cfg_path, mdir = prepare_solve_dir(config, truth_dir, spec["id"], workdir, mock_pack=None)
    cfg = dyn.config_reader.Configuration(str(cfg_path), reset_logging=False, reset_existing_output=False)
    model = R.register_parset_in_memory(cfg, R.build_parset(cfg, spec), spec["id"])
    model.directory_noml = str(mdir) + "/"
    model.directory = f"{spec['id']}/ml/"
    stars = cfg.system.get_unique_triaxial_visible_component()
    kd = list(stars.kinematic_data)
    names = [k.name for k in kd if isinstance(k, dyn.kinematics.ProperMotions)] + [
        k.name for k in kd if not isinstance(k, dyn.kinematics.ProperMotions)
    ]
    store: list[tuple[int, int, np.ndarray]] = []
    real_loader = S._load_c_lib  # noqa: SLF001
    S._load_c_lib = lambda: _LibProxy(real_loader(), store)  # noqa: SLF001
    S.solve_model_exact_ll(
        cfg, model, mdir, n_threads=threads, max_sqp_iter=0, save_weights=False, warm_from_exact=True
    )
    last = store[-len(names) :]  # final eval_w call: one entry per dataset, PM sets first then LOS
    return {nm: h for nm, (_, _, h) in zip(names, last, strict=True)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth-model-dir", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--workdir", required=True, help="scratch dir for the capture solve dir")
    ap.add_argument("--out-npz", required=True)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    h = capture_h(a.config, Path(a.truth_model_dir), Path(a.workdir), a.threads)
    np.savez_compressed(a.out_npz, **h)
    print({k: v.shape for k, v in h.items()})


if __name__ == "__main__":
    main()
