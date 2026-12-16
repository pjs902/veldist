"""Single-model DR4-Gaia gold run driver (dr4mge: DR4 Gaia + DR4 MGE). Modelled on gprun's gp_run.py (same fork-safety prelude,
grid_env, ModelIterator(plots=False)) but for a one-model LegacyGridSearch: gp_run.py asserts a '/veldist-fitstat/gp'
output dir and takes np.min of an empty table, so it cannot start a fresh table.
    cd $W/dr4mge && PYTHONPATH=$W/dynamite-6aa90a7 python run_one.py config.yaml
Resumes by default (existing finished model => nothing to do); never wipes output.
"""
import sys
sys.path.insert(0, "/nexus/posix0/MIA-astro-env/nneum/pesmith")
import grid_env  # noqa: F401,E402  (re-exec under ENV_mkl; OMP/OpenBLAS 1, MKL default 8)
import ctypes  # noqa: E402
import faulthandler  # noqa: E402
import os  # noqa: E402
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import dynamite as dyn  # noqa: E402
faulthandler.enable()
def _restore_affinity():
    try:
        if len(os.sched_getaffinity(0)) == 1 and (os.cpu_count() or 1) > 1:
            os.sched_setaffinity(0, set(range(os.cpu_count())))
    except (AttributeError, OSError):
        pass
try:
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
finally:
    _restore_affinity()
from threadpoolctl import threadpool_info  # noqa: E402
for _i in threadpool_info():
    if _i["internal_api"] == "mkl":
        _mkl = ctypes.CDLL(_i["filepath"])
        os.register_at_fork(after_in_child=lambda: _mkl.MKL_Set_Num_Threads_Local(
            int(os.environ.get("MKL_NUM_THREADS", "8"))))
cfg = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
c = dyn.config_reader.Configuration(cfg, reset_logging=True, user_logfile=False, reset_existing_output=False)
io = c.settings.io_settings
assert "/veldist-fitstat/dr4mge_ml/" in io["output_directory"] and "dr4mge/input/" in io["input_directory"], io
mp, stop = c.settings.multiprocessing_settings, c.settings.parameter_space_settings["stopping_criteria"]
assert c.settings.parameter_space_settings["generator_type"] == "LegacyGridSearch" and stop["n_max_mods"] >= 1, stop
assert [p.name for p in c.parspace if not p.fixed] == ["ml"], [p.name for p in c.parspace if not p.fixed]
stat = {k.name: getattr(k, "statistic", "diag") for k in c.system.get_unique_triaxial_visible_component().kinematic_data}
assert all(stat[n] == "laplace" for n in ("veldist", "hst_pm", "gaia_pm")), stat
print(f"dynamite {dyn.__version__} at {dyn.__path__}; statistic {stat}")
print(f"params (physical) {dict(zip(c.parspace.par_names, c.parspace.get_parset()))}")
print(f"table rows {len(c.all_models.table)}; ncpus={mp['ncpus']} total_cores={mp['total_cores']} orblib_chunks={mp['orblib_chunks']} "
      f"ncpus_weights={mp['ncpus_weights']} MKL_NUM_THREADS={os.environ.get('MKL_NUM_THREADS')}", flush=True)
dyn.model_iterator.ModelIterator(config=c, plots=False)
t = c.all_models.table
print(f"DR4MGE ML SCAN DONE: {len(t)} models, {int(np.sum(t['all_done']))} done; kinchi2 {list(np.asarray(t['kinchi2'], float))}", flush=True)
sys.exit(0 if bool(np.all(t['all_done'])) else 1)
