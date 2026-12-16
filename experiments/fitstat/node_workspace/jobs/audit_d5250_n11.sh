env -u KMP_AFFINITY -u OMP_WAIT_POLICY PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-v2:/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid_v2_bench OMP_PROC_BIND=false KMP_BLOCKTIME=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=16 OMP_NUM_THREADS=16 /nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python -u -c '
import json
from pathlib import Path
import dynamite as dyn
from run_grid_v2_benchmark import audit_model
cfg_p = /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/diagnostics/d5250_eval_work/cf07_d5250_v2_pareto/config.yaml
c = dyn.config_reader.Configuration(cfg_p, reset_logging=False, reset_existing_output=False)
spec = {tag: cf07_d5250_v2_pareto, dist_kpc: 5.250, ml: 2.78, m-bh: 12287.2}
res = audit_model(c, 0, spec)
out_p = Path(/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/diagnostics/d5250_cf07_audit.json)
out_p.write_text(json.dumps({cf07_d5250_v2_pareto: res}, indent=2))
print(SAVED, out_p, unw_kin=, res[unweighted_eval][kinchi2_unweighted], per_ds=, res[unweighted_eval][per_ds_kin], flush=True)
'
