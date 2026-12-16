set -euo pipefail
cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/gprun/NGC5139_output
cp -p all_models.ecsv all_models_with_iter7.ecsv.bak
/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python - <<'PY'
from astropy.table import Table; import numpy as np
t = Table.read("all_models.ecsv")
k = t["which_iter"] < 7
drop = t[~k]
assert len(drop) == 9 and not np.any(drop["all_done"]) and all(d.startswith("orblib_007_") for d in drop["directory"])
assert k.sum() == 78 and np.all(t["all_done"][k])
t[k].write("all_models.ecsv", format="ascii.ecsv", overwrite=True)
print("kept", k.sum(), "dropped", list(drop["directory"]))
PY
mkdir -p ../aborted_iter7
ls -d models/orblib_007_*
test $(ls -d models/orblib_007_* | wc -l) -eq 9
mv models/orblib_007_* ../aborted_iter7/
ls ../aborted_iter7
