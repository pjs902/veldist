set -euo pipefail
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python; P=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto; T=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/stretch; G=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/noise/gxlane
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-6aa90a7 MKL_NUM_THREADS=6 OMP_NUM_THREADS=6
# Exact-statistic gold test of the data stretch, run through exact_lane.sh (its smoke test)
while [ ! -e /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/logs/gxcap.exit ]; do sleep 60; done
[ "$(cat /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/logs/gxcap.exit)" = 0 ]
mkdir -p $G/cache
# s1 config with the LVM histogram pinned (the s = 1 data-derived values; ml2.76_lvm pins the same)
[ -e $T/s1/config_pinned.yaml ] || $PY - <<'EOF'
import re
src = open("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/stretch/s1/config.yaml").read(); ref = open("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/stretch/ml2.76_lvm/config.yaml").read()
pin = re.search(r"\n( +)hist_width: 108\.9.*\n +hist_center: 0\.0\n +hist_bins: 107\n", ref).group(0)
i = src.index("lvm:"); j = src.index("datafile", i); j = src.index("\n", j)
open("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/stretch/s1/config_pinned.yaml", "w").write(src[:j] + pin.rstrip("\n") + src[j:])
EOF
diff $T/s1/config.yaml $T/s1/config_pinned.yaml || true
diff <(grep -v "_directory" $T/s1/config_pinned.yaml) <(grep -v "_directory" $T/ml2.76_lvm/config.yaml) && echo "pinned s1 config == ml2.76_lvm config apart from directories"
ln -sfn $P/cache_s1 $G/cache/s1
cp -n $P/cache_s1/stars_sharp.npz $P/cache_s1/stars_s1000.npz
$PY -u $P/direct_exact.py fallback $P/fb_gx.npz sharp $P/cache_s1:s1000 $P/cache_s1:s276 $P/cache_gold:sharp
s1in=$(sed -n 's/^ *input_directory: "\(.*\)"/\1/p' $T/s1/config.yaml)
printf 's1000 %s\ns276 %s\n' "$s1in" "$T/ml2.76_lvm/input/" > $G/slist.txt
printf 's1 %s orblib_001_001/ml02.96 %s\n' "$T/s1/config_pinned.yaml" "$T/s1/result.npz" > $G/libs.txt
cat $G/slist.txt $G/libs.txt
$PY -u $P/direct_exact.py solve $P/cache_gold sharp $T/gold/result.npz $P/gx_gold.npz --threads 6 --newton-tol 1 --start-gap 20000 --fallback $P/fb_gx.npz > $G/gold.log 2>&1 &
bash $P/exact_lane.sh /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat $G/libs.txt $G/slist.txt $G 6 "--fallback $P/fb_gx.npz"
wait
$PY - <<'EOF'
import numpy as np, json
G="/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/noise/gxlane/"
r = {"s1": np.load(G + "s1_s1000.npz"), "s276": np.load(G + "s1_s276.npz"), "gold": np.load("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto/gx_gold.npz")}
p = {k: json.loads(str(z["parts"])) for k, z in r.items()}
for k, z in r.items(): print(k, "F", float(z["F"]), "F_cmp", float(z["F_cmp"]), "jac", float(z["jacobian"]), p[k])
for a in ("s276", "gold"):
    print(a, "- s1", {k: round(p[a][k] - p["s1"][k], 1) for k in p["s1"]}, "F_cmp", round(float(r[a]["F_cmp"]) - float(r["s1"]["F_cmp"]), 1))
EOF
