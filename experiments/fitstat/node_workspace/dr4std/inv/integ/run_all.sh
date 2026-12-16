cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/inv/integ
for f in infil/run_*.in; do tag=$(basename $f .in | sed 's/^run_//')
 ( s0=$(date +%s.%N); /nexus/posix0/MIA-astro-env/nneum/pesmith/dynamite-escape-feasibility/legacy_fortran/orblib_new_mirror < $f > out/$tag.log 2>&1; echo "$tag $(echo "$(date +%s.%N) - $s0" | bc) s" > out/$tag.time ) &
done; wait
for t in out/*.time; do tail -1 $t; done | sort -V > timings.txt
for l in out/*.log; do echo "$(basename $l .log) retries $(grep -c Increasing $l) failed $(grep -c 'failed. Energy' $l) inside $(grep 'inside the interpolation' $l | awk '{print $NF}')"; done | sort -V > retries.txt
echo DONE
