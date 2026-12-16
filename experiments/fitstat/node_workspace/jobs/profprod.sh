mkdir -p /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prof
SPY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/py-spy
while true; do
  alive=0
  for m in orblib_002_000 orblib_004_005; do
    pid=$(pgrep -f "ENV_mkl/bin/python.*prod_one.py.*$m" | head -1)
    [ -z "$pid" ] && continue
    alive=1
    { echo "### $(date -u +%FT%T) pid $pid $(ps -o rss=,pcpu=,nlwp= -p $pid)"; timeout 60 $SPY dump --nonblocking --pid $pid 2>&1 | grep -v '^ *$' | head -14; } >> /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prof/$m.log
  done
  [ $alive = 0 ] && break
  sleep 120
done
