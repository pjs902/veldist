#!/bin/bash
# Tubes 7501-7600 and boxes 1-100 (unsaturated): A s1, B s1 positions x(1+1e-9), C gold, D s1 scaled by k=1+1e-6 (the gold recipe).
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat; R=$W/stretch/roundoff2; EXE=$W/../dynamite-ic-design/legacy_fortran/orblib_new_mirror
[ -e $R ] && { echo "exists $R"; exit 3; }
$W/../ENV_mkl/bin/python $W/stretch/roundoff2_setup.py || exit 1
for d in $R/*_D; do diff <(sed -n 2p $R/$(basename $d _D)_A/datfil/begin*.dat) <(sed -n 2p $d/datfil/begin*.dat); diff $R/$(basename $d _D)_A/infil/parameters_pot.in $d/infil/parameters_pot.in; done
for d in $R/*; do f=$(basename $d); f=${f%_*}; (cd $d && nice -n 10 $EXE < infil/$f.in > $f.log 2>&1; echo "$d exit $?") & done; wait
echo RODONE
