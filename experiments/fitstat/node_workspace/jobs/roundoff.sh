#!/bin/bash
# Roundoff / scaled-copy test (docs/ml-reuse-investigation.md follow-up 2). Box orbits 7501-7600, one binary:
# A = s1 inputs, B = s1 with start positions x(1+1e-9), C = gold inputs. A vs s1 lib and C vs gold lib = reproducibility
# of the stored libraries; A vs C = scaled-copy premise; A vs B = roundoff/chaos sensitivity.
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat; S1=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/stretch/s1/NGC5139_output/models/orblib_001_001; GD=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/stretch/gold/NGC5139_output/models/orblib_007_012; R=$W/stretch/roundoff; EXE=$W/../dynamite-ic-design/legacy_fortran/orblib_new_mirror
[ -e $R ] && { echo "exists $R"; exit 3; }
mkdir -p $R; md5sum $EXE
for v in A B C; do src=$S1; [ $v = C ] && src=$GD; mkdir -p $R/$v/datfil; cp -r $src/infil $R/$v/; cp $src/datfil/beginbox.dat $R/$v/datfil/
  sed -i -e '6s/^1\t/7501\t/' -e '7s/^-1\t/100\t/' $R/$v/infil/orblibbox.in; sed -n 6,7p $R/$v/infil/orblibbox.in; done
$W/../ENV_mkl/bin/python - <<'EOF'
import re
p='/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/stretch/roundoff/B/datfil/beginbox.dat'
L=open(p).read().split('\n'); n=0
for i in range(1, len(L)):
    toks=list(re.finditer(r'\S+', L[i]))
    if len(toks) < 6: continue
    s=L[i]
    for m in reversed(toks[3:6]):
        new='%.10E' % (float(m.group())*(1+1e-9)); assert len(new)==len(m.group()), (m.group(), new)
        s=s[:m.start()]+new+s[m.end():]
    L[i]=s; n+=1
open(p,'w').write('\n'.join(L)); print('perturbed', n)
EOF
diff <(sed -n 2p $R/A/datfil/beginbox.dat) <(sed -n 2p $R/B/datfil/beginbox.dat)
for v in A B C; do (cd $R/$v && date +%s > t0; nice -n 10 $EXE < infil/orblibbox.in > orblibbox.log 2>&1; r=$?; date +%s > t1; (exit $r); echo "$v exit $?") & done; wait
echo RODONE
