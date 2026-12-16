import re, shutil, sys, os, math
W='/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat'; S1='/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/stretch/s1/NGC5139_output/models/orblib_001_001'; G='/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/stretch/gold/NGC5139_output/models/orblib_007_012'; R=W+'/stretch/roundoff2/'
kD=1+1e-6; SD=math.sqrt(kD)
def fmt_like(tok, val):
    new='%.10E' % val; assert len(new)==len(tok), (tok,new); return new
def rewrite(p, scale):  # scale: {col: factor}
    L=open(p).read().split('\n')
    for i in range(1,len(L)):
        toks=list(re.finditer(r'\S+', L[i]))
        if len(toks)<13: continue
        s=L[i]
        for j in sorted(scale, reverse=True):
            m=toks[j]
            if float(m.group())==0: continue
            s=s[:m.start()]+fmt_like(m.group(), float(m.group())*scale[j])+s[m.end():]
        L[i]=s
    open(p,'w').write('\n'.join(L))
for fam, beg, start in (('orblib','begin',7501), ('orblibbox','beginbox',1)):
    for v in 'ABCD':
        d=R+f'{fam}_{v}/'; src=G if v=='C' else S1
        os.makedirs(d+'datfil'); shutil.copytree(src+'/infil', d+'infil'); shutil.copy(src+f'/datfil/{beg}.dat', d+'datfil/')
        inf=d+f'infil/{fam}.in'; L=open(inf).read().split('\n')
        L[5]=re.sub(r'^1\t', f'{start}\t', L[5]); L[6]=re.sub(r'^-1\t', '100\t', L[6]); open(inf,'w').write('\n'.join(L))
        assert L[5].startswith(str(start)) and L[6].startswith('100'), (L[5],L[6])
        if v=='B': rewrite(d+f'datfil/{beg}.dat', {3:1+1e-9, 4:1+1e-9, 5:1+1e-9})
        if v=='D':
            rewrite(d+f'datfil/{beg}.dat', {6:SD, 7:SD, 8:SD, 10:1/SD, 11:SD})
            for f, ln in (('parameters_pot.in',(25,26)), ('parameters_lum.in',(14,15))):
                P=d+'infil/'+f; L=open(P).read().split('\n')
                for i in ln: L[i]=repr(float(L[i].strip())*kD)
                open(P,'w').write('\n'.join(L))
print('setup ok')
