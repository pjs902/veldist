#!/usr/bin/env python
"""qgrid_light_only exactness (pipeline/I-O audit, test T2).

Integrates the same orbits with the production executable twice, with and without
DYNAMITE_QGRID_LIGHT_ONLY=1, and checks that the light-only density (size_ql=1)
is bit-identical to component 0 (density) of the full 16-moment qgrid, orbit by
orbit, and that the orbit-type record and every other stream are identical.

usage: python qgrid_light_test.py SRC_MODEL_DIR WORK_DIR EXE START N [family]
Reads SRC_MODEL_DIR only; writes only under WORK_DIR.
"""
import glob, hashlib, os, shutil, struct, subprocess, sys
import numpy as np

src, work, exe = sys.argv[1:4]
start, n = int(sys.argv[4]), int(sys.argv[5])
fam = sys.argv[6] if len(sys.argv) > 6 else 'orblib'
os.makedirs(os.path.join(work, 'infil'), exist_ok=True)
os.makedirs(os.path.join(work, 'datfil'), exist_ok=True)
for p in glob.glob(os.path.join(src, 'infil', '*')):
    if '_c' in os.path.basename(p) and '_p' in os.path.basename(p):
        continue
    shutil.copy(p, os.path.join(work, 'infil'))
for b in ('begin.dat', 'beginbox.dat'):
    if not os.path.isfile(os.path.join(work, 'datfil', b)):
        shutil.copy(os.path.join(src, 'datfil', b), os.path.join(work, 'datfil', b))
for g in ('interpolgrid_v3', 'interpolgrid'):
    if os.path.isfile(os.path.join(src, g)) and not os.path.isfile(os.path.join(work, g)):
        shutil.copy(os.path.join(src, g), os.path.join(work, g))
base = open(os.path.join(work, 'infil', f'{fam}.in')).read().split('\n')
KINDS = ('qgrid', 'losvd_hist', 'pm_hist')

def run(tag, light):
    out = []
    for ln in base:
        if '[starting orbit]' in ln:
            ln = f'{start}\t[starting orbit]'
        elif '[orbits to integrate' in ln:
            ln = f'{n}\t[orbits to integrate; -1 --> all orbits]'
        for k in KINDS:
            ln = ln.replace(f'"datfil/{fam}_{k}.dat"', f'"datfil/{fam}{tag}_{k}.dat"')
        ln = ln.replace(f'"datfil/{fam}.dat_orbclass.out"', f'"datfil/{fam}{tag}.dat_orbclass.out"')
        out.append(ln)
    for f in glob.glob(os.path.join(work, 'datfil', f'{fam}{tag}*')):
        os.remove(f)
    p = os.path.join(work, 'infil', f'{fam}{tag}.in')
    open(p, 'w').write('\n'.join(out))
    env = dict(os.environ, OMP_NUM_THREADS='1')
    env.pop('DYNAMITE_QGRID_LIGHT_ONLY', None)
    if light:
        env['DYNAMITE_QGRID_LIGHT_ONLY'] = '1'
    with open(p, 'rb') as fi, open(os.path.join(work, f'{fam}{tag}.log'), 'wb') as fo:
        rc = subprocess.run([exe], stdin=fi, stdout=fo, stderr=subprocess.STDOUT, cwd=work, env=env).returncode
    assert rc == 0, f'{tag} exit {rc}'

def records(path):
    b = open(path, 'rb').read()
    pos, out = 0, []
    while pos < len(b):
        k = struct.unpack_from('<i', b, pos)[0]
        out.append(b[pos + 4:pos + 4 + k])
        assert struct.unpack_from('<i', b, pos + 4 + k)[0] == k
        pos += 8 + k
    return out

run('_full', False)
run('_light', True)
rf = records(os.path.join(work, 'datfil', f'{fam}_full_qgrid.dat'))
rl = records(os.path.join(work, 'datfil', f'{fam}_light_qgrid.dat'))
# header: rec0 = (norb, nE, nI2, nI3, dith); rec1 = (size_ql, nph, nth, nr); rec2..4 = bin edges
hf, hl = struct.unpack('<4i', rf[1]), struct.unpack('<4i', rl[1])
print('size_ql full/light:', hf[0], hl[0])
assert rf[0] == rl[0] and rf[2:5] == rl[2:5] and hf[1:] == hl[1:]
nhead = 5
body_f, body_l = rf[nhead:-1], rl[nhead:-1]
assert len(body_f) == len(body_l) == 3 * n, (len(body_f), len(body_l))
max_diff, all_eq = 0.0, True
for o in range(n):
    a, b, c = body_f[3 * o:3 * o + 3]
    a2, b2, c2 = body_l[3 * o:3 * o + 3]
    assert a == a2 and b == b2, f'orbit {o}: id/orbtype records differ'
    full = np.frombuffer(c, dtype='<f8').reshape(-1, hf[0])[:, 0]
    light = np.frombuffer(c2, dtype='<f8')
    eq = np.array_equal(full.view(np.uint64), light.view(np.uint64))
    all_eq &= eq
    max_diff = max(max_diff, float(np.max(np.abs(full - light))))
print('density bit-identical for all', n, 'orbits:', all_eq, 'max|diff|', max_diff)
for k in ('losvd_hist', 'pm_hist'):
    s = [hashlib.sha256(open(os.path.join(work, 'datfil', f'{fam}{t}_{k}.dat'), 'rb').read()).hexdigest() for t in ('_full', '_light')]
    print(k, 'identical:', s[0] == s[1])
