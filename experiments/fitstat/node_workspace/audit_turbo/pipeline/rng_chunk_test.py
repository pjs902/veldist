#!/usr/bin/env python
"""Chunk-invariance test of the orbit-integration executable (pipeline/I-O audit, test T1).

Integrates the same contiguous orbit range of one production model twice with the
same executable: once as a single process (monolithic) and once split into K
contiguous chunks (separate processes, as PooledModelIterator does), merges the
chunks with the production orblib_chunks.merge_files, and compares SHA-256 of
every stream. Repeats with the LVM PSF (psf 3 in orblib.in) at its production
value (1.0 arcsec) and at 0.

Expectation if per-orbit seeding is intact: IDENTICAL in both PSF settings.
Audit hypothesis: the new random_gauss (saved xoshiro state + 65,536-entry pool,
legacy_fortran/orblib_f_new_mirror.f90:105-146, commit ab3d782) is not re-seeded
per orbit, so with PSF>0 chunked != monolithic; with PSF=0 they should agree.

usage: python rng_chunk_test.py SRC_MODEL_DIR WORK_DIR EXE DYNAMITE_ROOT START N K [family]
  family = orblib (tubes, default) or orblibbox
Reads SRC_MODEL_DIR only (copies inputs); writes only under WORK_DIR.
"""
import glob, hashlib, json, os, re, shutil, subprocess, sys, time

src, work, exe, dynroot = sys.argv[1:5]
start, n, k = int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7])
fam = sys.argv[8] if len(sys.argv) > 8 else 'orblib'
import types
_pkg = types.ModuleType('dynamite')  # bypass dynamite/__init__ (slow, heavy imports)
_pkg.__path__ = [os.path.join(dynroot, 'dynamite')]
sys.modules['dynamite'] = _pkg
from dynamite import orblib_chunks  # production merge code

os.makedirs(os.path.join(work, 'infil'), exist_ok=True)
os.makedirs(os.path.join(work, 'datfil'), exist_ok=True)
for p in glob.glob(os.path.join(src, 'infil', '*')):
    b = os.path.basename(p)
    if '_p' in b and re.search(r'_p\d+_c\d+\.in$', b):
        continue
    shutil.copy(p, os.path.join(work, 'infil', b))
for b in ('begin.dat', 'beginbox.dat'):
    dst = os.path.join(work, 'datfil', b)
    if not os.path.isfile(dst):
        shutil.copy(os.path.join(src, 'datfil', b), dst)  # copy, never symlink: never touch production
for g in ('interpolgrid_v3', 'interpolgrid'):
    if os.path.isfile(os.path.join(src, g)) and not os.path.isfile(os.path.join(work, g)):
        shutil.copy(os.path.join(src, g), os.path.join(work, g))
base = open(os.path.join(work, 'infil', f'{fam}.in')).read().split('\n')
KINDS = ('qgrid', 'losvd_hist', 'pm_hist')

def write_in(tag, s, num, psf3):
    lines = list(base)
    out = []
    psf_seen = 0
    for ln in lines:
        if '[starting orbit]' in ln:
            ln = f'{s}\t\t\t\t\t\t\t\t[starting orbit]'
        elif '[orbits to integrate' in ln:
            ln = f'{num}\t\t\t\t\t\t\t\t[orbits to integrate; -1 --> all orbits]'
        elif '[weight, sigma of comp 1 of kins psf 3]' in ln:
            ln = f'1.0 {psf3}\t\t\t\t\t\t\t[weight, sigma of comp 1 of kins psf 3]'
            psf_seen += 1
        for kind in KINDS:
            ln = ln.replace(f'"datfil/{fam}_{kind}.dat"', f'"datfil/{fam}{tag}_{kind}.dat"')
        ln = ln.replace(f'"datfil/{fam}.dat_orbclass.out"', f'"datfil/{fam}{tag}.dat_orbclass.out"')
        out.append(ln)
    assert psf_seen == 1, 'psf 3 line not found'
    p = os.path.join(work, 'infil', f'{fam}{tag}.in')
    open(p, 'w').write('\n'.join(out))
    return p

def run(tag, s, num, psf3):
    for kind in KINDS:
        for f in glob.glob(os.path.join(work, 'datfil', f'{fam}{tag}_{kind}.dat*')):
            os.remove(f)
    oc = os.path.join(work, 'datfil', f'{fam}{tag}.dat_orbclass.out')
    if os.path.isfile(oc):
        os.remove(oc)
    p = write_in(tag, s, num, psf3)
    env = dict(os.environ, OMP_NUM_THREADS='1', DYNAMITE_QGRID_LIGHT_ONLY='1')
    t0 = time.time()
    with open(p, 'rb') as fin, open(os.path.join(work, f'{fam}{tag}.log'), 'wb') as fo:
        rc = subprocess.run([exe], stdin=fin, stdout=fo, stderr=subprocess.STDOUT, cwd=work, env=env).returncode
    if rc != 0:
        raise SystemExit(f'{tag}: exe exit {rc}, see {work}/{fam}{tag}.log')
    return time.time() - t0

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()

res = {'src': src, 'exe': exe, 'family': fam, 'start': start, 'n': n, 'k': k, 'cases': {}}
sizes = [n // k + (1 if i < n % k else 0) for i in range(k)]
for psf3 in ('1.0', '0.0'):
    ptag = 'psf1' if psf3 == '1.0' else 'psf0'
    case = {}
    case['t_mono_s'] = run(f'_{ptag}_mono', start, n, psf3)
    tags, s = [], start
    case['t_chunks_s'] = []
    for i, m in enumerate(sizes):
        tag = f'_{ptag}_c{i}'
        case['t_chunks_s'].append(run(tag, s, m, psf3))
        tags.append(tag)
        s += m
    for kind in KINDS:
        mono = os.path.join(work, 'datfil', f'{fam}_{ptag}_mono_{kind}.dat')
        parts = [os.path.join(work, 'datfil', f'{fam}{t}_{kind}.dat') for t in tags]
        merged = os.path.join(work, 'datfil', f'{fam}_{ptag}_merged_{kind}.dat')
        orblib_chunks.merge_files(parts, merged, kind)
        case[kind] = {'mono_sha': sha(mono), 'merged_sha': sha(merged),
                      'identical': sha(mono) == sha(merged),
                      'bytes': [os.path.getsize(mono), os.path.getsize(merged)]}
    oc_m = open(os.path.join(work, 'datfil', f'{fam}_{ptag}_mono.dat_orbclass.out')).read()
    oc_c = ''.join(open(os.path.join(work, 'datfil', f'{fam}{t}.dat_orbclass.out')).read() for t in tags)
    case['orbclass_identical'] = oc_m == oc_c
    res['cases'][ptag] = case
out = os.path.join(work, f'result_{fam}_{start}_{n}_{k}.json')
json.dump(res, open(out, 'w'), indent=1)
print(json.dumps(res, indent=1))
