#!/usr/bin/env python
"""IC determinism vs OpenMP thread count (pipeline/I-O audit, test T3).

PooledModelIterator Phase 1a (dynamite/model_iterator.py, _prepare_ics_only and
the Pool(n_ic_workers) block) generates action-space initial conditions with
OMP_NUM_THREADS = ic_threads (8 in production), where the legacy flow used the
launch environment. This regenerates datfil/begin.dat + beginbox.dat for one
production model with 1 and with N threads (separate processes, because the
thread count must be set before agama is imported) and compares SHA-256 with
each other and with the production files.

usage: python ic_determinism_test.py SRC_MODEL_DIR WORK_DIR CONFIG_YAML DYNAMITE_ROOT [threads ...]
       (default threads: 1 8). Reads SRC_MODEL_DIR only; writes only under WORK_DIR.
"""
import hashlib, json, os, shutil, subprocess, sys, time

src, work, cfg, dynroot = sys.argv[1:5]
threads = [int(x) for x in sys.argv[5:]] or [1, 8]

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()

CHILD = r'''
import os, sys, time, types, yaml
dynroot, cfg, mod_dir = sys.argv[1:4]
sys.path.insert(0, dynroot)
from dynamite import start_grid  # full package import (start_grid needs physical_system)
settings = yaml.safe_load(open(cfg))["orblib_settings"]
t0 = time.time()
start_grid.write_start_files(settings, mod_dir)
print("wall_s", time.time() - t0)
'''
res = {'src': src, 'production': {}, 'runs': {}}
for fn in ('begin.dat', 'beginbox.dat'):
    res['production'][fn] = sha(os.path.join(src, 'datfil', fn))
for nt in threads:
    d = os.path.join(work, f'omp{nt}')
    os.makedirs(os.path.join(d, 'infil'), exist_ok=True)
    os.makedirs(os.path.join(d, 'datfil'), exist_ok=True)
    shutil.copy(os.path.join(src, 'infil', 'parameters_pot.in'), os.path.join(d, 'infil'))
    env = dict(os.environ, OMP_NUM_THREADS=str(nt), MKL_NUM_THREADS=str(nt))
    out = subprocess.run([sys.executable, '-c', CHILD, dynroot, cfg, d], env=env,
                         capture_output=True, text=True)
    if out.returncode != 0:
        raise SystemExit(out.stdout + out.stderr)
    r = {'stdout_tail': out.stdout[-300:]}
    for fn in ('begin.dat', 'beginbox.dat'):
        r[fn] = sha(os.path.join(d, 'datfil', fn))
        r[fn + '_eq_production'] = r[fn] == res['production'][fn]
    res['runs'][nt] = r
shas = {nt: (r['begin.dat'], r['beginbox.dat']) for nt, r in res['runs'].items()}
res['all_thread_counts_identical'] = len(set(shas.values())) == 1
json.dump(res, open(os.path.join(work, 'ic_result.json'), 'w'), indent=1)
print(json.dumps(res, indent=1))
