#!/usr/bin/env python
"""End-to-end reproduction + chunk-layout sensitivity of one production model (pipeline/I-O audit, test T4).

Builds a one-row DYNAMITE run in OUT_ROOT/NAME/ from the production config and
all_models.ecsv (row ROW, default = best kinchi2 among which_iter >= 6), with
the chunk layout overridden, and runs PooledModelIterator.run_iteration exactly
as dr4std/inference/active_gp_inference.py does (fresh subprocess, no-op
generator). Writes nothing outside OUT_ROOT/NAME/.

usage: python t4_layout_run.py PROD_CONFIG PROD_ALL_MODELS OUT_ROOT NAME BOX TUBE WEIGHTS [ROW]
  WEIGHTS: mild_graded | energy_graded | none
"""
import os, subprocess, sys
import numpy as np, yaml
from astropy.table import Table

cfg_src, prod_tab, out_root, name, box, tube, weights = sys.argv[1:8]
row = int(sys.argv[8]) if len(sys.argv) > 8 else None
out = os.path.join(out_root, name) + '/'
os.makedirs(out, exist_ok=True)
c = yaml.safe_load(open(cfg_src))
c['io_settings']['output_directory'] = out
mp = c['multiprocessing_settings']
mp.update(total_cores=32, orblib_workers=32, ncpus_weights=1,
          orblib_box_chunks=int(box), orblib_tube_chunks=int(tube),
          orblib_box_chunk_weights=None if weights == 'none' else weights)
cfg = os.path.join(out, 'config.yaml')
yaml.safe_dump(c, open(cfg, 'w'), sort_keys=False)
t = Table.read(prod_tab)
if row is None:
    ok = np.where(np.asarray(t['which_iter']) >= 6)[0]
    row = int(ok[np.argmin(np.asarray(t['kinchi2'])[ok])])
r = t[[row]]
prod_dir, prod_kin = str(r['directory'][0]), float(r['kinchi2'][0])
for col in ('chi2', 'kinchi2', 'kinmapchi2', 'chi2_ext_added'):
    r[col] = np.nan
for col in ('orblib_done', 'weights_done', 'all_done'):
    r[col] = False
r['which_iter'] = 0
r['directory'] = ''
r['directory'] = r['directory'].astype('U92')
tab_path = os.path.join(out, c['io_settings']['all_models_file'])
if not os.path.isfile(tab_path):
    r.write(tab_path, format='ascii.ecsv', overwrite=True)
open(os.path.join(out, 'source_row.txt'), 'w').write(f'{row} {prod_dir} {prod_kin!r}\n')
code = (
    "import logging, dynamite as dyn\n"
    "class _NoOp:\n"
    "    status = {'stop': False}\n"
    "    def generate(self, current_models=None): return\n"
    f"c = dyn.config_reader.Configuration({cfg!r}, reset_logging=False, reset_existing_output=False)\n"
    "mi = dyn.model_iterator.PooledModelIterator(config=c, par_generator=_NoOp(), do_dummy_run=False)\n"
    "mi.run_iteration()\n"
)
env = dict(os.environ, OMP_NUM_THREADS='16', MKL_NUM_THREADS='16', OPENBLAS_NUM_THREADS='1')
subprocess.run([sys.executable, '-u', '-c', code], env=env, check=True, cwd=out)
print('done', name, 'source row', row, prod_dir, 'prod kinchi2', prod_kin)
