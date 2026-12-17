#!/usr/bin/env python
"""Compare T4 runs with each other and with the production row (pipeline/I-O audit).

usage: python t4_compare.py PROD_OUTPUT_DIR RUN_DIR [RUN_DIR ...]
For each run: kinchi2/chi2 (table) and SHA-256 of every decompressed stream,
begin.dat/beginbox.dat, orbclass, vs the production library of the source row.
"""
import glob, hashlib, json, os, shutil, subprocess, sys
from astropy.table import Table

prod_out, runs = sys.argv[1], sys.argv[2:]
BZ = shutil.which('lbzip2') or 'bzip2'

def sha_stream(p):
    if p.endswith('.bz2'):
        out = subprocess.run(f'{BZ} -dc {p} | sha256sum', shell=True, capture_output=True, text=True, check=True)
        return out.stdout.split()[0]
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 24), b''):
            h.update(blk)
    return h.hexdigest()

def lib_shas(datfil):
    res = {}
    for root in ('orblib', 'orblibbox'):
        for kind in ('qgrid', 'losvd_hist', 'pm_hist'):
            for suf in ('.dat', '.dat.bz2'):
                p = os.path.join(datfil, f'{root}_{kind}{suf}')
                if os.path.isfile(p):
                    res[f'{root}_{kind}'] = sha_stream(p)
                    break
        res[f'{root}.dat_orbclass.out'] = sha_stream(os.path.join(datfil, f'{root}.dat_orbclass.out'))
    for b in ('begin.dat', 'beginbox.dat'):
        res[b] = sha_stream(os.path.join(datfil, b))
    return res

report = {}
row, prod_dir, prod_kin = open(os.path.join(runs[0], 'source_row.txt')).read().split()
pnoml = prod_dir[:prod_dir[:-1].rindex('/') + 1]
report['production'] = {'dir': prod_dir, 'kinchi2': float(prod_kin),
                        'shas': lib_shas(os.path.join(prod_out, 'models', pnoml, 'datfil'))}
for rd in runs:
    t = Table.read(os.path.join(rd, 'all_models.ecsv'))
    d = str(t['directory'][0]); noml = d[:d[:-1].rindex('/') + 1]
    s = lib_shas(os.path.join(rd, 'models', noml, 'datfil'))
    report[rd] = {'kinchi2': float(t['kinchi2'][0]), 'chi2': float(t['chi2'][0]),
                  'd_kinchi2_vs_prod': float(t['kinchi2'][0]) - float(prod_kin),
                  'stream_equal_to_prod': {k: s[k] == report['production']['shas'].get(k) for k in s},
                  'shas': s}
json.dump(report, open(os.path.join(os.path.dirname(runs[0].rstrip('/')), 't4_compare.json'), 'w'), indent=1)
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'shas'} for k, v in report.items()}, indent=1))
