#!/usr/bin/env python
"""Read-only bookkeeping audit of the dr4std/grid all_models.ecsv (pipeline/I-O layer).

Checks, per row: directory uniqueness, NaN fixed parameters, table chi2 vs the
orbit_weights.ecsv header (+ chi2_ext_added), orblib_parset.md5 vs a hash
recomputed from the row (same recipe as LegacyOrbitLibrary._orblib_parset_hash),
qgrid size_ql (16 = full moments, 1 = qgrid_light_only), chunk layout from the
infil/*.in names, and done-markers. Writes nothing except its JSON output.

usage: python check_bookkeeping.py GRID_OUTPUT_DIR OUT_JSON
"""
import bz2, glob, hashlib, json, os, re, struct, sys
import numpy as np
from astropy.table import Table

out_dir, out_json = sys.argv[1], sys.argv[2]
t = Table.read(os.path.join(out_dir, 'all_models.ecsv'))
mdir = os.path.join(out_dir, 'models')
# orblib parameters = every parameter column except ml and the chi2_ext one (a-vesc)
par_cols = [c for c in t.colnames[:t.colnames.index('chi2')]]
orb_pars = [c for c in par_cols if c not in ('ml', 'a-vesc')]

def meta_chi2(path):
    out = {}
    with open(path) as f:
        for line in f:
            if not line.startswith('#'):
                break
            m = re.match(r'#\s+-\s+\{(chi2_tot|chi2_kin|chi2_kinmap):\s*([^}]+)\}', line)
            if m:
                v = m.group(2).strip()
                out[m.group(1)] = float('nan') if v.lower() in ('.nan', 'nan') else float(v)
    return out

def qgrid_header(datfil, root):
    for name in (f'{root}_qgrid.dat', f'{root}_qgrid.dat.bz2'):
        p = os.path.join(datfil, name)
        if os.path.isfile(p):
            op = bz2.open if p.endswith('.bz2') else open
            with op(p, 'rb') as f:
                buf = f.read(256)
            recs, pos = [], 0
            for _ in range(2):
                n = struct.unpack_from('<i', buf, pos)[0]
                recs.append(struct.unpack_from(f'<{n//4}i', buf, pos + 4))
                pos += 8 + n
            return name, recs
    return None, None

rows, dirs_seen = [], {}
for i, r in enumerate(t):
    d = r['directory']
    rec = {'row': i, 'iter': int(r['which_iter']), 'dir': d,
           'all_done': bool(r['all_done']), 'orblib_done': bool(r['orblib_done']),
           'weights_done': bool(r['weights_done'])}
    rec['nan_pars'] = [c for c in par_cols if not np.isfinite(r[c])]
    dirs_seen.setdefault(d, []).append(i)
    if d:
        noml = d[:d[:-1].rindex('/') + 1]
        datfil = os.path.join(mdir, noml, 'datfil')
        w = os.path.join(mdir, d, 'orbit_weights.ecsv')
        rec['has_weights'] = os.path.isfile(w)
        if rec['has_weights']:
            m = meta_chi2(w)
            ext = float(r['chi2_ext_added']) if np.isfinite(r['chi2_ext_added']) else 0.0
            for k_tab, k_meta in (('chi2', 'chi2_tot'), ('kinchi2', 'chi2_kin'), ('kinmapchi2', 'chi2_kinmap')):
                if k_meta in m:
                    rec[f'd_{k_tab}'] = float(np.nan_to_num(float(r[k_tab]) - (m[k_meta] + ext), nan=0.0)) if np.isnan(m[k_meta]) == np.isnan(float(r[k_tab])) else float('inf')
                    rec[f'ratio_{k_tab}'] = float(r[k_tab]) / (m[k_meta] + ext) if (m[k_meta] + ext) else None
        for mk in ('tube_box_done', 'tube_done', 'box_done', 'building.lock'):
            rec[mk] = os.path.isfile(os.path.join(datfil, mk))
        h = os.path.join(datfil, 'orblib_parset.md5')
        items = sorted((n, float(r[n])) for n in orb_pars)
        rec['md5_expected'] = hashlib.md5(repr(items).encode()).hexdigest()
        rec['md5_disk'] = open(h).read().strip() if os.path.isfile(h) else None
        rec['md5_ok'] = rec['md5_disk'] == rec['md5_expected']
        ins = [os.path.basename(p) for p in glob.glob(os.path.join(mdir, noml, 'infil', 'orblib*_c*.in'))]
        tags = {}
        for n in ins:
            mm = re.match(r'(orblibbox|orblib)(_p\d+)_c(\d+)\.in', n)
            if mm:
                tags.setdefault((mm.group(1), mm.group(2)), 0)
                tags[(mm.group(1), mm.group(2))] += 1
        rec['chunk_layouts'] = sorted(f'{k[0]}{k[1]}:{v}' for k, v in tags.items())
        name, recs = qgrid_header(datfil, 'orblib')
        rec['qgrid_file'] = name
        rec['qgrid_hdr'] = [list(x) for x in recs] if recs else None
        rec['plain_dat'] = sorted(os.path.basename(p) for p in glob.glob(os.path.join(datfil, '*.dat'))
                                  if os.path.basename(p) not in ('begin.dat', 'beginbox.dat'))
    rows.append(rec)

dups = {d: ix for d, ix in dirs_seen.items() if len(ix) > 1}
pv = np.array([[float(r[c]) for c in par_cols] for r in t])
dup_pars = []
for i in range(len(pv)):
    for j in range(i):
        if np.allclose(pv[i], pv[j], equal_nan=True):
            dup_pars.append((j, i))
summ = {
    'n_rows': len(t), 'par_cols': par_cols, 'orb_pars': orb_pars,
    'duplicate_directories': dups, 'duplicate_parameter_rows': dup_pars,
    'rows_nan_pars': [x['row'] for x in rows if x['nan_pars']],
    'rows_not_all_done': [(x['row'], x['dir'], x.get('tube_box_done'), x.get('has_weights')) for x in rows if not x['all_done']],
    'rows_md5_mismatch': [(x['row'], x['dir'], x.get('md5_disk')) for x in rows if x['dir'] and not x.get('md5_ok')],
    'max_abs_d_kinchi2': max((abs(x['d_kinchi2']) for x in rows if 'd_kinchi2' in x), default=None),
    'rows_kinchi2_mismatch': [(x['row'], x['d_kinchi2'], x['ratio_kinchi2']) for x in rows if 'd_kinchi2' in x and abs(x['d_kinchi2']) > 1e-3 * max(1.0, abs(float(t['kinchi2'][x['row']])))],
    'chi2_ext_added_values': sorted(set(float(v) for v in t['chi2_ext_added'] if np.isfinite(v))) + (['nan'] if np.any(~np.isfinite(t['chi2_ext_added'])) else []),
    'stale_locks': [x['dir'] for x in rows if x.get('building.lock')],
    'size_ql_by_iter': {},
    'layout_by_iter': {},
    'plain_dat_left': [(x['row'], x['plain_dat']) for x in rows if x.get('plain_dat')],
}
for x in rows:
    if x.get('qgrid_hdr'):
        summ['size_ql_by_iter'].setdefault(x['iter'], set()).add(x['qgrid_hdr'][1][0] if len(x['qgrid_hdr']) > 1 else None)
    summ['layout_by_iter'].setdefault(x['iter'], set()).add(';'.join(x.get('chunk_layouts', [])).replace('_p', '').__len__() and ';'.join(sorted(set(re.sub(r'_p\d+', '', s) for s in x.get('chunk_layouts', [])))))
summ['size_ql_by_iter'] = {k: sorted(map(str, v)) for k, v in summ['size_ql_by_iter'].items()}
summ['layout_by_iter'] = {k: sorted(map(str, v)) for k, v in summ['layout_by_iter'].items()}
json.dump({'summary': summ, 'rows': rows}, open(out_json, 'w'), indent=1, default=str)
print(json.dumps(summ, indent=1, default=str))
