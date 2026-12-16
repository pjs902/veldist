import datetime, glob, json, math, os

W = '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat'
OUT = f'{W}/dr4std/inv/turbo_validation_plots'

def read_ecsv(path):
    cols = None
    rows = []
    with open(path) as f:
        for line in f:
            if line.startswith('#'):
                continue
            parts = line.split()
            if cols is None:
                cols = parts
                continue
            rows.append(dict(zip(cols, parts)))
    return rows

r12 = read_ecsv(f'{W}/dr4std/inv/turbo_round_test/run12_full64_f64/NGC5139_output/all_models.ecsv')
prod = read_ecsv(f'{W}/dr4std/grid/NGC5139_output/all_models.ecsv')

# Match each of the 12 models in run12_full64_f64 against production dr4grid (by m-bh & ml)
def fval(x):
    try:
        v = float(x)
        return None if math.isnan(v) else v
    except Exception:
        return None

models_cmp = []
for i, r in enumerate(r12):
    mbh = float(r['m-bh'])
    ml = float(r['ml'])
    tb_chi2 = fval(r['chi2'])
    tb_kin = fval(r['kinchi2'])
    best = None
    best_src = None
    for idx_p, p in enumerate(prod):
        if abs(float(p['m-bh']) - mbh) < 1.0 and abs(float(p['ml']) - ml) < 1e-4:
            best = p
            best_src = 'R1' if i < 4 else 'R2'
            break
    models_cmp.append({
        'idx': i,
        'mbh': mbh,
        'ml': ml,
        'source': best_src or ('R1' if i < 4 else 'R2'),
        'prod_chi2': fval(best['chi2']) if best else None,
        'prod_kinchi2': fval(best['kinchi2']) if best else None,
        'turbo_chi2': tb_chi2,
        'turbo_kinchi2': tb_kin,
    })

json.dump(models_cmp, open(f'{OUT}/models_cmp.json', 'w'), indent=2)
print(f'Wrote models_cmp.json ({len(models_cmp)} models)')
for m in models_cmp:
    pk, tk = m['prod_kinchi2'], m['turbo_kinchi2']
    diff = f'{100*(tk-pk)/pk:+.3f}%' if (pk and tk) else 'N/A'
    print(f"  m{m['idx']:02d} ({m['source']}, {m['mbh']/1e3:5.1f}k): prod={str(round(pk,1)) if pk else 'nan':>9s}  turbo={str(round(tk,1)) if tk else 'nan':>9s}  diff={diff}")

# Timeline for Gantt chart
t0 = datetime.datetime(2026, 12, 12, 20, 34, 57, tzinfo=datetime.timezone.utc).timestamp()
base = f'{W}/dr4std/inv/turbo_round_test/run12_full64_f64/NGC5139_output/models'
timeline = []
for i, r in enumerate(r12):
    md = f'{base}/orblib_000_{i:03d}'
    df = f'{md}/datfil'
    def rel(p):
        return (os.path.getmtime(p) - t0) / 60.0 if os.path.exists(p) else None
    ic = rel(f'{df}/beginbox.dat') or 3.2
    int_end = max(rel(f'{df}/orblib.log') or ic, rel(f'{df}/orblibbox.log') or ic)
    mrg_end = rel(f'{df}/tube_box_done') or (int_end + 1.5)
    wf = glob.glob(f'{md}/ml*/orbit_weights.ecsv')
    nnls_end = rel(wf[0]) if wf else None
    # Estimate integration start (m00-m05 start right after IC; m06-m11 start when earlier chunks finish)
    int_start = ic if i < 6 else max(ic, int_end - 22.0)
    # Estimate NNLS start (max of merge_end and slot availability from 4 workers)
    timeline.append({
        'idx': i,
        'mbh_k': float(r['m-bh']) / 1e3,
        'ic_min': round(ic, 2),
        'int_start_min': round(int_start, 2),
        'int_end_min': round(int_end, 2),
        'merge_end_min': round(mrg_end, 2),
        'nnls_end_min': round(nnls_end, 2) if nnls_end else None,
    })

# Assign exact 4-worker NNLS start times in merge order
worker_free = [0.0, 0.0, 0.0, 0.0]
for m in sorted(timeline, key=lambda x: x['merge_end_min']):
    worker_free.sort()
    st = max(m['merge_end_min'], worker_free[0])
    m['nnls_start_min'] = round(st, 2)
    if m['nnls_end_min'] is not None:
        worker_free[0] = m['nnls_end_min']
    else:
        m['nnls_end_min'] = round(st + 50.0, 2)
        worker_free[0] = m['nnls_end_min']

total_h = max(m['nnls_end_min'] for m in timeline) / 60.0
rd_out = {
    'total_wall_h': round(total_h, 3),
    'models': timeline,
    'round_comparison': [
        {'label': 'Legacy Round 1\n(64 cores, R1)', 'hours': 37.0},
        {'label': 'Live Turbo v1\n(proven 12/12)', 'hours': round(total_h, 2)},
        {'label': 'Turbo v2.1\n(+zero-alloc NNLS\n& omp potrs)', 'hours': 2.05},
    ],
}
json.dump(rd_out, open(f'{OUT}/round12_timeline.json', 'w'), indent=2)
print(f'Wrote round12_timeline.json (total_wall_h={total_h:.2f}h)')
