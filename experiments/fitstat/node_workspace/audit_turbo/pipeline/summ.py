import json; d=json.load(open('/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/audit_turbo/pipeline/bookkeeping_result.json')); s=d['summary']
print({k:s[k] for k in ('max_abs_d_kinchi2','rows_kinchi2_mismatch','rows_md5_mismatch','rows_not_all_done')})
r=d['rows']; print('n with d_kinchi2', sum('d_kinchi2' in x for x in r), 'max|d_chi2|', max(abs(x.get('d_chi2',0)) for x in r))
print('md5_ok count', sum(bool(x.get('md5_ok')) for x in r), 'tube_box_done', sum(bool(x.get('tube_box_done')) for x in r), 'has_weights', sum(bool(x.get('has_weights')) for x in r))