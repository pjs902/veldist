import json,glob
out=[]
for f in glob.glob('/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid_v4_exact/cored_output/models/w3c_sp_bh*/exact_ll_result.json')+glob.glob('/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid_v4_exact/compact_output/models/w5*k_r10_m55_ml220_bh*/exact_ll_result.json'):
    out.append(json.load(open(f))['spec'])
json.dump(out, open('/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid_v4_exact/mocks_dev/spec_calib.json','w'), indent=1); print(len(out))