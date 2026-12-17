import numpy as np
from astropy.table import Table
O='/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid/NGC5139_output/'
cur=Table.read(O+'all_models.ecsv')
cols=['m-bh','mscale-sbh','rscale-sbh','q-stars','p-stars','u-stars','ml']
for bak,lo,hi in (('all_models.ecsv.bak_pre_turbo_52done',52,62),('all_models_r1_18done_backup.ecsv',18,27)):
    b=Table.read(O+bak, format='ascii.ecsv')
    print('==',bak)
    for i in range(lo,hi):
        rb=b[i]; same=[j for j in range(len(cur)) if np.allclose([float(cur[j][c]) for c in cols],[float(rb[c]) for c in cols])]
        print(i, 'iter',rb['which_iter'], repr(rb['directory']), 'all_done',rb['all_done'], '-> current rows with same params', same, [str(cur[j]['directory']) for j in same])
