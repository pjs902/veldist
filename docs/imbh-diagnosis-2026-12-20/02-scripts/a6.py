
import numpy as np
from astropy.table import Table
t=Table.read('/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/pack_v2_gg_floor/veldist_kinematics.ecsv')
R=np.hypot(t['xbin'],t['ybin']); o=np.argsort(R)
h=np.array([t[f'losvd_{i}'] for i in range(21)]).T; e=np.array([t[f'dlosvd_{i}'] for i in range(21)]).T
c=np.array([(h[:,j]/e[:,j])**2 for j in (0,20)]).sum(0)
print('R  sigma  edge mass(0+20)  chi2_edge  ')
for i in o[:12]: print(f"{R[i]:6.1f} {t['sigma'][i]:6.2f} {h[i,0]+h[i,20]:.4f} {c[i]:.2f}")
print('total chi2 from forced-zero edge bins, all 166:',c.sum().round(2),' R<15:',c[R<15].sum().round(2), 'n R<15', (R<15).sum())
print('MUSE: Napertures with R<15', (R<15).sum(), 'R<30',(R<30).sum())
