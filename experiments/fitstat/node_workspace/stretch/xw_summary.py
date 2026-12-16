
import numpy as np
W='/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/stretch/'
for f in sorted(__import__('glob').glob('xw_*.npz')):
    d=np.load(W+f)
    print('==',f)
    for n in ('hst_pm','gaia_pm','veldist'):
        ls,lg=d[n+'_star_l_s'],d[n+'_star_l_g']; ok=(ls<1300)&(lg<1300)
        lap=d[n+'_lap_s'].sum()-d[n+'_lap_g'].sum(); e0=d[n+'_e0_s'].sum()-d[n+'_e0_g'].sum()
        dl=ls-lg; q=np.quantile(lg[ok],[0,.2,.4,.6,.8,.95,1])
        bins=[round(dl[ok&(lg>=q[i])&(lg<q[i+1])].sum(),1) for i in range(6)]
        print(n,'lap',round(lap,1),'e0',round(e0,1),'lap-e0',round(lap-e0,1),'exact common',round(dl[ok].sum(),1),'n floored s/g',int((ls>=1300).sum()),int((lg>=1300).sum()),'by gold quantile',bins)
