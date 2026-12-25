
import json,numpy as np
S='/private/tmp/claude-397689092/s/737329595387/scratchpad/imbh03'
for d in ['pocomc_336_rs1_kin','pocomc_336_free_g26']:
    s=json.load(open(f'{S}/{d}/pocomc_summary.json'))
    print(d, 'fixed_rscale',s.get('fixed_rscale_sbh'),'ymin',s['y_min'],'logZ',s['logZ'], 'esc', s.get('escape_soft'))
    for k,v in s['params'].items(): print('  ',k,[round(x,3) for x in v['mean_gp_q16_50_84']],[round(x,3) for x in v['marg_gp_q16_50_84']])
z=np.load(f'{S}/pocomc_336_free_kin/pocomc_posterior.npz',allow_pickle=True)
print({k:z[k].shape for k in z.files})
