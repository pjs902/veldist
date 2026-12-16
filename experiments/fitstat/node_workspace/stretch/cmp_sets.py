import numpy as np, ast
W='/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/stretch/'
g=ast.literal_eval(str(np.load(W+'gold/result.npz',allow_pickle=True)['sets_new']))
for d in ('ml2.76','ml2.76_lvm'):
    s=ast.literal_eval(str(np.load(W+d+'/result.npz',allow_pickle=True)['sets_new']))
    print(d, {k: round(s[k]-g[k],1) for k in g}, 'kin diff', round(sum(s[k]-g[k] for k in g if k!='mass'),1))
print('gold', {k: round(v,1) for k,v in g.items()})
