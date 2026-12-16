import numpy as np, ast
W='/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/'
def s(p): return ast.literal_eval(str(np.load(W+p, allow_pickle=True)['sets_new']))
P={'s1':'stretch/s1/result.npz','s1rep':'noise/s1rep/result.npz','gold':'stretch/gold/result.npz','goldrep':'noise/goldrep/result.npz','str276lvm':'stretch/ml2.76_lvm/result.npz'}
S={}
for k,p in P.items():
    try: S[k]=s(p)
    except Exception as e: print(k,'ERR',e)
for k,v in S.items(): print(k, {a:round(float(b),1) for a,b in v.items()})
for a,b in (('s1rep','s1'),('goldrep','gold'),('str276lvm','gold'),('str276lvm','goldrep')):
    if a in S and b in S:
        d={k:round(float(S[a][k]-S[b][k]),1) for k in S[b]}; print(a,'-',b,d,'kin',round(sum(v for k,v in d.items() if k!='mass'),1))
