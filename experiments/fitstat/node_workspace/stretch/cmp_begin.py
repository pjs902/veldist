
import numpy as np,sys
def rd(f):
    L=open(f).read().split('\n')[1:]
    return np.array([[float(x) for x in l.split()] for l in L if l.strip()])
a=rd(sys.argv[1]); b=rd(sys.argv[2]); print(a.shape,b.shape)
for j in range(a.shape[1]):
    m=(np.abs(b[:,j])>0)
    r=a[m,j]/b[m,j] if m.any() else np.array([np.nan])
    print(j, np.nanmin(r), np.nanmedian(r), np.nanmax(r), np.max(np.abs(a[:,j]-b[:,j])))
