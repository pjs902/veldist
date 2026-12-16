import sys, json, numpy as np
z = np.load(sys.argv[1]); w = z["w_new"]; tot = float(sys.argv[3])
np.savez(sys.argv[2], w_new=w * tot / w.sum())
