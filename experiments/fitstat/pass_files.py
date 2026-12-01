"""Split a regrid_one result with w_pass into one RESULT-like file per pass (w_new = that pass's weights,
sets_new empty) for hst_split.py.   python pass_files.py RESULT.npz OUT_PREFIX  ->  OUT_PREFIX_p{k}.npz"""
import sys
import numpy as np
R = np.load(sys.argv[1])
for k, w in enumerate(R["w_pass"]):
    np.savez(f"{sys.argv[2]}_p{k + 1}.npz", directory=R["directory"], w_new=w, sets_new="{}")
    print(k + 1, w.sum())
