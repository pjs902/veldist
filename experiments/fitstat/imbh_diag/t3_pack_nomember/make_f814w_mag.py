#!/usr/bin/env python3
"""Extract (ID, F814W_corrected_mag) from the merged catalogue; run locally (needs pyarrow), copy the npz to the node.
Row order is that of astrometry.fits (build_t3_pack.py asserts the IDs match). Usage: make_f814w_mag.py OUT.npz"""
import sys

import numpy as np
import pandas as pd

P = "/Users/pesmith/research/omegaCen/dynamite_dataprep/merged.parquet"
df = pd.read_parquet(P, columns=["ID", "F814W_corrected_mag", "selection_hq_astrometry",
                                 "selection_hq_astrometry_and_membership"])
np.savez(sys.argv[1], ID=df["ID"].fillna(-1).to_numpy("i8"), mag=df["F814W_corrected_mag"].to_numpy("f8"),
         q=(df["selection_hq_astrometry"].fillna(0) == 1).to_numpy(),
         hq=(df["selection_hq_astrometry_and_membership"].fillna(0) == 1).to_numpy())
print(len(df), "rows; finite mag:", int(np.isfinite(df["F814W_corrected_mag"]).sum()))
