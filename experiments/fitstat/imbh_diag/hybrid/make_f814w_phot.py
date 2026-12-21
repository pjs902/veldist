#!/usr/bin/env python3
"""Local helper: (ID, F814W corrected_mag) row-aligned with astrometry.fits, as doc 16 used. Copy the npz to
$W/dr4std/imbh_diag/hybrid/f814w_phot.npz. Usage: make_f814w_phot.py OUT.npz"""
import sys

import numpy as np
from astropy.table import Table

P = "/Users/pesmith/research/omegaCen/oMEGACat/HST/fits/"
nat = lambda x: np.asarray(x).astype(np.asarray(x).dtype.newbyteorder("="))  # noqa: E731
t8 = Table.read(P + "F814W_photometry.fits", memmap=True)
np.savez(sys.argv[1], ID=nat(t8["ID"]).astype("i8"), mag=nat(t8["corrected_mag"]).astype("f8"))
print(len(t8), "rows; finite mag:", int(np.isfinite(nat(t8["corrected_mag"])).sum()))
