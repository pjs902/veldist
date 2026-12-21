#!/usr/bin/env python3
"""Local helper (doc 17): per-star photometry and PSF-fit quality, row-aligned with astrometry.fits.
F606W is Haeberle+24's verification filter (QFIT, neighbour-flux ratio o, radial excess rx); F814W kept for reference.
Copy OUT.npz to $W/dr4std/imbh_diag/hybrid/phot_qual.npz. Usage: make_phot.py OUT.npz"""
import sys

import numpy as np
from astropy.table import Table

P = "/Users/pesmith/research/omegaCen/oMEGACat/HST/fits/"
nat = lambda x: np.asarray(x).astype(np.asarray(x).dtype.newbyteorder("="))  # noqa: E731
t6 = Table.read(P + "F606W_photometry.fits", memmap=True)
t8 = Table.read(P + "F814W_photometry.fits", memmap=True)
assert np.array_equal(nat(t6["ID"]), nat(t8["ID"]))
np.savez(sys.argv[1], ID=nat(t6["ID"]).astype("i8"), mag606=nat(t6["corrected_mag"]).astype("f8"),
         mag814=nat(t8["corrected_mag"]).astype("f8"), qfit606=nat(t6["qfit_weighted_mean"]).astype("f4"),
         o606=nat(t6["o_weighted_mean"]).astype("f4"), rx606=nat(t6["rx_weighted_mean"]).astype("f4"))
print(len(t6), "rows; finite F606W:", int(np.isfinite(nat(t6["corrected_mag"])).sum()))
