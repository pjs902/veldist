"""The one cluster centre every omega Cen analysis uses.

Source: Anderson & van der Marel 2010, ApJ 710, 1032 ("AvdM10"),
13:26:47.24 -47:28:46.45.  merged.parquet's (x, y) origin (15000, 15000) is
exactly this point (centre_audit.py).

BANNED, do not reintroduce: the "kinematic" centre 13:26:47.31 -47:28:51.39
(201.697125, -47.480944), and (201.696991, -47.479569), which is 0.38" off and
was sometimes mislabelled "AvdM10".
"""
from astropy.coordinates import SkyCoord

RA0, DEC0 = 201.696833, -47.479569  # deg
D_KPC = 5.494  # adopted distance (oMEGACat VI / Haberle+25; PLAN G-const); 1 mas/yr = 4.74047*D km/s
CENTRE = SkyCoord(RA0, DEC0, unit="deg", frame="icrs")

if __name__ == "__main__":
    assert abs(CENTRE.dec.deg - DEC0) < 1e-12
    print(CENTRE.to_string("hmsdms"))
