"""Shared 3D (oblate, inclination i) deprojection of an MGE for plots 07-08.  Not run directly (python report_3d.py prints the table).

Gaussian-by-Gaussian (Monnet+92, Cappellari 2002): q_int = sqrt(q'^2 - cos^2 i)/sin i, sigma_int = sigma (the projected major-axis
sigma), luminosity L_j = 2 pi I_j sigma_pc^2 q'_j conserved, rho_j(R, z) = L_j / ((2 pi)^1.5 sigma^3 q_int) exp(-(R^2 + z^2/q_int^2)/(2 sigma^2)).
Units: I in Lsun/pc^2 (peak SB of each Gaussian), sigma arcsec -> pc at D = 5.494 kpc, rho in Lsun/pc^3.
"""
import numpy as np
from scipy.optimize import brentq
import fl_common as F

I_DEG = 44.0
D_PC = 5494.0
PC = D_PC * np.pi / 180 / 3600          # pc per arcsec


class Mge3D:
    def __init__(self, name, inc=I_DEG):
        t = F.v5_table(name)
        self.I, self.sig_as, self.qp = (np.array(t[k], float) for k in ("I", "sigma", "q"))
        self.tab, self.inc = t, inc
        c2, s = np.cos(np.radians(inc)) ** 2, np.sin(np.radians(inc))
        assert np.all(self.qp ** 2 > c2), "a Gaussian does not deproject at this inclination"
        self.qi = np.sqrt(self.qp ** 2 - c2) / s
        self.sig = self.sig_as * PC                                   # pc
        self.L = 2 * np.pi * self.I * self.sig ** 2 * self.qp          # Lsun
        self.rho0 = self.L / ((2 * np.pi) ** 1.5 * self.sig ** 3 * self.qi)

    def rho(self, R, z=0.0):
        R, z = np.broadcast_arrays(np.asarray(R, float), np.asarray(z, float))
        e = (R[..., None] ** 2 + z[..., None] ** 2 / self.qi ** 2) / (2 * self.sig ** 2)
        return (self.rho0 * np.exp(-e)).sum(-1)

    def q3d(self, m):
        """axis ratio of the isodensity surface with semi-major axis m [pc]: z with rho(0,z) = rho(m,0), over m."""
        out = []
        for mm in np.atleast_1d(m):
            tgt = self.rho(mm, 0.0)
            f = lambda z: self.rho(0.0, z) - tgt
            out.append(brentq(f, 1e-6 * mm, 1.0001 * mm) / mm)   # q_int <= 1 everywhere, so z <= m
        return np.array(out)

    def enclosed(self, r, nmu=64, ns=6000):
        """L(<r) in spheres [Lsun]: angular average with Gauss-Legendre in mu = cos(theta), radial trapezoid on a log grid."""
        mu, w = np.polynomial.legendre.leggauss(nmu); mu, w = mu[nmu // 2:], w[nmu // 2:]    # mu in (0,1); weights sum to 1 (half of the symmetric 2)
        s = np.geomspace(1e-5, max(np.max(r), 1) * 1.0, ns)
        e = (s[:, None, None] ** 2 * ((1 - mu ** 2)[None, :, None] + (mu ** 2)[None, :, None] / self.qi ** 2)) / (2 * self.sig ** 2)
        rho_avg = (np.exp(-e) * self.rho0 * w[None, :, None]).sum(1).sum(1)
        integrand = 4 * np.pi * s ** 3 * rho_avg                      # per d ln s
        cum = np.concatenate([[0], np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(np.log(s)))])
        return np.interp(r, s, cum)


MODELS = {"Fiducial": "mge_v5_fiducial.ecsv", "Refit": "mge_direct_refit.ecsv"}
R_GRID = np.geomspace(0.03, 80.0, 220)
