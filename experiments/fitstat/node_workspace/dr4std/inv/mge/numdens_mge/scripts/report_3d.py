"""09 report: numbers for the 3D (oblate, i = 44 deg) comparison of the Fiducial (v5) and the Refit; prints everything quoted in README
"Key numbers".  Includes the convention cross-check of q_intr against DYNAMITE's triax_tpp2pqu at the near-oblate view.
Run:  conda run -n main python report_3d.py
"""
import contextlib, io
import numpy as np
from dynamite.physical_system import TriaxialVisibleComponent
import deproj3d as D
from legacy import qstar_range

M = {k: D.Mge3D(v) for k, v in D.MODELS.items()}
# cross-check: scan (phi, psi) at theta = 44 for the most oblate view (p -> 1) of every Gaussian; compare q with the closed form.
qobs = M["Fiducial"].qp
best = None
with contextlib.redirect_stdout(io.StringIO()):
    for ph in np.arange(0.5, 90, 1.0):
        for ps in np.arange(0, 180, 1.0):
            p, q, u = (np.broadcast_to(np.asarray(x, float), qobs.shape) for x in TriaxialVisibleComponent.triax_tpp2pqu(44.0, ph, ps, qobs, np.zeros_like(qobs)))
            if np.all(np.isfinite(p)) and np.all(np.isfinite(q)):
                s = np.max(1 - p)
                if best is None or s < best[0]: best = (s, ph, ps, p, q)
s, ph, ps, p, q = best
print("DYNAMITE view theta=44 phi=%.1f psi=%.1f: max(1-p)=%.2e; max |q_dyn - q_intr| over Gaussians = %.2e" % (ph, ps, s, np.max(abs(q - M["Fiducial"].qi))))
j = 9; print("  Gaussian %d (sigma %.1f'', q' %.4f): q_dyn %.5f, q_intr %.5f" % (j, M["Fiducial"].sig_as[j], qobs[j], q[j], M["Fiducial"].qi[j]))

for k, m in M.items():
    print("\n%s: i_min = %.2f deg; q_intr min %.4f (sigma %.1f''), max %.4f; q' > 0.9999-clipped Gaussians: %d; total L = %.4e Lsun" %
          (k, np.degrees(np.arccos(m.qp.min())), m.qi.min(), m.sig_as[np.argmin(m.qi)], m.qi.max(), (m.qp >= 0.9999).sum(), m.L.sum()))
    for a, b, c, d in sorted(zip(m.sig_as, m.qp, m.qi, m.L)): print("   sigma %8.2f''  q' %.4f  q_int %.4f  L %.3e" % (a, b, c, d))

r = D.R_GRID
out = {}
for k, m in M.items():
    out[k] = dict(maj=m.rho(r, 0), mino=m.rho(0, r))
    out[k]["slope"] = np.gradient(np.log(out[k]["maj"]), np.log(r))
    out[k]["mslope"] = np.gradient(np.log(out[k]["mino"]), np.log(r))
for ax in ("maj", "mino"):
    ratio = out["Refit"][ax] / out["Fiducial"][ax]
    i = np.argmax(abs(np.log(ratio)))
    print("\n%s axis: central rho(0.03 pc) Fiducial %.4e Refit %.4e; rho(0) exact F %.4e R %.4e; ratio range %.3f-%.3f; max |dev| %.1f%% at r = %.3g pc (%.1f'')" %
          (ax, out["Fiducial"][ax][0], out["Refit"][ax][0], M["Fiducial"].rho(0, 0), M["Refit"].rho(0, 0), ratio.min(), ratio.max(), 100 * (ratio[i] - 1), r[i], r[i] / D.PC))
    for rr in (0.03, 0.1, 0.3, 1, 3, 10, 30, 80): print("   r=%5.2f pc ratio %.3f" % (rr, np.interp(np.log(rr), np.log(r), ratio)))
    k30 = r <= 30; i30 = np.argmax(abs(np.log(ratio[k30])))
    print("   within r <= 30 pc: max |dev| %.1f%% at r = %.3g pc (%.1f'')" % (100 * (ratio[k30][i30] - 1), r[k30][i30], r[k30][i30] / D.PC))
print("\nmajor-axis slope dlnrho/dlnr:")
for rr in (0.03, 0.1, 0.3, 1, 3, 10, 30, 80): print("  r=%5.2f pc  F %.3f  R %.3f" % (rr, *(np.interp(np.log(rr), np.log(r), out[k]["slope"]) for k in M)))
rs = np.array([0.1, 0.5, 1, 2, 5, 10, 20, 50.])
Lenc = {k: m.enclosed(rs) for k, m in M.items()}
print("\nL(<r):"); print("   r[pc]   Fiducial   Refit   ratio")
for i, rr in enumerate(rs): print("  %5.1f  %.4e  %.4e  %.4f" % (rr, Lenc["Fiducial"][i], Lenc["Refit"][i], Lenc["Refit"][i] / Lenc["Fiducial"][i]))
print("  sphere check: L(<1e4 pc)/sum L_j = F %.5f R %.5f" % tuple(M[k].enclosed(np.array([1e4]))[0] / M[k].L.sum() for k in M))
mq = np.geomspace(0.03, 80, 40)
for k, m in M.items():
    q3 = m.q3d(mq); d = np.diff(q3)
    print("%s q3D: " % k + " ".join("%.2g:%.3f" % (a, b) for a, b in zip(mq[::3], q3[::3])), "| decreasing at m =", np.round(mq[1:][d < -1e-4], 2), "min %.4f at m = %.2f pc" % (q3.min(), mq[np.argmin(q3)]))
print("\nq-stars (intrinsic q of the near-oblate family) for i = 40-48 deg, from the flattest projected Gaussian:")
for k, m in M.items(): print("  %s: q' min %.4f, i_min %.2f deg, q* %.3f - %.3f" % (k, m.qp.min(), np.degrees(np.arccos(m.qp.min())), *qstar_range(m.qp.min(), 40., 48.)))
