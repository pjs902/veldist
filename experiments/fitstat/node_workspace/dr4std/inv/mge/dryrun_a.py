import sys, time, numpy as np
sys.path.insert(0, "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/inv/mge/numdens_mge/scripts")
sys.argv = ["run_final.py", "--fit", "0", "--fit-geyer-all", "--nstart", "24", "--sigma-min-inner", "2.0", "--inner-only", "--frozen", "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/inv/mge/numdens_mge/products/mge_direct_refit_sol.npy"]
import run_final as RF
RC = RF.RC
print("OUT", RF.OUT, "FINAL", RF.FINAL, "FLOOR", RF.FLOOR, "INNER_ONLY", RF.INNER_ONLY, "QMIN", RC.QMIN, "NPROC", RC.NPROC)
cfg = dict(nextra=0, tau_core=None, anchor_tol=0.03, force=False)
sol = np.load("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/inv/mge/numdens_mge/products/mge_direct_refit_sol.npy"); print("sol shape", sol.shape, "sigma", np.round(sol[1],3).tolist())
xs = RF._inner_starts(cfg, 3, 0); f = RC.make_fun(cfg)
for x in xs:
    t = time.time(); r = f(x); print("eval %.2fs  chi2+pen %.2f  nres %d" % (time.time() - t, float(np.sum(r**2)), r.size))
t=time.time()
for _ in range(5): f(xs[0])
print("mean eval %.3fs" % ((time.time()-t)/5))
