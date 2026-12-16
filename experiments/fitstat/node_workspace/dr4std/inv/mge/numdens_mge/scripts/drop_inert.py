"""Drop the inert Gaussians from the frozen Refit (user decision 2026-10-28, D68).

After the sigma >= 2'' inner refit (D67) three inner Gaussians carry ~1e-12 of the light (sigma 2.0, 2.0, 3.8''). This removes every Gaussian with
light fraction < 1e-9 from products/final/fit_final_K0.npz and re-installs mge_direct_refit.{ecsv,_sol.npy} + fit_direct_refit.npz (same names), after
archiving the current files to _archive/products/pre_drop_inert/. Self-check: the surface brightness of the trimmed model equals the old one to
< 1e-6 (relative) at 0.5-5000'' on both axes, so every number and plot is unchanged.
Run once (from numdens/mge/scripts):  conda run -n main python drop_inert.py ; then python run_final.py --report
"""
import json, shutil
import numpy as np
from paths import PRODUCTS
import run_direct as RD
from run_final import md5

FINAL = PRODUCTS / "final"; ARC = PRODUCTS.parent / "_archive/products/pre_drop_inert"
NAMES = ["mge_direct_refit.ecsv", "mge_direct_refit_sol.npy", "fit_direct_refit.npz"]
FNAMES = ["fit_final_K0.npz", "mge_final_K0.ecsv", "mge_final_K0_sol.npy", "md5.json"]


def sb(comp, x, y):
    L, s, q = comp
    return (L[:, None] / (2 * np.pi * s[:, None] ** 2 * q[:, None]) * np.exp(-(x ** 2 + (y / q[:, None]) ** 2) / (2 * s[:, None] ** 2))).sum(0)


z = np.load(FINAL / "fit_final_K0.npz"); comp = z["comp"]
keep = comp[0] / comp[0].sum() >= 1e-9
assert (~keep).sum() == 3, comp[:, ~keep]
new = comp[:, keep]
r = np.geomspace(0.5, 5000, 400); zero = np.zeros_like(r)
for x, y in ((r, zero), (zero, r)):
    rel = np.abs(sb(new, x, y) / sb(comp, x, y) - 1).max()
    assert rel < 1e-6, rel
print("dropped (L, sigma, q):", comp[:, ~keep].T.tolist(), " max relative SB change", rel)

ARC.mkdir(parents=True, exist_ok=False)
for n in NAMES:
    shutil.move(PRODUCTS / n, ARC / n)
for n in FNAMES:
    shutil.move(FINAL / n, ARC / ("final_" + n))
(ARC / "README.md").write_text("Refit before dropping its 3 inert Gaussians (D68, 2026-10-28; scripts/drop_inert.py). md5 ecsv 579489c2293349698aad761b0d25c14c. "
                               "final_* are the products/final/ files of the same fit.\n")
dec = str(z["decisions"]) if "decisions" in z.files else ""
out = {k: z[k] for k in z.files}
out.update(comp=new, dropped_inert=comp[:, ~keep], date=str(z["date"]) + "; 3 inert Gaussians (light < 1e-9) dropped (D68)", decisions=dec + "; D68")
np.savez(FINAL / "fit_final_K0.npz", **out)
shutil.copy2(FINAL / "fit_final_K0.npz", PRODUCTS / "fit_direct_refit.npz")
RD.export(new, "refit", "mge_direct_refit", PRODUCTS / "fit_direct_refit.npz", PRODUCTS)
RD.export(new, "final_K0", "mge_final_K0", FINAL / "fit_final_K0.npz", FINAL)
m = {n: md5(PRODUCTS / n) for n in NAMES}; json.dump(m, open(FINAL / "md5.json", "w"), indent=1)
print("installed", new.shape[1], "Gaussians; md5", json.dumps(m))
