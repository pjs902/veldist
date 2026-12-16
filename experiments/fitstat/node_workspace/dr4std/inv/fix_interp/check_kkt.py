import os, sys, time, numpy as np
from astropy.table import Table
import dynamite as dyn
from dynamite.weight_solvers import _kkt_gap_bounds, NormalEquationAccumulator

name, d, idx = sys.argv[1], sys.argv[2], int(sys.argv[3])
t0 = time.perf_counter()

# Wrap NormalEquationAccumulator.add to also accumulate exact column squared norms in rhs_only mode
_orig_add = NormalEquationAccumulator.add
def _add_with_colsq(self, A_block, b_block, row_nnz=None):
    if not hasattr(self, "_col_sq"):
        self._col_sq = np.zeros(self.n_orbs, dtype=np.float64)
    self._col_sq += np.einsum("ij,ij->j", A_block, A_block)
    return _orig_add(self, A_block, b_block, row_nnz=row_nnz)
NormalEquationAccumulator.add = _add_with_colsq

cfg = dyn.config_reader.Configuration(os.path.join(d, "config.yaml"), reset_logging=False)
m = cfg.all_models.get_model_from_row(idx)
orblib = m.get_orblib()
ws = dyn.weight_solvers.NNLS(config=cfg, model=m)
w = np.asarray(Table.read(ws.weight_file)["weights"], dtype=np.float64)
ws._vp_grad_w = w
gp = ws.construct_gram_and_rhs_blockwise(orblib, rhs_only=True, chi2_w=w)
acc = ws._vp_acc
g = acc.g
dg = acc._col_sq
col = np.sqrt(np.maximum(dg, 0.0))
nonzero_cols = dg > 0
col[~nonzero_cols] = 1.0
p_diag_mean = float(np.mean(dg / (col ** 2)))
ridge_lam = getattr(ws, "ridge_lambda", 0.0)
shift = ridge_lam * p_diag_mean
gap_sc, gap_lin = _kkt_gap_bounds(g, w, col, shift, 1.0)
gr = g + shift * w * (col ** 2)
act = w > 1e-15
nu = float(np.median(gr[act]))
gam = gr - nu
chi2_sum = sum(float(v) for v in acc.chi2.values())
r_mass = gp.A_mass @ w - gp.b_mass
chi2_mass = float(r_mass @ r_mass)
# Ridge penalty contribution: shift * sum((col * w)^2)
ridge_val = shift * float(np.sum((col * w) ** 2))
dt = time.perf_counter() - t0
print(f"=== {name} ({dt:.1f}s) ridge_lam={ridge_lam} p_diag_mean={p_diag_mean:.6f} shift={shift:.6f} nnz_cols={int(nonzero_cols.sum())} ===", flush=True)
print(f"  chi2_sum={chi2_sum:.4f} (mass={chi2_mass:.4f}, kin={chi2_sum-chi2_mass:.4f}, ridge={ridge_val:.2f}) sum_w={w.sum():.12f}", flush=True)
print(f"  KKT: nu={nu:.4e} max|gam_act|={np.max(np.abs(gam[act])):.4e} gam_inact_min={gam[~act].min():.4e} | gap_sc={gap_sc:.4e} gap_lin={gap_lin:.4e}", flush=True)
print(f"  chi2_by_tag: " + ", ".join(f"{k}={v:.2f}" for k, v in acc.chi2.items()), flush=True)
