"""Pass 3: weighted intrinsic cell moments per orbit group (one stream of intmoms).

S[g, cell, 0] = sum_i w_i d_i            (mass in the cell)
S[g, cell, k] = sum_i w_i d_i m_ik       (k = 1..12: x,y,z,vx,vy,vz,vx2,vy2,vz2,vxvy,vyvz,vzvx)

intmoms cols 1-12 are per-orbit means within a cell, so d-weighted sums are
additive raw moments: S[...,k]/S[...,0] reproduces dynamite's
model_intrinsic_moment_constructor for any weight set.

Usage: python cell_moments.py MODEL_DIR PROPS.npz OUT.npz
"""
import os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from orbit_props import stream_intmoms
from quad_decomp import groups, symmetrised


def main(model_dir, props, out):
    P = dict(np.load(props))
    G, _ = groups(P)
    w = P["weight"]
    labels = list(G) + ["all_sym"]
    W = np.stack([np.where(G[l], w, 0.0) for l in G] + [symmetrised(w)])
    S = None
    t0 = time.time()
    for i0, b, shape in stream_intmoms(os.path.join(model_dir, "datfil/intmoms.npz")):
        k = len(b)
        d = b[..., 0].reshape(k, -1)
        m = b[..., 1:13].reshape(k, -1, 12)
        wd = W[:, i0:i0 + k, None] * d[None]          # (G, k, cells)
        part = np.concatenate([wd.sum(1)[..., None],
                               np.einsum("gkc,kcm->gcm", wd, m)], -1)
        S = part if S is None else S + part
        if i0 % 4000 == 0:
            print(f"{i0}/{shape[0]} orbits, {time.time() - t0:.0f} s", flush=True)
    S = S.reshape((len(labels),) + shape[1:4] + (13,))
    g = np.load(os.path.join(model_dir, "datfil/int_grid.npz"))
    np.savez(out, S=S, labels=np.array(labels), r=g["r"], th=g["th"], ph=g["ph"])
    print("wrote", out, S.shape, f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main(*sys.argv[1:4])
