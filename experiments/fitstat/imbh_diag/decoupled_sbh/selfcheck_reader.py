"""Self-check for read_decoupled: (1) record parser on a real Grid v3 qgrid header;
(2) streamed S-accumulation (tube flip + weights) == DYNAMITE's moment constructor on synthetic orbits."""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import read_decoupled as rd

base = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid_v3/NGC5139_output/models/orblib_026_006/datfil")
it = rd._records(base / "orblib_qgrid.dat.bz2")
h = np.frombuffer(next(it), np.int32)
sz = np.frombuffer(next(it), np.int32)
it.close()
print("real header: norb,..,ndith =", h.tolist(), " size_ql,qph,qth,qlr =", sz.tolist())
assert h[0] == 15000 and sz[0] == 1 and tuple(sz[1:]) == (20, 20, 40)

rng = np.random.default_rng(1)
nr, nth, nph, nt, nb = 3, 2, 2, 4, 3
def rec(a):
    b = np.ascontiguousarray(a).tobytes()
    n = len(b).to_bytes(4, "little")
    return n + b + n
def write(path, q):
    with open(path, "wb") as f:
        f.write(rec(np.array([len(q), 0, 0, 0, 3], np.int32)))
        f.write(rec(np.array([16, nph, nth, nr], np.int32)))
        for k in (nr, nth, nph):
            f.write(rec(np.linspace(0, 1, k + 1)))
        for o in q:
            f.write(rec(np.zeros(5, np.int32)))
            f.write(rec(np.zeros(27, np.int32)))
            f.write(rec(o))
qt = rng.random((nt, nr, nth, nph, 16))
qb = rng.random((nb, nr, nth, nph, 16))
w = rng.random(2 * nt + nb)
w[3] = 0.0
with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as td:
    write(Path(td) / "t.dat", qt)
    write(Path(td) / "b.dat", qb)
    S = np.zeros((nr, nth, nph, 13))
    rd._accumulate(Path(td) / "t.dat", w[0:2*nt:2] + w[1:2*nt:2], w[0:2*nt:2] - w[1:2*nt:2], S)
    rd._accumulate(Path(td) / "b.dat", w[2*nt:], w[2*nt:], S)
# DYNAMITE: duplicate_flip_and_interlace_intmoms + model_intrinsic_moment_constructor
new = np.zeros((2 * nt,) + qt.shape[1:]); new[0::2] = qt; flip = qt.copy(); flip[..., 4:7] *= -1; new[1::2] = flip
im = np.concatenate([new, qb])
dens, kin = im[..., 0], im[..., 1:13]
md = (dens.T * w).T
ref_kin = np.einsum("ijklm,ijkl->jklm", kin, md / md.sum(0))
assert np.allclose(S[..., 1:] / S[..., :1], ref_kin), "moment mismatch"
assert np.allclose(S[..., 0], md.sum(0))
print("SELF-CHECK OK: streamed moments == DYNAMITE constructor")
