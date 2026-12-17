import sys, types, os
_D = os.environ["DYN_DIR"] + "/dynamite"
_pkg = types.ModuleType("dynamite"); _pkg.__path__ = [_D]; sys.modules["dynamite"] = _pkg
for _m in ("analysis", "fitstat_pm", "kinematics"):  # heavy (arviz) and unused by these tests
    sys.modules["dynamite." + _m] = types.ModuleType("dynamite." + _m)
import numpy as np, sys
from scipy.io import FortranFile
from dynamite import _fast_orblib
rng = np.random.default_rng(3)
ok_all = True
for size_ql in (16, 1):
    norb, ndith3, qlr, qth, qph = 23, 27, 7, 5, 4
    fn = sys.argv[1] + f"/qgrid_synth_{size_ql}.dat"
    sizes = np.array([size_ql, qph, qth, qlr], np.int32)
    f = FortranFile(fn, "w")
    f.write_record(np.array([norb, 1, 2], np.int32))       # arbitrary header records
    f.write_record(sizes); f.write_record(rng.random(qlr)); f.write_record(rng.random(qth)); f.write_record(rng.random(qph))
    for j in range(norb):
        f.write_record(np.arange(5, dtype=np.int32))
        f.write_record(rng.integers(0, 9, ndith3).astype(np.int32))
        f.write_record(rng.random(qlr * qth * qph * size_ql))
    f.close()
    # legacy reader: read_orbit_base header + _read_individual_orbit, verbatim logic
    f = FortranFile(fn, "r")
    f.read_ints(np.int32); g = f.read_ints(np.int32); f.read_reals(float); f.read_reals(float); f.read_reals(float)
    hdr = f._fp.tell()
    ot_ref = np.zeros((norb, ndith3), int); d_ref = np.zeros((norb, qlr, qth, qph))
    for j in range(norb):
        f.read_ints(np.int32); ot_ref[j] = f.read_ints(np.int32)
        ql = np.reshape(f.read_reals(float), g[::-1]); d_ref[j] = ql[:, :, :, 0]
    f.close()
    ot, d = _fast_orblib.read_qgrid_density(fn, hdr, norb, ndith3, (qlr, qth, qph), size_ql)
    ok = np.array_equal(ot, ot_ref) and np.array_equal(d, d_ref)
    ok_all &= ok
    print(("PASS" if ok else "FAIL") + f" read_qgrid_density_fd_c size_ql={size_ql}: bit-identical to legacy _read_individual_orbit")
    import os; os.remove(fn)
print("SUMMARY", "ALL PASS" if ok_all else "FAIL")
