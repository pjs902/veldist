import sys, types, os
_D = os.environ["DYN_DIR"] + "/dynamite"
_pkg = types.ModuleType("dynamite"); _pkg.__path__ = [_D]; sys.modules["dynamite"] = _pkg
for _m in ("analysis", "fitstat_pm", "kinematics"):  # heavy (arviz) and unused by these tests
    sys.modules["dynamite." + _m] = types.ModuleType("dynamite." + _m)
import numpy as np
from dynamite import _fast_orblib
rng=np.random.default_rng(7)
fails=[]

def rec(p): return np.int32(len(p)).tobytes() + p + np.int32(len(p)).tobytes()
norb, n_ap_file = 40000, 5
buf = bytearray()
for k in range(norb*n_ap_file):
    if rng.random() < 0.3:
        buf += rec(np.array([1,1,0,0],np.int32).tobytes()); continue
    a0,a1 = int(rng.integers(-6,1)), int(rng.integers(-6,1)); b0,b1 = int(rng.integers(a0,7)), int(rng.integers(a1,7))
    buf += rec(np.array([a0,a1,b0,b1],np.int32).tobytes()) + rec(rng.random((b0-a0+1)*(b1-a1+1)).tobytes())
w = _fast_orblib.walk_pm_records(np.frombuffer(bytes(buf),np.uint8), norb*n_ap_file)

import tempfile
with tempfile.NamedTemporaryFile(dir=os.environ.get("AUD_TMP", "."), suffix=".dat", delete=True) as fh:
    fh.write(bytes(buf)); fh.flush()
    wf = _fast_orblib.walk_pm_records_file(fh.name, norb * n_ap_file)
    same = all(np.array_equal(x, y) for x, y in zip(wf, w))
    print(("PASS" if same else "FAIL") + " walk_pm_records_file (16 MB read()) identical to in-memory walk")
    if not same:
        fails.append("walk_pm_records_file")
# 1D losvd file: header record + (ivmin, ivmax) records + payloads
hdr = rec(np.arange(5, dtype=np.int32).tobytes())
lb = bytearray(hdr)
for k in range(400000):
    if rng.random() < 0.3:
        lb += rec(np.array([3, 1], np.int32).tobytes()); continue
    a = int(rng.integers(-8, 1)); b_ = int(rng.integers(a, 9))
    lb += rec(np.array([a, b_], np.int32).tobytes()) + rec(rng.random(b_ - a + 1).tobytes())
lba = np.frombuffer(bytes(lb), dtype=np.uint8)
wm = _fast_orblib.walk_losvd_records(lba, len(hdr), 400000)
with tempfile.NamedTemporaryFile(dir=os.environ.get("AUD_TMP", "."), suffix=".dat", delete=True) as fh:
    fh.write(bytes(lb)); fh.flush()
    wl = _fast_orblib.walk_losvd_records_file(fh.name, len(hdr), 400000)
same = all(np.array_equal(x, y) for x, y in zip(wl, wm))
print(("PASS" if same else "FAIL") + " walk_losvd_records_file identical to in-memory walk")
if not same:
    fails.append("walk_losvd_records_file")

print('SUMMARY', 'ALL PASS' if not fails else fails)
print('pm bytes', len(buf), 'losvd bytes', len(lb))
