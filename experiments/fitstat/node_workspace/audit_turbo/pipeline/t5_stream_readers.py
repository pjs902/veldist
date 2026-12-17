#!/usr/bin/env python
"""16 MB streaming readers vs reference Python walkers (pipeline/I-O audit, test T5).

Compares, on production plain (uncompressed) library files, the C streaming
walkers used in production (_fast_orblib.walk_losvd_records_file,
walk_pm_records_file, read_qgrid_density) against verbatim copies of the
pure-Python reference walkers (orblib.py _walk_losvd_records / _walk_pm_records,
and a record-by-record qgrid parse). Exact equality of every output array.
Files much larger than the 16 MB buffer exercise buffer-boundary handling.

usage: python t5_stream_readers.py DATFIL DYNAMITE_ROOT {losvd,pm,qgrid} [orblib|orblibbox]
Read-only.
"""
import os, struct, sys, time, types
import numpy as np

datfil, dynroot, which = sys.argv[1:4]
root = sys.argv[4] if len(sys.argv) > 4 else 'orblib'
pkg = types.ModuleType('dynamite'); pkg.__path__ = [os.path.join(dynroot, 'dynamite')]
sys.modules['dynamite'] = pkg
from dynamite import _fast_orblib, orblib_chunks
assert _fast_orblib.available(), 'libfast_orblib.so not loaded'

def walk_losvd_py(buf, hdr_bytes, end):
    mv = memoryview(buf.data)[: (buf.nbytes // 4) * 4].cast('i')
    p, end4 = hdr_bytes // 4, end // 4
    start, ivmin, nv = [], [], []
    while p < end4:
        i_min, i_max = mv[p + 1], mv[p + 2]
        p += 4
        if i_min <= i_max:
            nbytes = mv[p]; start.append(p + 1); ivmin.append(i_min); nv.append(nbytes >> 3)
            p += 2 + (nbytes >> 2)
        else:
            start.append(0); ivmin.append(0); nv.append(0)
    assert p == end4, (p, end4)
    return [np.array(x, dtype=np.int64) for x in (start, ivmin, nv)]

def walk_pm_py(buf, end):
    mv = memoryview(buf.data)[: (buf.nbytes // 4) * 4].cast('i')
    p, end4 = 0, end // 4
    out = ([], [], [], [], [])
    while p < end4:
        a0, a1, b0, b1 = mv[p + 1], mv[p + 2], mv[p + 3], mv[p + 4]
        p += 6
        if a0 <= b0 and a1 <= b1:
            nbytes = mv[p]
            vals = (p + 1, a0, a1, b0 - a0 + 1, nbytes >> 3)
            p += 2 + (nbytes >> 2)
        else:
            vals = (0, 0, 0, 0, 0)
        for lst, v in zip(out, vals):
            lst.append(v)
    assert p == end4, (p, end4)
    return [np.array(x, dtype=np.int64) for x in out]

t0 = time.time()
if which == 'losvd':
    f = os.path.join(datfil, f'{root}_losvd_hist.dat')
    buf = np.memmap(f, dtype=np.uint8, mode='r')
    hdr = orblib_chunks.header_length(buf, orblib_chunks.HEADER_RECORDS['losvd_hist'])
    ref = walk_losvd_py(buf, hdr, orblib_chunks.footer_offset(buf))
    n_pairs = ref[0].size
    fast = _fast_orblib.walk_losvd_records_file(f, hdr, n_pairs)
    names = ('start', 'ivmin', 'nv')
elif which == 'pm':
    f = os.path.join(datfil, f'{root}_pm_hist.dat')
    buf = np.memmap(f, dtype=np.uint8, mode='r')
    ref = walk_pm_py(buf, orblib_chunks.footer_offset(buf))
    n_pairs = ref[0].size
    fast = _fast_orblib.walk_pm_records_file(f, n_pairs)
    names = ('start', 'ivmin0', 'ivmin1', 'n0', 'nv')
else:
    f = os.path.join(datfil, f'{root}_qgrid.dat')
    raw = np.memmap(f, dtype=np.uint8, mode='r')
    def rec(pos):
        n = struct.unpack_from('<i', raw, pos)[0]
        return raw[pos + 4:pos + 4 + n], pos + 8 + n
    r0, pos = rec(0)
    norb, nE, nI2, nI3, dith = struct.unpack('<5i', bytes(r0))
    r1, pos = rec(pos)
    size_ql, nph, nth, nr = struct.unpack('<4i', bytes(r1))
    for _ in range(3):
        _, pos = rec(pos)
    hdr = pos
    ot_ref = np.empty((norb, dith ** 3), dtype=np.int64)
    den_ref = np.empty((norb, nr, nth, nph), dtype=np.float64)
    for j in range(norb):
        _, pos = rec(pos)
        a, pos = rec(pos); ot_ref[j] = np.frombuffer(bytes(a), dtype='<i4')
        b, pos = rec(pos)
        q = np.frombuffer(bytes(b), dtype='<f8').reshape(nr, nth, nph, size_ql)
        den_ref[j] = q[..., 0]
    fast = _fast_orblib.read_qgrid_density(f, hdr, norb, dith ** 3, (nr, nth, nph), size_ql)
    assert fast is not None, 'C reader returned None (would fall back to Python)'
    ref, names, n_pairs = [ot_ref, den_ref], ('orbtypes', 'density'), norb
ok = all(np.array_equal(np.asarray(a).view(np.uint8) if np.asarray(a).dtype.kind == 'f' else a,
                        np.asarray(b).view(np.uint8) if np.asarray(b).dtype.kind == 'f' else b)
         for a, b in zip(ref, fast))
print(f'{which} {root}: file {os.path.getsize(f)/2**20:.0f} MiB, items {n_pairs}, '
      + ', '.join(f'{n}:{np.array_equal(a, b)}' for n, a, b in zip(names, ref, fast))
      + f' -> ALL BIT-EQUAL {ok} ({time.time()-t0:.0f} s)')
