"""Pass 1: per-orbit properties for the quadrupole decomposition.

Streams datfil/intmoms.npz (92 GB uncompressed, (n_orb, nr, nth, nph, 16))
in orbit chunks straight out of the zip, never holding it whole, and writes
per orbit: mean radius and signed circularity (orbclass, dynamite's own
convention), box flag, weight, and the thickness t = <z^2>/<r^2> from the
density-weighted per-cell mean positions (cols 1-3; 1/3 for a round
isotropic orbit, ->0 for an equatorial one).

Usage: python orbit_props.py MODEL_DIR ML_SUBDIR OUT.npz
"""
import sys, os, zipfile, time
import numpy as np
from astropy.table import Table

sys.path.insert(0, "/nexus/posix0/MIA-astro-env/nneum/pesmith/dynamite_analysis")
from dynamite_analysis.diagnostics import orbit_rlz_from_orbclass

NE, NI2, NI3, DITHER, DIST = 30, 25, 20, 3, 5.494e-3  # config.yaml (MPc)


def stream_intmoms(path, chunk=400):
    """Yield (i0, block) with block (k, nr, nth, nph, 16) float64."""
    zf = zipfile.ZipFile(path)
    f = zf.open("intmoms.npy")
    ver = np.lib.format.read_magic(f)
    shape, fortran, dtype = np.lib.format._read_array_header(f, ver)
    assert not fortran
    per = int(np.prod(shape[1:]))
    for i0 in range(0, shape[0], chunk):
        k = min(chunk, shape[0] - i0)
        buf = f.read(k * per * dtype.itemsize)
        yield i0, np.frombuffer(buf, dtype=dtype).reshape((k,) + shape[1:]), shape


def main(model_dir, ml_sub, out):
    w = np.asarray(Table.read(os.path.join(model_dir, ml_sub, "orbit_weights.ecsv"))
                   ["weights"], float)
    r, lz, L = orbit_rlz_from_orbclass(model_dir + "/", w, NE, NI2, NI3, DITHER, DIST,
                                      return_L=True)
    n = len(w)
    is_box = np.zeros(n, bool)
    is_box[2 * NE * NI2 * NI3:] = True  # tubes (mirror-interlaced) then boxes
    thick = np.full(n, np.nan)
    rmed = np.full(n, np.nan)  # density-weighted median cell radius
    t0 = time.time()
    for i0, b, shape in stream_intmoms(os.path.join(model_dir, "datfil/intmoms.npz")):
        d = b[..., 0]
        x, y, z = b[..., 1], b[..., 2], b[..., 3]
        r2 = x * x + y * y + z * z
        m = d.reshape(len(d), -1).sum(1)
        ok = m > 0
        thick[i0:i0 + len(d)][ok] = ((d * z * z).reshape(len(d), -1).sum(1)[ok]
                                     / (d * r2).reshape(len(d), -1).sum(1)[ok])
        rr = np.sqrt(r2).reshape(len(d), -1)
        dd = d.reshape(len(d), -1)
        for j in np.where(ok)[0]:
            o = np.argsort(rr[j]); c = np.cumsum(dd[j][o])
            rmed[i0 + j] = rr[j][o][np.searchsorted(c, 0.5 * c[-1])]
        if i0 % 4000 == 0:
            print(f"{i0}/{shape[0]} orbits, {time.time() - t0:.0f} s", flush=True)
    np.savez(out, weight=w, r=r, lz=lz, L=L, is_box=is_box, thick=thick, rmed=rmed)
    wn = w / w.sum()
    print("mass-weighted thickness quantiles (10/25/50/75/90%):",
          np.round([np.interp(q, np.cumsum(wn[np.argsort(thick)]),
                              np.sort(thick)) for q in (.1, .25, .5, .75, .9)], 3))
    print("wrote", out, f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main(*sys.argv[1:4])
