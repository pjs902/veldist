"""Direct orbit-chaos diagnostic from the T=200 vs T=400 orbit libraries.

Each model is integrated twice from identical initial conditions (begin.dat and
beginbox.dat are checked to be byte-identical), once for 200 and once for 400
orbital periods. The library stores, per orbit bundle, the time-averaged
intrinsic mass density in (r, theta, phi) cells. If the integrator is
deterministic, the T=400 average is the mean of the T=200 average and the
average over the second 200 periods, so

    d = TV(first half, second half) = 2 * TV(p200, p400),   TV = 0.5 * sum|p - q|,

with p the cell occupancy normalised to unit mass per bundle. For a regular
orbit the time average converges like 1/T and d is small; for a chaotic orbit
the average keeps drifting and d stays large. The noise floor is calibrated on
the tube libraries, per energy shell (shortcut: tubes near the BH can be mildly
chaotic themselves, which makes the floor conservative).

Run (stride 1 is the full run, stride 10 a quick test):
    python chaos_indicator.py --out DIR [--stride 1] [--quantile 0.99]
"""

import argparse
import hashlib
import json
import struct
import zipfile
from pathlib import Path

import numpy as np

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid_v4_exact")
PAIRS = {
    "bh00100": ("cored_output/models/w4c_bh00100_r18_m26_ml218", "cored_T400_output/models/ctrl_T400_bh00100"),
    "bh08000": ("cored_output/models/w4c_r18_ml218_bh08000", "cored_T400_output/models/ctrl_T400_bh08000"),
    "bh22000": ("cored_output/models/w3c_sp_bh22000", "cored_T400_output/models/ctrl_T400_bh22000"),
}
N_E, N_ANG, CHUNK = 30, 500, 500  # nE, nI2*nI3 (config_v4_cored*.yaml); bundles ordered E-major
N_BUNDLE = N_E * N_ANG
FAMILIES = ("orblib", "orblibbox")  # tube, box


def md5(path: Path) -> str:
    h = hashlib.md5()  # noqa: S324
    with path.open("rb") as f:
        while block := f.read(1 << 24):
            h.update(block)
    return h.hexdigest()


def open_density(path: Path) -> tuple[np.memmap, np.ndarray]:
    """Memory-map density_3D from DYNAMITE's uncompressed .dens.npz cache; return (density, orbtypes)."""
    with zipfile.ZipFile(path) as zf:
        info = zf.getinfo("density_3D.npy")
        assert info.compress_type == zipfile.ZIP_STORED, "cache is compressed"
        orbtypes = np.load(path)["orbtypes"]
    with path.open("rb") as f:
        f.seek(info.header_offset + 26)
        n, m = struct.unpack("<HH", f.read(4))
        f.seek(info.header_offset + 30 + n + m)
        ver = np.lib.format.read_magic(f)
        reader = np.lib.format.read_array_header_1_0 if ver == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = reader(f)
        assert not fortran
        off = f.tell()
    dens = np.memmap(path, dtype=dtype, mode="r", offset=off, shape=shape)
    assert shape[0] == N_BUNDLE == orbtypes.shape[0], (shape, orbtypes.shape)
    return dens.reshape(N_BUNDLE, -1), orbtypes


def read_weights(model: Path) -> np.ndarray:
    lines = (model / "orbit_weights_exact_ll.ecsv").read_text().splitlines()
    w = np.array([float(x) for x in lines if x and not x.startswith("#") and x != "weights"])
    assert w.size == 3 * N_BUNDLE, w.size
    return w


def bundle_weights(w: np.ndarray) -> dict[str, np.ndarray]:
    """Orbit order is [tube, flipped tube] interlaced, then box (combine_and_mirror_orblibs)."""
    return {"orblib": w[0 : 2 * N_BUNDLE : 2] + w[1 : 2 * N_BUNDLE : 2], "orblibbox": w[2 * N_BUNDLE :]}


def shell_radius(datfil: Path) -> np.ndarray:
    """Mean time-averaged radius [km] per energy shell, from orblib.dat_orbclass.out (5 x 27 x nbundle, Fortran)."""
    data = np.array(((datfil / "orblib.dat_orbclass.out").read_text().split()), dtype=float)
    r = data.reshape((5, 27, N_BUNDLE), order="F")[3].mean(axis=0)
    return r.reshape(N_E, N_ANG).mean(axis=1)


PROJ = {
    "3d": lambda x: x,
    "rth": lambda x: x.reshape(-1, 40, 20, 20).sum(3),  # marginalise phi: removes azimuthal beat aliasing
    "r": lambda x: x.reshape(-1, 40, 400).sum(2),
}


def tv_half_split(d200: np.memmap, d400: np.memmap, idx: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Return ({projection: d}, mass ratio m400/m200) for the bundles idx."""
    out = {k: np.empty(idx.size) for k in PROJ}
    ratio = np.empty(idx.size)
    for s in range(0, idx.size, CHUNK):
        i = idx[s : s + CHUNK]
        a, b = np.asarray(d200[i], dtype=np.float64), np.asarray(d400[i], dtype=np.float64)
        sa, sb = a.sum(1), b.sum(1)
        ratio[s : s + CHUNK] = sb / sa
        for k, proj in PROJ.items():
            pa, pb = proj(a).reshape(len(i), -1), proj(b).reshape(len(i), -1)
            out[k][s : s + CHUNK] = np.abs(pa / sa[:, None] - pb / sb[:, None]).sum(1)  # = 2 * TV
    return out, ratio


def compute_pair(name: str, stride: int) -> dict:
    m200, m400 = W / PAIRS[name][0], W / PAIRS[name][1]
    for f in ("begin.dat", "beginbox.dat"):
        assert md5(m200 / "datfil" / f) == md5(m400 / "datfil" / f), f"{name}: {f} differ, ICs not shared"
    idx = np.arange(0, N_BUNDLE, stride)
    res: dict = {"idx": idx, "r_shell": shell_radius(m200 / "datfil")}
    for fam in FAMILIES:
        d200, t200 = open_density(m200 / "datfil" / f"{fam}_qgrid.dat.bz2.dens.npz")
        d400, t400 = open_density(m400 / "datfil" / f"{fam}_qgrid.dat.bz2.dens.npz")
        dd, res[fam + "_mass_ratio"] = tv_half_split(d200, d400, idx)
        for k, v in dd.items():
            res[f"{fam}:{k}"] = v
        res[fam + "_orbtype_mode"] = np.array([np.bincount(t200[i]).argmax() for i in idx])
        res[fam + "_orbtype_agree"] = (t200[idx] == t400[idx]).mean(1)  # fraction of dithers whose class is unchanged
    res["w"] = {"T200": bundle_weights(read_weights(m200)), "T400": bundle_weights(read_weights(m400))}
    return res


def summarise(res: dict, proj: str, floor: np.ndarray, idx: np.ndarray) -> dict:
    """Chaotic fraction of box bundles (unweighted, weighted), total and per energy shell, for one floor."""
    shell = idx // N_ANG
    chaotic = res[f"orblibbox:{proj}"] > floor[shell]
    n_sh = np.bincount(shell, minlength=N_E)
    out: dict = {
        "floor": floor.tolist(),
        "n_box": int(idx.size),
        "frac_box_chaotic": float(chaotic.mean()),
        "per_shell_frac_chaotic": (np.bincount(shell, weights=chaotic, minlength=N_E) / n_sh).tolist(),
    }
    for t, wb in res["w"].items():
        wbox, wtube = wb["orblibbox"][idx], wb["orblib"][idx]
        tot = wbox.sum() + wtube.sum()
        out[t] = {
            "box_weight_frac_chaotic": float(wbox[chaotic].sum() / wbox.sum()),
            "total_weight_frac_chaotic": float(wbox[chaotic].sum() / tot),
            "box_weight_frac_of_total": float(wbox.sum() / tot),
            "per_shell_box_weight_chaotic_of_total": np.bincount(
                shell, weights=wbox * chaotic / tot, minlength=N_E
            ).tolist(),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--quantile", type=float, default=0.99)
    ap.add_argument("--abs-thresholds", type=float, nargs="*", default=[0.01, 0.03, 0.1])
    ap.add_argument("--pairs", nargs="+", default=list(PAIRS))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    res = {p: compute_pair(p, a.stride) for p in a.pairs}
    idx = res[a.pairs[0]]["idx"]
    shell = idx // N_ANG
    out = {"quantile": a.quantile, "stride": a.stride, "models": {p: {} for p in a.pairs}}
    for proj in PROJ:
        key = f"orblib:{proj}"
        # shell floor = quantile of the tube d, pooled over all models so a BH-heated tube population cannot hide itself
        pool = np.array(
            [np.quantile(np.concatenate([res[p][key][shell == k] for p in a.pairs]), a.quantile) for k in range(N_E)]
        )
        for p in a.pairs:
            own = np.array([np.quantile(res[p][key][shell == k], a.quantile) for k in range(N_E)])
            out["models"][p][proj] = {
                "median_d_tube": float(np.median(res[p][key])),
                "median_d_box": float(np.median(res[p][f"orblibbox:{proj}"])),
                "pooled_tube_floor": summarise(res[p], proj, pool, idx),
                "own_tube_floor": summarise(res[p], proj, own, idx),
                **{f"abs_{t}": summarise(res[p], proj, np.full(N_E, t), idx) for t in a.abs_thresholds},
            }
    for p in a.pairs:
        out["models"][p]["r_shell_km"] = res[p]["r_shell"].tolist()
        out["models"][p]["mass_ratio_range"] = [
            float(min(res[p][f"{f}_mass_ratio"].min() for f in FAMILIES)),
            float(max(res[p][f"{f}_mass_ratio"].max() for f in FAMILIES)),
        ]
        out["models"][p]["box_orbtype_agree_mean"] = float(res[p]["orblibbox_orbtype_agree"].mean())
        np.savez(a.out / f"d_{p}.npz", idx=idx, **{k: v for k, v in res[p].items() if ":" in k})
    (a.out / "chaos_summary.json").write_text(json.dumps(out, indent=1))
    for proj in PROJ:
        for p in a.pairs:
            m = out["models"][p][proj]
            s = m["pooled_tube_floor"]
            print(
                proj,
                p,
                f"median d tube {m['median_d_tube']:.3f} box {m['median_d_box']:.3f} | box chaotic frac {s['frac_box_chaotic']:.3f} | T400 box-weight chaotic {s['T400']['box_weight_frac_chaotic']:.3f}, of total {s['T400']['total_weight_frac_chaotic']:.4f}",
            )


if __name__ == "__main__":
    main()
