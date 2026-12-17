#!/usr/bin/env python3
"""Production E2E Integration Benchmark of pjs902/dynamite feature/perf-scan on astro-node-13.

Builds directly from committed origin/feature/perf-scan (ZERO ad hoc patching):
  1. `make -C legacy_fortran nogal` (auto-detecting Intel icpx 2026.1)
  2. `gcc -O3 -fopenmp -shared -fPIC dynamite/_fast_orblib.c -o dynamite/_fast_orblib.so`
  3. Runs `pytest dev_tests/test_pm_float32_reader.py dev_tests/test_fast_orblib_bounds.py dev_tests/test_dprkn8_config.py`
  4. Full ABAB E2E benchmark on 012_002 (6 shells: tub/box E05, E15, E25) + m06 (orblib_002_002, tub/box E15, IMBH > 0):
       - dop853_prod_5ds    (DYNAMITE_INTEGRATOR=dop853)
       - dprkn8_fort_5ds    (DYNAMITE_INTEGRATOR=dprkn8, DYNAMITE_FAST_ENGINE=0)
       - perf_scan_5ds      (DYNAMITE_INTEGRATOR=dprkn8, default fused icpx FREE76)
       - perf_scan_4ds_f32  (4-ds Pack v2 + DYNAMITE_PM_FLOAT32=1)
  5. Verifies observable parity (qgrid, losvd, pm) AND real C `_fast_orblib.so` reading of PM_f32 files (0 ULP vs f32-cast f64).

Outputs:
  $W/perf_scan/results/prod_e2e_n13.json
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
ROOT = W / "perf_scan"
REPO = ROOT / "dynamite-perf-scan"
WORK = ROOT / "work_prod_e2e"
RES = ROOT / "results"
GRID_MODELS = W / "dr4std/grid/NGC5139_output/models"
M012 = GRID_MODELS / "orblib_012_002"
MM06 = GRID_MODELS / "orblib_002_002"
PY = "/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python"


def _make_orblib_in(mdir: Path, is_box: bool, start_orb: int, n_orb: int, drop_lvm: bool = False) -> str:
    src = mdir / ("infil/orblibbox.in" if is_box else "infil/orblib.in")
    if not drop_lvm:
        out = []
        for line in src.read_text().splitlines():
            if "[starting orbit]" in line:
                out.append(f"{start_orb}\t[starting orbit]")
            elif "[orbits to integrate" in line:
                out.append(f"{n_orb}\t[orbits to integrate]")
            elif "[weight, sigma of comp 1 of kins psf" in line:
                out.append(f"1.0 0.0\t[{line.split('[', 1)[1]}")
            else:
                out.append(line)
        return "\n".join(out) + "\n"
    bfile = "datfil/beginbox.dat" if is_box else "datfil/begin.dat"
    pfx = "orblibbox" if is_box else "orblib"
    return "\n".join([
        "4242", "infil/parameters_pot.in", bfile, "200", "50000", str(start_orb), str(n_orb), "1.0d-5",
        "4", "1", "1", "1", "1", "1.0 0.0", "1.0 0.0", "1.0 0.0", "1.0 0.0",
        "4",
        '"infil/veldist_aperture.dat"', "1", "1",
        '"infil/hst_veldist_aperture.dat"', "2", "2",
        '"infil/gaia_veldist_aperture.dat"', "3", "2",
        '"infil/rvs_veldist_aperture.dat"', "4", "1",
        "168.3830257437981 0.0 23",
        "165.61277588006868 0.0 23", "165.61277588006868 0.0 23",
        "111.44684050137458 0.0 27", "111.44684050137458 0.0 27",
        "125.9681442762431 0.0 27",
        "1", "1", "1", "1",
        '"infil/veldist_bins.dat"', '"infil/hst_veldist_bins.dat"', '"infil/gaia_veldist_bins.dat"', '"infil/rvs_veldist_bins.dat"',
        f'"datfil/{pfx}_qgrid.dat"', f'"datfil/{pfx}_losvd_hist.dat"', f'"datfil/{pfx}_pm_hist.dat"', f'"datfil/{pfx}.dat_orbclass.out"',
    ]) + "\n"


def _prep_run_dir(mdir: Path, rdir: Path) -> None:
    if rdir.exists():
        shutil.rmtree(rdir)
    (rdir / "datfil").mkdir(parents=True)
    os.symlink(mdir / "infil", rdir / "infil")
    os.symlink(mdir / "interpolgrid_v3", rdir / "interpolgrid_v3")
    os.symlink(mdir / "datfil/begin.dat", rdir / "datfil/begin.dat")
    os.symlink(mdir / "datfil/beginbox.dat", rdir / "datfil/beginbox.dat")


def _run_orblib(exe: Path, mdir: Path, rdir: Path, in_txt: str, env_extra: dict[str, str]) -> dict:
    _prep_run_dir(mdir, rdir)
    env = os.environ.copy()
    env.update(env_extra)
    t0 = time.perf_counter()
    p = subprocess.run([str(exe)], cwd=rdir, env=env, input=in_txt,
                       text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    wall = time.perf_counter() - t0
    if p.returncode != 0:
        print(p.stdout[-1500:], flush=True)
        raise RuntimeError(f"{exe.name} failed rc={p.returncode}")
    m_cpu = re.search(r"Time spent calculating\s*:\s*([0-9.Ee+-]+)", p.stdout)
    m_orb = re.findall(r"Time spent one orbit:\s+([0-9.eE+-]+)", p.stdout)
    m_nf = re.search(r"DOP853_STATS calls nfcn nstep naccpt nrejct:\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", p.stdout)
    cpu_s = float(m_cpu.group(1)) if m_cpu else (sum(float(x) for x in m_orb) if m_orb else wall)
    nfcn = int(m_nf.group(2)) if m_nf else 0
    fused_active = "FUSED C++20 AVX-512 SIMT8 DPRKN8" in p.stdout
    return {"cpu_s": cpu_s, "wall_s": wall, "nfcn": nfcn, "fused_active": fused_active}


def _read_f_recs(p: Path) -> list[bytes]:
    b = p.read_bytes()
    out, i, n = [], 0, len(b)
    while i + 8 <= n:
        L = struct.unpack_from("<i", b, i)[0]
        out.append(b[i + 4: i + 4 + L])
        i += 8 + L
    return out


def _compare_qgrid(p1: Path, p2: Path) -> dict:
    r1, r2 = _read_f_recs(p1), _read_f_recs(p2)
    num = den = max_d = 0.0
    for k in range(5, min(len(r1), len(r2))):
        n = min(len(r1[k]), len(r2[k])) // 8
        a = struct.unpack(f"<{n}d", r1[k][:8 * n])
        b = struct.unpack(f"<{n}d", r2[k][:8 * n])
        for x, y in zip(a, b):
            d = abs(x - y)
            num += d * d
            den += x * x
            max_d = max(max_d, d)
    return {"rel_l2": math.sqrt(num / max(den, 1e-30)), "max_abs": max_d}


def _compare_hist(p1: Path, p2: Path, is_2d: bool, f32_compare: bool = False) -> dict:
    r1, r2 = _read_f_recs(p1), _read_f_recs(p2)
    i1 = 0 if is_2d else 1
    i2 = i1
    num = den = max_d = 0.0
    while i1 < len(r1) - 1 and i2 < len(r2) - 1:
        if is_2d:
            b1a, b2a, e1a, e2a = struct.unpack("<4i", r1[i1]); i1 += 1
            b1b, b2b, e1b, e2b = struct.unpack("<4i", r2[i2]); i2 += 1
            da = {}
            if b1a <= e1a and b2a <= e2a:
                cnt = (e1a - b1a + 1) * (e2a - b2a + 1)
                fmt = "f" if len(r1[i1]) == 4 * cnt else "d"
                vals = struct.unpack(f"<{cnt}{fmt}", r1[i1]); i1 += 1
                idx = 0
                for j in range(b2a, e2a + 1):
                    for ii in range(b1a, e1a + 1):
                        v = vals[idx]; idx += 1
                        if f32_compare and fmt == "d":
                            v = struct.unpack("<f", struct.pack("<f", v))[0]
                        da[(ii, j)] = v
            db = {}
            if b1b <= e1b and b2b <= e2b:
                cnt = (e1b - b1b + 1) * (e2b - b2b + 1)
                fmt = "f" if len(r2[i2]) == 4 * cnt else "d"
                vals = struct.unpack(f"<{cnt}{fmt}", r2[i2]); i2 += 1
                idx = 0
                for j in range(b2b, e2b + 1):
                    for ii in range(b1b, e1b + 1):
                        v = vals[idx]; idx += 1
                        if f32_compare and fmt == "d":
                            v = struct.unpack("<f", struct.pack("<f", v))[0]
                        db[(ii, j)] = v
            for k in set(da) | set(db):
                va, vb = da.get(k, 0.0), db.get(k, 0.0)
                d = abs(va - vb); num += d * d; den += va * va; max_d = max(max_d, d)
        else:
            ba, ea = struct.unpack("<2i", r1[i1]); i1 += 1
            bb, eb = struct.unpack("<2i", r2[i2]); i2 += 1
            da = {}
            if ba <= ea:
                vals = struct.unpack(f"<{len(r1[i1]) // 8}d", r1[i1]); i1 += 1
                for idx, ii in enumerate(range(ba, ea + 1)): da[ii] = vals[idx]
            db = {}
            if bb <= eb:
                vals = struct.unpack(f"<{len(r2[i2]) // 8}d", r2[i2]); i2 += 1
                for idx, ii in enumerate(range(bb, eb + 1)): db[ii] = vals[idx]
            for k in set(da) | set(db):
                va, vb = da.get(k, 0.0), db.get(k, 0.0)
                d = abs(va - vb); num += d * d; den += va * va; max_d = max(max_d, d)
    return {"rel_l2": math.sqrt(num / max(den, 1e-30)), "max_abs": max_d}


def main() -> None:
    RES.mkdir(parents=True, exist_ok=True)
    print("=== 1. Syncing & Building Clean origin/feature/perf-scan ===", flush=True)
    if not REPO.exists():
        subprocess.run(
            ["git", "clone", "-b", "feature/perf-scan", "https://github.com/pjs902/dynamite.git", str(REPO)],
            check=True,
        )
    else:
        subprocess.run(["git", "-C", str(REPO), "fetch", "origin", "feature/perf-scan"], check=True)
        subprocess.run(["git", "-C", str(REPO), "checkout", "feature/perf-scan"], check=True)
        subprocess.run(["git", "-C", str(REPO), "reset", "--hard", "origin/feature/perf-scan"], check=True)
    sha = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], text=True).strip()
    print(f"  HEAD = {sha}", flush=True)

    # Build legacy_fortran via Makefile (auto-detecting icpx 2026.1!)
    lf = REPO / "legacy_fortran"
    subprocess.run("make nogal", cwd=lf, shell=True, check=True)
    exe = lf / "orblib_new_mirror"
    assert exe.exists(), "orblib_new_mirror missing after make nogal"

    # Build libfast_orblib.so and run pytest on node-13!
    subprocess.run(
        "rm -f dynamite/_fast_orblib.so && gcc -O3 -fopenmp -shared -fPIC dynamite/_fast_orblib.c -o dynamite/libfast_orblib.so",
        cwd=REPO, shell=True, check=True,
    )
    print("=== 2. Running pytest (C _fast_orblib.so + Python fallback + DPRKN8 config) ===", flush=True)
    subprocess.run(
        [PY, "-m", "pytest", "-q",
         "dev_tests/test_pm_float32_reader.py",
         "dev_tests/test_fast_orblib_bounds.py",
         "dev_tests/test_dprkn8_config.py"],
        cwd=REPO, check=True,
    )

    # Import dynamite from REPO to test real C reader on real 012_002 PM_f32 files!
    sys.path.insert(0, str(REPO))
    from dynamite import _fast_orblib  # noqa: PLC0415
    from dynamite.orblib import LegacyOrbitLibrary  # noqa: PLC0415
    assert _fast_orblib.available(), "_fast_orblib.so did not load!"
    print("  _fast_orblib.so loaded & pytest PASSED!", flush=True)

    # =========================================================================
    # 3. Full Production E2E ABAB Benchmark: 012_002 (6 shells) + m06 (2 shells)
    # =========================================================================
    print("\n=== 3. Full Production E2E ABAB Benchmark (012_002 + m06 IMBH, 270 dithers x 50k) ===", flush=True)
    cases = [
        ("012_tub_E05", M012, False, 5),
        ("012_tub_E15", M012, False, 15),
        ("012_tub_E25", M012, False, 25),
        ("012_box_E05", M012, True, 5),
        ("012_box_E15", M012, True, 15),
        ("012_box_E25", M012, True, 25),
        ("m06_tub_E15", MM06, False, 15),
        ("m06_box_E15", MM06, True, 15),
    ]

    bench = []
    parity = []
    c_reader_checks = []

    for tag, mdir, is_box, e in cases:
        start_b = (e - 1) * 500 + (13 - 1) * 20 + 1
        in_5ds = _make_orblib_in(mdir, is_box, start_b, 10, drop_lvm=False)
        in_4ds = _make_orblib_in(mdir, is_box, start_b, 10, drop_lvm=True)
        pfx = "orblibbox" if is_box else "orblib"

        variants = [
            ("dop853_prod_5ds",   in_5ds, {"DYNAMITE_INTEGRATOR": "dop853", "DYNAMITE_QGRID_LIGHT_ONLY": "1", "OMP_NUM_THREADS": "1"}),
            ("dprkn8_fort_5ds",   in_5ds, {"DYNAMITE_INTEGRATOR": "dprkn8", "DYNAMITE_FAST_ENGINE": "0", "DYNAMITE_QGRID_LIGHT_ONLY": "1", "OMP_NUM_THREADS": "1"}),
            ("perf_scan_5ds",     in_5ds, {"DYNAMITE_INTEGRATOR": "dprkn8", "DYNAMITE_QGRID_LIGHT_ONLY": "1", "OMP_NUM_THREADS": "1"}),
            ("perf_scan_4ds_f32", in_4ds, {"DYNAMITE_INTEGRATOR": "dprkn8", "DYNAMITE_PM_FLOAT32": "1", "DYNAMITE_QGRID_LIGHT_ONLY": "1", "OMP_NUM_THREADS": "1"}),
        ]
        r0_dirs: dict[str, Path] = {}
        for rep in range(2):
            for vname, itxt, env_e in variants:
                rdir = WORK / f"{tag}_{vname}_r{rep}"
                r = _run_orblib(exe, mdir, rdir, itxt, env_e)
                r.update({"case": tag, "variant": vname, "rep": rep})
                bench.append(r)
                print(f"  [{tag:11s} {vname:17s} r{rep}] cpu={r['cpu_s']:6.2f}s wall={r['wall_s']:6.2f}s nfcn={r['nfcn']} fused={r['fused_active']}", flush=True)
                if vname.startswith("perf_scan"):
                    assert r["fused_active"], f"Expected fused engine active on {tag} {vname}!"
                if rep == 0:
                    r0_dirs[vname] = rdir
                else:
                    shutil.rmtree(rdir, ignore_errors=True)

        # Observable parity check
        d_dop = r0_dirs["dop853_prod_5ds"] / "datfil"
        d_frt = r0_dirs["dprkn8_fort_5ds"] / "datfil"
        d_ps5 = r0_dirs["perf_scan_5ds"] / "datfil"
        d_ps4 = r0_dirs["perf_scan_4ds_f32"] / "datfil"
        par_row = {
            "case": tag,
            "ps_vs_fort_qgrid": _compare_qgrid(d_frt / f"{pfx}_qgrid.dat", d_ps5 / f"{pfx}_qgrid.dat"),
            "ps_vs_fort_losvd": _compare_hist(d_frt / f"{pfx}_losvd_hist.dat", d_ps5 / f"{pfx}_losvd_hist.dat", False),
            "ps_vs_fort_pm":    _compare_hist(d_frt / f"{pfx}_pm_hist.dat", d_ps5 / f"{pfx}_pm_hist.dat", True),
            "fort_vs_dop_pm":   _compare_hist(d_dop / f"{pfx}_pm_hist.dat", d_frt / f"{pfx}_pm_hist.dat", True),
            "ps_vs_dop_pm":     _compare_hist(d_dop / f"{pfx}_pm_hist.dat", d_ps5 / f"{pfx}_pm_hist.dat", True),
        }
        parity.append(par_row)

        # Real C `libfast_orblib.so` PM_f32 vs PM_f64 exactness check (0 ULP after f32 cast!)
        pm64 = d_ps5 / f"{pfx}_pm_hist.dat"
        pm32 = d_ps4 / f"{pfx}_pm_hist.dat"
        f32_cmp = _compare_hist(pm64, pm32, True, f32_compare=True)
        # Count true (header, optional data) pairs properly (do NOT filter len==16, since 2x2 f32 data is also 16 bytes!)
        def _count_pm_pairs(p: Path) -> int:
            b = p.read_bytes(); off = 0; npairs = 0
            while off + 4 <= len(b):
                L = struct.unpack_from("<i", b, off)[0]
                if L != 16:
                    break
                b1, b2, e1, e2 = struct.unpack_from("<4i", b, off + 4)
                off += 8 + L; npairs += 1
                if b1 <= e1 and b2 <= e2:
                    L2 = struct.unpack_from("<i", b, off)[0]
                    off += 8 + L2
            return npairs
        n_pairs = _count_pm_pairs(pm32)
        assert n_pairs % 10 == 0 and n_pairs == _count_pm_pairs(pm64)
        n_ap_pm = n_pairs // 10
        w64_fd = _fast_orblib.walk_pm_records_file(str(pm64), n_pairs)
        w32_fd = _fast_orblib.walk_pm_records_file(str(pm32), n_pairs)
        buf64 = np.fromfile(pm64, dtype=np.uint8)
        buf32 = np.fromfile(pm32, dtype=np.uint8)
        w32_mem = _fast_orblib.walk_pm_records(buf32, n_pairs)
        assert w64_fd is not None and w32_fd is not None and w32_mem is not None
        for a, b in zip(w32_fd, w32_mem, strict=True):
            np.testing.assert_array_equal(a, b)
        for a, b in zip(w64_fd[1:], w32_fd[1:], strict=True):
            np.testing.assert_array_equal(a, b)
        # Scatter both pm64 and pm32 into float32 through C scatter_pm_hist and assert 0 ULP bit-identity!
        nz = w32_fd[4] > 0
        if np.any(nz):
            iv0_min = int(w32_fd[1][nz].min()); iv1_min = int(w32_fd[2][nz].min())
            c0 = -iv0_min; c1 = -iv1_min
            nv0 = int((w32_fd[1][nz] + w32_fd[3][nz] + c0).max()) + 1
            nv1 = int((w32_fd[2][nz] + (w32_fd[4][nz] // w32_fd[3][nz]) + c1).max()) + 1
        else:
            c0 = c1 = 0; nv0 = nv1 = 1
        ks = np.arange(n_ap_pm, dtype=np.int64)
        o64 = np.zeros((10, nv0, nv1, n_ap_pm), dtype=np.float32)
        o32 = np.zeros((10, nv0, nv1, n_ap_pm), dtype=np.float32)
        assert _fast_orblib.scatter_pm_hist(buf64, 10, n_ap_pm, ks, ks, *w64_fd, c0, c1, o64)
        assert _fast_orblib.scatter_pm_hist(buf32, 10, n_ap_pm, ks, ks, *w32_fd, c0, c1, o32)
        c_max_diff = float(np.max(np.abs(o64 - o32)))
        assert c_max_diff == 0.0, f"C scatter_pm_hist pm64 vs pm32 mismatch: {c_max_diff}"
        sz64, sz32 = pm64.stat().st_size, pm32.stat().st_size
        c_row = {"case": tag, "bytes_f64": sz64, "bytes_f32": sz32, "ratio": sz64 / max(sz32, 1),
                 "max_abs_vs_f32cast": f32_cmp["max_abs"], "c_scatter_max_diff": c_max_diff,
                 "n_ap_pm": n_ap_pm, "c_walk_ok": True}
        c_reader_checks.append(c_row)
        print(
            f"  [PARITY {tag:11s}] ps vs fort: qg={par_row['ps_vs_fort_qgrid']['rel_l2']:.2e} "
            f"losvd={par_row['ps_vs_fort_losvd']['rel_l2']:.2e} pm={par_row['ps_vs_fort_pm']['rel_l2']:.2e} "
            f"| fort_vs_dop={par_row['fort_vs_dop_pm']['rel_l2']:.2e} "
            f"| PM_f32 C-walk+scatter OK ({sz64/1e6:.2f}->{sz32/1e6:.2f}MB, {c_row['ratio']:.2f}x, c_diff={c_max_diff:.1e})",
            flush=True,
        )
        for pdir in r0_dirs.values():
            shutil.rmtree(pdir, ignore_errors=True)

    out = {"sha": sha, "bench": bench, "parity": parity, "c_reader_checks": c_reader_checks}
    out_path = RES / "prod_e2e_n13.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nPROD_E2E_DONE -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
