"""T1 analysis: per-bundle histogram distances, code vs phase, plus energy conservation.

For each (family, shell) and each orbit bundle j:
  code  = L1(legacy_s0, turbo_s0)                                  same phases, different integration
  phase = mean(L1(legacy_s0, legacy_s1), L1(turbo_s0, turbo_s1))   same code, different phases
L1 is summed over all apertures and velocity bins of the normalised histograms
(LOSVD 1D sets, PM 2D sets) and over qgrid light cells.
Coherent bias: L1 of the bundle-summed difference (noise averages down, bias does not).
code/phase ~ 1 means the code change is indistinguishable from re-sampling the phases;
>> 1 means the integration change alters the time-averaged orbit beyond sampling noise.
"""
import glob
import json
import re
import struct
import sys

import numpy as np

D = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/audit_turbo/orbit_potential/t1"
HDR = {"losvd_hist": 1, "pm_hist": 0, "qgrid": 5}
SPAN1, SPAN2 = 60, 16  # half-widths of the dense velocity index range (LVM 107 bins, PM 27x27)


def records(path):
    b = open(path, "rb").read()
    p, out = 0, []
    while p < len(b):
        n = struct.unpack_from("<i", b, p)[0]
        if struct.unpack_from("<i", b, p + 4 + n)[0] != n:
            raise ValueError(f"bad record marker in {path} at {p}")
        out.append(b[p + 4:p + 4 + n])
        p += 8 + n
    while out and len(out[-1]) == 1:  # 1-byte end-of-file marker record written by output_stop
        out.pop()
    return out


def dense_hist(path, two_d, n_orb):
    recs = records(path)[HDR["pm_hist" if two_d else "losvd_hist"]:]
    pairs, k = [], 0
    while k < len(recs):
        if two_d:
            b1, b2, e1, e2 = struct.unpack("<4i", recs[k])
            v = None
            if b1 <= e1 and b2 <= e2:
                k += 1
                v = np.frombuffer(recs[k], "<f8").reshape((e1 - b1 + 1, e2 - b2 + 1), order="F")
            pairs.append((b1, b2, v))
        else:
            b, e = struct.unpack("<2i", recs[k])
            v = None
            if b <= e:
                k += 1
                v = np.frombuffer(recs[k], "<f8")
            pairs.append((b, v))
        k += 1
    if len(pairs) % n_orb:
        raise ValueError(f"{path}: {len(pairs)} aperture records not divisible by {n_orb} bundles")
    npo = len(pairs) // n_orb
    shape = (2 * SPAN2 + 1, 2 * SPAN2 + 1) if two_d else (2 * SPAN1 + 1,)
    out = np.zeros((n_orb, npo) + shape)
    for idx, pr in enumerate(pairs):
        j, a = divmod(idx, npo)
        if two_d:
            b1, b2, v = pr
            if v is not None:
                if min(b1, b2) < -SPAN2 or max(b1 + v.shape[0], b2 + v.shape[1]) > SPAN2 + 1:
                    raise ValueError(f"{path}: 2D index outside +-{SPAN2}")
                out[j, a, SPAN2 + b1:SPAN2 + b1 + v.shape[0], SPAN2 + b2:SPAN2 + b2 + v.shape[1]] = v
        else:
            b, v = pr
            if v is not None:
                if b < -SPAN1 or b + v.size > SPAN1 + 1:
                    raise ValueError(f"{path}: 1D index outside +-{SPAN1}")
                out[j, a, SPAN1 + b:SPAN1 + b + v.size] = v
    return out.reshape(n_orb, -1)


def qgrid_light(path, n_orb):
    recs = records(path)[HDR["qgrid"]:]
    if len(recs) != 3 * n_orb:
        raise ValueError(f"{path}: {len(recs)} records, expected {3 * n_orb}")
    out = []
    for j in range(n_orb):
        a = np.frombuffer(max(recs[3 * j:3 * j + 3], key=len), "<f8")
        n_ql = 16 if a.size % 16 == 0 else 1
        out.append(a.reshape((n_ql, -1), order="F")[0])
    return np.array(out)


def load(run, fam, n_orb):
    return {
        "losvd": dense_hist(f"{run}/datfil/{fam}_losvd_hist.dat", False, n_orb),
        "pm": dense_hist(f"{run}/datfil/{fam}_pm_hist.dat", True, n_orb),
        "qgrid": qgrid_light(f"{run}/datfil/{fam}_qgrid.dat", n_orb),
    }


def energy(run, fam):
    de, retries, failed = [], 0, 0
    for line in open(f"{run}/datfil/{fam}.log", errors="replace"):
        if line.startswith(" AUDIT_E"):
            de.append(abs(float(line.split()[3])))
        elif "Retrying orbit" in line:
            retries += 1
        elif "failed. Energy" in line:
            failed += 1
    de = np.array(de) if de else np.array([np.nan])
    return {"n": int(de.size), "dE_p50": float(np.nanmedian(de)), "dE_p99": float(np.nanpercentile(de, 99)),
            "dE_max": float(np.nanmax(de)), "retries": retries, "failed": failed}


def main():
    runs = sorted(glob.glob(f"{D}/legacy_s0.0_*"))
    if not runs:
        sys.exit("no runs")
    summary = {}
    keys = ("losvd", "pm", "qgrid")
    tot = {k: {"code": 0.0, "phase": 0.0, "bias_code": 0.0, "bias_phase": 0.0} for k in keys}
    for r in runs:
        tag = r.split("legacy_s0.0_")[1]
        fam = tag.split("_E")[0]
        n_orb = int(re.search(r"(\d+)\s+\[orbits to integrate", open(f"{r}/infil/{fam}.in").read()).group(1))
        L0, L1_ = load(r, fam, n_orb), load(f"{D}/legacy_s0.5_{tag}", fam, n_orb)
        T0, T1 = load(f"{D}/turbo_s0.0_{tag}", fam, n_orb), load(f"{D}/turbo_s0.5_{tag}", fam, n_orb)
        row = {}
        for k in keys:
            code = np.abs(L0[k] - T0[k]).sum(1)
            phase = 0.5 * (np.abs(L0[k] - L1_[k]).sum(1) + np.abs(T0[k] - T1[k]).sum(1))
            ratio = code / np.where(phase > 0, phase, np.nan)
            bias_c = float(np.abs((L0[k] - T0[k]).sum(0)).sum())
            bias_p = float(0.5 * (np.abs((L0[k] - L1_[k]).sum(0)).sum() + np.abs((T0[k] - T1[k]).sum(0)).sum()))
            row[k] = {"code_med": float(np.median(code)), "phase_med": float(np.median(phase)),
                      "ratio_med": float(np.nanmedian(ratio)), "ratio_max": float(np.nanmax(ratio)),
                      "bias_code": bias_c, "bias_phase": bias_p}
            for name, v in (("code", code.sum()), ("phase", phase.sum()), ("bias_code", bias_c), ("bias_phase", bias_p)):
                tot[k][name] += float(v)
        row["energy_legacy"] = energy(r, fam)
        row["energy_turbo"] = energy(f"{D}/turbo_s0.0_{tag}", fam)
        summary[tag] = row
        print(f"{tag:16s} " + "  ".join(
            f"{k}: code/phase med {row[k]['ratio_med']:.2f} max {row[k]['ratio_max']:.2f} "
            f"bias {row[k]['bias_code']:.3g}/{row[k]['bias_phase']:.3g}" for k in keys))
        el, et = row["energy_legacy"], row["energy_turbo"]
        print(f"{'':16s} |dE/E| p50/p99/max legacy {el['dE_p50']:.1e}/{el['dE_p99']:.1e}/{el['dE_max']:.1e}"
              f" (retries {el['retries']}, failed {el['failed']})  turbo {et['dE_p50']:.1e}/{et['dE_p99']:.1e}/"
              f"{et['dE_max']:.1e} (retries {et['retries']}, failed {et['failed']})")
    print("TOTAL " + "  ".join(f"{k}: sum code/phase {v['code'] / v['phase']:.3f}, coherent bias code/phase "
                                f"{v['bias_code'] / v['bias_phase']:.3f}" for k, v in tot.items()))
    json.dump({"per_run": summary, "total": tot}, open(f"{D}/summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
