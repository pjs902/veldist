"""r1_resid.npz: per-aperture data and best-model moments for the residual maps.

HEAVY (reads the orbit library's histograms; see usage). Everything is read-only on PM_grid:
runs in the shadow grid (common.build_shadow), where dynamite's temporary decompressed
orblib*_pm_hist_*.dat files land. Use ENV_mkl python (the grid's env; has StellarBlackHolesMGE).

Usage:
  python extract_resid.py --dry                 # config, orblib object, data moments, synthetic self-test (no orblib read)
  python extract_resid.py --sets veldist lvm    # 1D sets only: reads the two *_losvd_hist.dat.bz2 (~1 GB decompressed)
  python extract_resid.py [--group 100]         # everything; HST/Gaia PM read in aperture groups
Output: out/r1_resid.npz (or out/r1_resid_<sets>.npz when --sets is given).

Model histogram = sum_i w_i h_i(v | aperture) over the 45000 orbits with the model's own
orbit_weights.ecsv (read directly, no re-solve), exactly maps.model_histogram; moments are then
computed from the histogram (scale-free, so the aperture normalisation drops out).
"""
import argparse, os, sys, time
import numpy as np
from common import *


def moments1d(edges, y):
    """y (nv, nap) histogram density -> M0, mean, sigma [per aperture]; NaN if empty."""
    c = 0.5 * (edges[1:] + edges[:-1]); dv = np.diff(edges)
    y = np.asarray(y, float)
    m0 = (y * dv[:, None]).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = (y * dv[:, None] * c[:, None]).sum(0) / m0
        var = (y * dv[:, None] * c[:, None] ** 2).sum(0) / m0 - mu ** 2
    bad = ~(m0 > 0)
    mu[bad] = np.nan
    return m0, mu, np.sqrt(np.where(var > 0, var, np.nan))


def moments2d(ex, ey, y):
    """y (nx, ny, nap) density on edges (ex, ey) -> raw (pm1, pm2) moments per aperture.

    Returns dict M0, m1, m2 (means), v11, v22, c12 (central second moments about the aperture mean).
    """
    cx, cy = 0.5 * (ex[1:] + ex[:-1]), 0.5 * (ey[1:] + ey[:-1])
    a = np.asarray(y, float) * (np.diff(ex)[:, None, None] * np.diff(ey)[None, :, None])
    m0 = a.sum((0, 1))
    with np.errstate(invalid="ignore", divide="ignore"):
        m1 = np.einsum("ijk,i->k", a, cx) / m0
        m2 = np.einsum("ijk,j->k", a, cy) / m0
        v11 = np.einsum("ijk,i->k", a, cx ** 2) / m0 - m1 ** 2
        v22 = np.einsum("ijk,j->k", a, cy ** 2) / m0 - m2 ** 2
        c12 = np.einsum("ijk,i,j->k", a, cx, cy) / m0 - m1 * m2
    bad = ~(m0 > 0)
    out = dict(M0=m0, m1=m1, m2=m2, v11=v11, v22=v22, c12=c12)
    for k in out:
        if k != "M0":
            out[k] = np.where(bad, np.nan, out[k])
    return out


def selftest():
    ex = np.linspace(-60, 60, 61); ey = np.linspace(-40, 40, 41)
    cx, cy = 0.5 * (ex[1:] + ex[:-1]), 0.5 * (ey[1:] + ey[:-1])
    X, Y = np.meshgrid(cx, cy, indexing="ij")
    s1, s2, r, m = 12.0, 7.0, 0.3, (3.0, -2.0)
    q = ((X - m[0]) / s1) ** 2 - 2 * r * (X - m[0]) * (Y - m[1]) / (s1 * s2) + ((Y - m[1]) / s2) ** 2
    h = np.exp(-q / (2 * (1 - r * r)))[:, :, None]
    o = moments2d(ex, ey, h)
    assert abs(o["m1"][0] - 3) < 1e-2 and abs(o["m2"][0] + 2) < 1e-2
    assert abs(np.sqrt(o["v11"][0]) - s1) < 0.05 and abs(np.sqrt(o["v22"][0]) - s2) < 0.05
    assert abs(o["c12"][0] / (s1 * s2) - r) < 2e-3
    e1 = np.linspace(-80, 80, 161)
    g = np.exp(-0.5 * ((0.5 * (e1[1:] + e1[:-1]) - 4) / 9) ** 2)[:, None]
    _, mu, sg = moments1d(e1, g)
    assert abs(mu[0] - 4) < 1e-3 and abs(sg[0] - 9) < 1e-3
    from dynamite_analysis import global_maps as gm
    # a star at +x (East) with radial = +x: angle = 0 + (PA-90) deg; unit pm1 vector must give pmR = sin(phi+PA)
    PA = np.radians(gm.PA_KIN_NGC5139)
    for phi in (0.3, 2.0, -1.2):
        x, y_ = np.cos(phi), np.sin(phi)
        a_hat = np.array([np.sin(PA), np.cos(PA)]); b_hat = np.array([-np.cos(PA), np.sin(PA)])
        for mu_sky in ([1.0, 0.0], [0.0, 1.0]):
            m1, m2 = a_hat @ mu_sky, b_hat @ mu_sky
            rt = gm.rt_moments(np.array([x]), np.array([y_]), m1, m2, 1.0, 1.0, 0.0, "x-east")
            assert abs(rt["pmR"][0] - (x * mu_sky[0] + y_ * mu_sky[1])) < 1e-9
            assert abs(rt["pmT"][0] - (-y_ * mu_sky[0] + x * mu_sky[1])) < 1e-9
    print("selftest ok: moments2d/moments1d recover the input; (pm1,pm2)->(R,T) = (E,N) radial/CCW-tangential")


def rt_block(x, y, mo, frame):
    from dynamite_analysis import global_maps as gm
    rt = gm.rt_moments(x, y, mo["m1"], mo["m2"], mo["v11"], mo["v22"], mo["c12"], frame)
    return dict(pmR=rt["pmR"], pmT=rt["pmT"], sigma_R=np.sqrt(np.where(rt["var_R"] > 0, rt["var_R"], np.nan)),
                sigma_T=np.sqrt(np.where(rt["var_T"] > 0, rt["var_T"], np.nan)), cov_RT=rt["cov_RT"])


def weighted(y, w, chunk=4000):
    """sum_i w_i y[i] in float64 without upcasting the whole (float32) array."""
    out = np.zeros(y.shape[1:])
    for i in range(0, len(w), chunk):
        out += np.tensordot(w[i:i + chunk], y[i:i + chunk].astype(np.float64), axes=(0, 0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--sets", nargs="*", default=None, help="kinematic set names (default all)")
    ap.add_argument("--group", type=int, default=100, help="apertures per read for 2D sets (peak RAM ~ 0.22 GB x group for HST)")
    a = ap.parse_args()
    selftest()
    from astropy.table import Table
    from dynamite import kinematics as dk
    from dynamite_analysis import report as rp, global_maps as gm
    c, row, _ = load_model(copy_walk=not a.dry)
    model = c.all_models.get_model_from_row(row)
    stars = c.system.get_unique_triaxial_visible_component()
    names = [k.name for k in stars.kinematic_data]
    print("kinematic sets:", names, "| model dir:", model.directory)
    w = np.asarray(Table.read(f"{SHADOW}/NGC5139_output/models/{BEST_DIR}orbit_weights.ecsv")["weights"], float)
    if os.environ.get("PFIG_WEIGHTS"):  # NPZ:KEY, e.g. a production re-solve (prod_one.py output)
        _f, _k = os.environ["PFIG_WEIGHTS"].split(":")
        w = np.asarray(np.load(_f, allow_pickle=True)[_k], float)
        print("weights from", os.environ["PFIG_WEIGHTS"], flush=True)
    out = {}
    want = a.sets or names
    orblib = None
    for si, kin in enumerate(stars.kinematic_data):
        if kin.name not in want:
            continue
        x, y = rp._bin_xy(kin)
        pm2d = isinstance(kin, dk.ProperMotions)
        out[f"{kin.name}_x"], out[f"{kin.name}_y"] = x, y
        print(f"== {kin.name}: {len(x)} apertures, {'PM 2D' if pm2d else '1D'}", flush=True)
        # ---------------- data
        if pm2d:
            frame = rp.kin_frame(kin)
            assert frame == "x-east", frame
            h = kin.as_histogram2d()
            ex, ey = h.xedg
            d = moments2d(ex, ey, h.y[0])
            drt = rt_block(x, y, d, frame)
            gm.check_rotation_sense(drt["pmR"], drt["pmT"], frame, what=f"{kin.name} data")
            for k, v in {**d, **drt}.items():
                out[f"{kin.name}_data_{k}"] = v
            out[f"{kin.name}_nstar"] = np.asarray(kin.data["nstarbin"]) if "nstarbin" in kin.data else np.zeros(len(x))
        else:
            if isinstance(kin, dk.GaussHermite):         # LVM: table moments (Gaussian v, sigma)
                out[f"{kin.name}_data_v"] = np.asarray(kin.data["v"], float)
                out[f"{kin.name}_data_sigma"] = np.asarray(kin.data["sigma"], float)
                for e in ("dv", "dsigma"):
                    if e in kin.data.colnames:
                        out[f"{kin.name}_data_{e}"] = np.asarray(kin.data[e], float)
            else:                                        # BayesLOSVD (MUSE veldist): moments of the stored LOSVD
                vc = np.asarray(kin.data.meta["vcent"], float)
                dv = vc[1] - vc[0]
                ed = np.concatenate([[vc[0] - dv / 2], vc + dv / 2])
                m0, mu, sg = moments1d(ed, np.asarray(kin.data["losvd"]).T)
                out[f"{kin.name}_data_v"], out[f"{kin.name}_data_sigma"] = mu, sg
        if a.dry:
            continue
        # ---------------- model
        if orblib is None:
            orblib = model.get_orblib()
            orblib.n_orbs = len(w)                         # skip_density reads need it (see read_vel_histograms)
        t0 = time.time()
        if pm2d:
            n_ap = len(x)
            acc = {k: np.full(n_ap, np.nan) for k in ("M0", "m1", "m2", "v11", "v22", "c12")}
            for g0 in range(0, n_ap, a.group):
                g1 = min(g0 + a.group, n_ap)
                orblib.read_vel_histograms(kin_sets=[si], skip_density=True, dtype=np.float32, ap_group=(g0, g1))
                hh = orblib.vel_histograms[si]
                ym = weighted(hh.y.reshape(len(w), -1), w).reshape(hh.y.shape[1:])
                mo = moments2d(hh.xedg[0], hh.xedg[1], ym)
                for k in acc:
                    acc[k][g0:g1] = mo[k]
                assert hh.xedg[0].shape == ex.shape and np.allclose(hh.xedg[0], ex) and np.allclose(hh.xedg[1], ey), "model/data velocity grids differ"
                orblib.vel_histograms[si] = None; hh = None; ym = None
                print(f"   {kin.name} apertures {g0}:{g1} done ({time.time() - t0:.0f} s)", flush=True)
            mrt = rt_block(x, y, acc, frame)
            for k, v in {**acc, **mrt}.items():
                out[f"{kin.name}_model_{k}"] = v
        else:
            orblib.read_vel_histograms(kin_sets=[si], skip_density=True)
            hh = orblib.vel_histograms[si]
            ym = weighted(np.asarray(hh.y), w)           # (nv, nap)
            m0, mu, sg = moments1d(np.asarray(hh.xedg, float), ym)
            out[f"{kin.name}_model_v"], out[f"{kin.name}_model_sigma"] = mu, sg
            orblib.vel_histograms[si] = None
            print(f"   {kin.name} done ({time.time() - t0:.0f} s)", flush=True)
    desc = np.array([
        f"r1_resid.npz -- per-aperture data and best-model moments for residual maps. Model: sBH_GP_grid_v4 {BEST_DIR}; weights {os.environ.get('PFIG_WEIGHTS', 'orbit_weights.ecsv')}.",
        "Per set <s> in {veldist (MUSE, 1D LOSVD), lvm (1D), hst_pm, gaia_pm (2D PM)}: <s>_x, <s>_y = aperture centres [arcsec], x-EAST / y-NORTH, relative to the cluster centre (AvdM10).",
        "1D sets: <s>_data_v, <s>_data_sigma, <s>_model_v, <s>_model_sigma [km/s]. veldist data = mean/std of the stored BayesLOSVD LOSVD; model = mean/std of the orbit-weighted LOSVD histogram; both are plain moments of a histogram on the set's velocity grid (truncated at the grid edges). Velocities relative to the systemic velocity as in the input pack.",
        "lvm: DATA v/sigma are the table's Gaussian-fit values (no h3/h4), the model v/sigma are histogram moments, so a (small) estimator difference is included; only the mean velocity v is a reliable comparison for LVM. <s>_data_dv/_dsigma = table errors if present.",
        "PM sets (units km/s; histograms on the pack's 2D grid): RAW (pm1, pm2) moments in the APERTURE frame: pm1 along the receding major axis at PA_KIN=104.3 deg (N through E), a_hat=(sin PA, cos PA) in (East, North); pm2 along b_hat=(-cos PA, sin PA). Keys <s>_{data,model}_{M0 (histogram mass; arbitrary norm), m1, m2 (means), v11, v22 (variances about the aperture mean), c12 (covariance)}.",
        "Derived radial/tangential (R,T) per aperture with global_maps.rt_moments (frame x-east, verified against the aperture file): <s>_{data,model}_{pmR, pmT (means), sigma_R, sigma_T (sqrt of variances), cov_RT}; R = away from the centre, T = counter-clockwise (E->N) tangential; NaN for an aperture exactly at the centre. For residual maps use (data - model) per aperture.",
        "<s>_nstar [n]: number of stars per PM aperture (data).",
        "All moments are plain (non-robust) moments of the histograms on a grid truncated at +-vxrange; data and model use the same grid (asserted). The model is NOT PSF/error convolved beyond what the orblib histograms contain.",
    ])
    tag = "" if a.sets is None else "_" + "_".join(a.sets)
    if a.dry:
        print("dry run: data side only ->", sorted(out)[:6], "...")
        np.savez(f"{OUT}/r1_resid_dry.npz", desc=desc, **out)
        return
    np.savez(f"{OUT}/r1_resid{tag}.npz", desc=desc, **out)
    print("wrote", f"{OUT}/r1_resid{tag}.npz")


if __name__ == "__main__":
    main()
