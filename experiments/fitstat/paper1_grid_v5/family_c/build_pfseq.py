"""Build pfseq_<variant>.npz (M_BH-dependent NS+sBH shape sequence) from nodes/<variant>_*.npz and verify it.

Dark component = NS + sBH species (limepy bins 11-14); WD and MS are left to ml x light (see doc 19 for why and the
measured WD-vs-light shape mismatch printed below). Radii: pc -> arcsec at the phaseflow-limepy distance (D_PC 5430,
the distance its angular data were converted with), so the profile is kept in angle; DYNAMITE then reads arcsec at 5494.
Checks printed: per-node MGE accuracy (0.3-1000"), leave-one-node-out interpolation error, %10.2f rounding of
parameters_pot.in at the smallest mscale and largest ml, WD and NS+sBH vs light-tracer enclosed-mass shapes.
Writes the reference MGE (M_BH = 20k) DYNAMITE needs as the config's mge_pot file (replaced per model by pfseq.install).
Run (node, numpy/scipy env): python build_pfseq.py
"""

import glob
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NODES = os.environ.get("PFSEQ_NODES", "nodes")  # nodes_cont/smooth: the smoothed path (doc 19 section 7)
sys.path.insert(0, str(HERE))
import pfseq  # noqa: E402

R_AS = np.geomspace(0.03, 3000.0, 600)
DARK = slice(11, 15)  # NS + 3 sBH bins
LIGHT, WD = 8, slice(9, 11)  # heaviest MS bin (turn-off, carries the giants' light), 2 WD bins


def load(variant: str) -> list[dict]:
    out = []
    for f in sorted(glob.glob(str(HERE / f"{NODES}/{variant}_*.npz"))):
        z = np.load(f)
        assert bool(z["converged"]), f
        r_as = z["r_pc"] / (float(z["d_pc"]) * np.pi / 648000.0)
        out.append({k: z[k] for k in z.files} | {"r_as": r_as})
    return out


def enc(n: dict, sl) -> np.ndarray:
    m = np.atleast_2d(n["mcj"][sl]).sum(0)
    return np.exp(np.interp(np.log(R_AS), np.log(n["r_as"][1:]), np.log(np.maximum(m[1:], 1e-300))))


def main() -> None:
    for variant in ("base", "fsbh46"):
        nodes = load(variant)
        mbh = np.array([float(n["mbh"]) for n in nodes])
        o = np.argsort(mbh)
        nodes, mbh = [nodes[i] for i in o], mbh[o]
        mdark = np.array([enc(n, DARK) for n in nodes])
        tot = np.array([float(n["mcj"][DARK, -1].sum()) for n in nodes])
        log_shape = np.log(mdark / tot[:, None])
        x = np.log10(np.maximum(mbh, 100.0))
        np.savez(
            HERE / f"pfseq_{variant}.npz",
            r_as=R_AS,
            x_node=x,
            mbh_node=mbh,
            log_shape=log_shape,
            mdark_tot=tot,
            msbh_tot=np.array([float(n["mcj"][12:15, -1].sum()) for n in nodes]),
            joint_ll=np.array([float(n["joint_ll"]) for n in nodes]),
        )
        pfseq._seq.cache_clear()
        pfseq.unit_mge.cache_clear()
        band = (R_AS >= 0.3) & (R_AS <= 1000.0)
        print(
            f"== {variant}: {len(nodes)} nodes, M_dark(NS+sBH) {tot.min():.4g}-{tot.max():.4g} Msun "
            f"(mscale_ref {tot.min() / 1e5:.2f}-{tot.max() / 1e5:.2f})"
        )
        worst_fit, worst_loo = 0.0, 0.0
        for k, mb in enumerate(mbh):
            r, s = pfseq.shape(mb, variant)
            assert np.allclose(s, mdark[k] / tot[k], rtol=1e-10)
            i, sg, err = pfseq.fit_mge(r, s)
            f = float(np.abs(err[band]).max())
            worst_fit = max(worst_fit, f)
            loo = np.nan
            if 0 < k < len(nodes) - 1:  # predict node k from k-1 and k+1
                t = (x[k] - x[k - 1]) / (x[k + 1] - x[k - 1])
                pred = np.exp((1 - t) * log_shape[k - 1] + t * log_shape[k + 1])
                loo = float(np.abs(pred[band] / s[band] - 1).max())
                worst_loo = max(worst_loo, loo)
            mtot = (2 * np.pi * 0.9999 * (sg * pfseq.AS) ** 2 * i).sum()
            # parameters_pot.in writes I/ml with %10.2f: smallest mscale (0.5) and largest ml (3.4)
            irnd = np.round(i * 0.5 / 3.4, 2) * 3.4 / 0.5
            xg = R_AS[:, None] / (np.sqrt(2) * sg[None, :])
            from scipy.special import erf  # noqa: PLC0415

            am = erf(xg) - 2 / np.sqrt(np.pi) * xg * np.exp(-(xg**2))
            rnd = float(np.abs((am @ irnd) / (am @ i) - 1)[band].max())
            sb = {rr: float(np.interp(rr, R_AS, s)) * tot[k] for rr in (1, 3, 10, 30, 100)}
            print(
                f"  M_BH {mb:7.0f} nG {len(i):2d} unit {mtot:.6g} fit {f:.4f} LOO {loo:.4f} round {rnd:.1e} "
                f'M_dark(<1,3,10,30,100") ' + " ".join(f"{v:.3g}" for v in sb.values())
            )
        print(f'  worst MGE fit {worst_fit:.4f}, worst LOO interpolation {worst_loo:.4f} over 0.3-1000"')
        for k in (0, list(mbh).index(20000.0)):
            n = nodes[k]
            sh = {
                nm: enc(n, sl) / float(np.atleast_2d(n["mcj"][sl]).sum(0)[-1])
                for nm, sl in (("light", LIGHT), ("WD", WD), ("NS+sBH", DARK))
            }
            print(
                f'  shapes M(<r)/M_tot at M_BH {mbh[k]:.0f}, r = 3,10,30,100,300": '
                + "; ".join(
                    f"{nm} " + " ".join(f"{np.interp(rr, R_AS, v):.4f}" for rr in (3, 10, 30, 100, 300))
                    for nm, v in sh.items()
                )
            )
            wd_tot = float(n["mcj"][WD, -1].sum())
            exc = {
                rr: wd_tot * (np.interp(rr, R_AS, sh["WD"]) - np.interp(rr, R_AS, sh["light"])) for rr in (10, 30, 100)
            }
            print(
                '    WD excess over light-traced WD (Msun) at 10,30,100": '
                + " ".join(f"{v:.3g}" for v in exc.values())
                + "; NS+sBH at same r: "
                + " ".join(f"{np.interp(rr, R_AS, sh['NS+sBH']) * tot[k]:.3g}" for rr in (10, 30, 100))
            )
        i, sg, q = pfseq.unit_mge(20000.0, variant)
        hdr = (
            "# %ECSV 1.0\n# ---\n# datatype:\n# - {name: I, unit: solMass / pc2, datatype: float64}\n"
            "# - {name: sigma, unit: arcsec, datatype: float64}\n# - {name: q, datatype: float64}\n"
            "# - {name: PA_twist, datatype: float64}\n# meta: !!omap\n"
            f"# - comments: ['pfseq {variant} reference (M_BH 20000) NS+sBH unit 1e5 Msun at D=5.494 kpc; "
            "REPLACED PER MODEL by family_c/pfseq.py (M_BH-dependent shape)']\n# schema: astropy-2.0\nI sigma q PA_twist\n"
        )
        (HERE / f"mge_pfseq_{variant}_ref20k_unit1e5.ecsv").write_text(
            hdr + "".join(f"{float(a):.10g} {float(b):.10g} 0.9999 0.0\n" for a, b in zip(i, sg, strict=True))
        )


if __name__ == "__main__":
    main()
