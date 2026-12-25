"""Raw vs smoothed pfseq (doc 19 section 7): tables and figure.

Reads pfseq_<variant>_raw.npz (the profile-optimum sequence as first built) and pfseq_<variant>.npz (rebuilt from the
smoothed structure path, nodes_cont/smooth), cont/smooth.npz and cont/[ABC]_*.npz. Prints, per variant:
  - smoothed / raw - 1 of M_dark(<r)/M_dark,tot at r = 0.5, 1, 3, 10, 30" at every smoothed node M_BH (raw interpolated);
  - monotonicity of M_dark(<r) at every node and at the log-midpoints between nodes;
  - kinkiness: max over nodes of the leave-one-out interpolation error (0.3-1000") and of |d ln M(<1")/d log10 M_BH|.
Figure figs/pfseq_smoothing.{pdf,png}. Run (node, ENV_mkl python): python compare_pfseq.py
"""

import glob
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RS = (0.5, 1.0, 3.0, 10.0, 30.0)


def seq(path: Path) -> dict:
    z = np.load(path)
    return {k: z[k] for k in z.files}


def shape(s: dict, m: float) -> np.ndarray:
    x = float(np.clip(np.log10(max(m, 100.0)), s["x_node"][0], s["x_node"][-1]))
    j = int(np.clip(np.searchsorted(s["x_node"], x) - 1, 0, len(s["x_node"]) - 2))
    t = (x - s["x_node"][j]) / (s["x_node"][j + 1] - s["x_node"][j])
    return np.exp((1 - t) * s["log_shape"][j] + t * s["log_shape"][j + 1])


def at(s: dict, sh: np.ndarray, rr: float) -> float:
    return float(np.exp(np.interp(np.log(rr), np.log(s["r_as"]), np.log(sh))))


def kinks(s: dict) -> tuple[float, float]:
    band = (s["r_as"] >= 0.3) & (s["r_as"] <= 1000.0)
    x, ls = s["x_node"], s["log_shape"]
    loo = max(
        float(np.abs(np.exp((1 - t) * ls[k - 1] + t * ls[k + 1] - ls[k])[band] - 1).max())
        for k in range(1, len(x) - 1)
        for t in [(x[k] - x[k - 1]) / (x[k + 1] - x[k - 1])]
    )
    m1 = np.array([np.interp(0.0, np.log(s["r_as"]), ls[k]) for k in range(len(x))])
    return loo, float(np.abs(np.diff(m1) / np.diff(x)).max())


def report(variant: str) -> tuple[dict, dict]:
    raw, sm = seq(HERE / f"pfseq_{variant}_raw.npz"), seq(HERE / f"pfseq_{variant}.npz")
    print(f"== {variant}: smoothed / raw - 1 of M_dark(<r)/M_dark,tot (raw interpolated at the smoothed nodes)")
    print("   M_BH   " + " ".join(f'{r:>7}"' for r in RS) + "   Mtot_s/Mtot_r-1")
    for k, m in enumerate(sm["mbh_node"]):
        a, b = shape(sm, m), shape(raw, m)
        tot_r = np.interp(sm["x_node"][k], raw["x_node"], raw["mdark_tot"])
        print(
            f"  {m:7.0f} "
            + " ".join(f"{at(sm, a, r) / at(raw, b, r) - 1:+8.3f}" for r in RS)
            + f"   {sm['mdark_tot'][k] / tot_r - 1:+.4f}"
        )
    xm = np.concatenate([sm["x_node"], 0.5 * (sm["x_node"][1:] + sm["x_node"][:-1])])
    mono = all(np.all(np.diff(shape(sm, 10.0**x)) > 0) for x in xm)
    print(f"  monotone M_dark(<r) at all {len(xm)} nodes + midpoints: {mono}")
    for nm, s in (("raw", raw), ("smoothed", sm)):
        loo, slope = kinks(s)
        print(f'  {nm:8s}: worst LOO interpolation error 0.3-1000" {loo:.3f}; max |dlnM(<1")/dlog10 M_BH| {slope:.2f}')
    return raw, sm


def main() -> None:
    seqs = {v: report(v) for v in ("base", "fsbh46")}
    sw = [seq(Path(f)) for f in sorted(glob.glob(str(HERE / "cont/[ABC]_*.npz")))]
    smp = seq(HERE / "cont/smooth.npz")
    mfine = np.geomspace(300.0, 1e5, 400)
    fig, ax = plt.subplots(1, 3, figsize=(20, 5.6))
    for s in sw:
        env = np.array([smp["lp_env"][smp["mbh"] == m][0] for m in s["mbh"]])
        ok = (s["log_post"] >= env - 1.0) & (s["mbh"] >= 300)
        ax[0].plot(s["mbh"][ok], s["x"][ok, 0], "o", color="0.6", ms=5, mec="none")
    ax[0].plot([], [], "o", color="0.6", ms=5, mec="none", label=r"sweep points ($\le 1$ nat)")
    pos = smp["mbh"] >= 300
    ax[0].plot(smp["mbh"][pos], smp["x"][pos, 0], "-", color="k", label="smoothed path")
    pro = np.load(HERE / "pf_snapshot/results/profiles_2026-12-17_converged/real_omega_cen.npz")
    pp = pro["mbh_grid"] > 0
    ax[0].plot(pro["mbh_grid"][pp], pro["joint_x"][pp, 0], "s", mfc="none", color="firebrick", label="raw optima")
    ax[0].set_ylabel(r"$\phi_0$")
    ax[0].legend(loc="lower left", fontsize=16)
    for rr, ls in ((1.0, "-"), (10.0, "--")):
        raw, sm = seqs["base"]
        ax[1].plot(mfine, [at(raw, shape(raw, m), rr) for m in mfine], ls, color="firebrick", lw=1.8)
        ax[1].plot(mfine, [at(sm, shape(sm, m), rr) for m in mfine], ls, color="k")
    ax[1].plot([], [], "-", color="firebrick", lw=1.8, label="raw")
    ax[1].plot([], [], "-", color="k", label="smoothed")
    ax[1].plot([], [], "-", color="0.5", label=r"$r = 1^{\prime\prime}$")
    ax[1].plot([], [], "--", color="0.5", label=r"$r = 10^{\prime\prime}$")
    ax[1].set_yscale("log")
    ax[1].set_ylabel(r"$M_{\rm dark}(<r)/M_{\rm dark,tot}$")
    ax[1].legend(loc="lower right", fontsize=16, ncol=2)
    ax[2].plot(smp["mbh"][pos], (smp["log_post"] - smp["lp_env"])[pos], "o-", color="k", ms=6)
    ax[2].axhline(-0.5, color="0.5", ls="--", lw=1.5)
    ax[2].set_ylabel(r"$\Delta \ln P$ (path $-$ best sweep)")
    for a, lab in zip(ax, "abc", strict=True):
        a.set_xscale("log")
        a.set_xlim(250, 1.2e5)
        a.set_xlabel(r"$M_{\rm BH}$ [M$_\odot$]")
        a.grid(ls="--", alpha=0.3)
        a.set_title(f"({lab})", loc="left")
    (HERE / "figs").mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"figs/pfseq_smoothing.{ext}")


if __name__ == "__main__":
    main()
