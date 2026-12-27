"""Paper figure r1: sky-projected standardized kinematic residuals (data - model) / sigma_stat on twin linear maps.

usage: python r1_residuals.py PACK_DIR MODEL_HISTS.npz TAG [OUT_NAME]
Matches specphot-models/scripts/figstyle.py personal styling via figstyle_ocen.py.
Uses all seven fitted Paper I datasets on strictly linear [Wide | Inner (+-355")] paired sky panels
(zero radial warping), color-coded by uncertainty-normalized residuals Z = (data - model) / sigma_stat
with exact physical median and rms residuals (in km/s) annotated in each panel.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle_ocen as fs  # noqa: E402
from d2_maps import OUTER_PM_SPECS, los_moments, pm_moments, render_twin_linear_figure  # noqa: E402


def _moments(pack: Path, z: np.lib.npyio.NpzFile, set_name: str, tag: str) -> tuple[dict, dict]:
    d_hist = np.asarray(z[f"{set_name}|data"], float)
    m_hist = np.asarray(z[f"{set_name}|model|{tag}"], float)
    if set_name == "veldist":
        p = fs.uses(pack / "veldist_kinematics.ecsv")
        return los_moments(p, d_hist), los_moments(p, m_hist)
    if set_name == "rvs":
        p = fs.uses(pack / "rvs_veldist_kinematics.ecsv")
        return los_moments(p, d_hist), los_moments(p, m_hist)
    fname_map = {
        "hst_pm": "hst_veldist_pm_2dhist.npz",
        "gaia_pm": "gaia_veldist_pm_2dhist.npz",
        **{k: fn for k, fn, _ in OUTER_PM_SPECS},
    }
    p = fs.uses(pack / fname_map[set_name])
    return pm_moments(p, d_hist), pm_moments(p, m_hist)


def main() -> None:
    pack = Path(sys.argv[1])
    hists_path = Path(sys.argv[2])
    tag = sys.argv[3]
    out_name = sys.argv[4] if len(sys.argv) > 4 else "r1_residuals"

    fs.reset_inputs()
    z = np.load(fs.uses(hists_path), allow_pickle=True)

    D, M, R = {}, {}, {}
    all_sets = ("veldist", "rvs", "hst_pm", "gaia_pm", *(k for k, _, _ in OUTER_PM_SPECS))
    for s in all_sets:
        if f"{s}|model|{tag}" not in z.files:
            continue
        D[s], M[s] = _moments(pack, z, s, tag)
        n = np.maximum(np.asarray(D[s]["n"], float), 1.0)
        R[s] = {"x": D[s]["x"], "y": D[s]["y"], "R": D[s]["R"], "n": n}
        if s in ("veldist", "rvs"):
            sig = np.maximum(M[s]["s"], 1.0)
            R[s]["v"] = D[s]["v"] - M[s]["v"]
            R[s]["s"] = D[s]["s"] - M[s]["s"]
            R[s]["zv"] = R[s]["v"] / (sig / np.sqrt(n))
            R[s]["zs"] = R[s]["s"] / (sig / np.sqrt(2.0 * n))
        else:
            st, sr = np.maximum(M[s]["st"], 1.0), np.maximum(M[s]["sr"], 1.0)
            for q in ("mt", "mr", "st", "sr"):
                R[s][q] = D[s][q] - M[s][q]
            R[s]["zmt"] = R[s]["mt"] / (st / np.sqrt(n))
            R[s]["zmr"] = R[s]["mr"] / (sr / np.sqrt(n))
            R[s]["zst"] = R[s]["st"] / (st / np.sqrt(2.0 * n))
            R[s]["zsr"] = R[s]["sr"] / (sr / np.sqrt(2.0 * n))

    # Exact per-panel physical median / rms (km/s): Inner matches MUSE/HST, Wide matches Gaia RVS/PM bit-for-bit!
    notes_in: dict[str, str] = {}
    notes_out: dict[str, str] = {}
    summary: dict[str, tuple[float, float]] = {}
    for zq, pq, s_in, s_out in (
        ("zv", "v", "veldist", "rvs"),
        ("zs", "s", "veldist", "rvs"),
        ("zmt", "mt", "hst_pm", "gaia_pm"),
        ("zmr", "mr", "hst_pm", "gaia_pm"),
        ("zst", "st", "hst_pm", "gaia_pm"),
        ("zsr", "sr", "hst_pm", "gaia_pm"),
    ):
        v_in = R[s_in][pq]
        med_i, rms_i = float(np.nanmedian(v_in)), float(np.sqrt(np.nanmean(v_in**2)))
        notes_in[zq] = rf"$\Delta$: med ${med_i:+.2f}$, rms ${rms_i:.2f}$ km s$^{{-1}}$"
        v_out = R[s_out][pq]
        med_o, rms_o = float(np.nanmedian(v_out)), float(np.sqrt(np.nanmean(v_out**2)))
        tag_o = r"\textit{Gaia}" if s_out == "gaia_pm" else "RVS"
        notes_out[zq] = rf"{tag_o} $\Delta$: med ${med_o:+.2f}$, rms ${rms_o:.2f}$ km s$^{{-1}}$"
        summary[pq] = (med_i, rms_i)

    zlim = 4.0
    zticks = [-4, -2, 0, 2, 4]
    quantities = [
        ("los", "zv", "coolwarm", -zlim, zlim, zticks, r"Residual $(v_{\rm LOS,data} - v_{\rm LOS,mod})/\sigma_{\rm stat}$"),
        ("pm", "zmt", "coolwarm", -zlim, zlim, zticks, r"Residual $(v_{T,\rm data} - v_{T,\rm mod})/\sigma_{\rm stat}$"),
        ("pm", "zmr", "coolwarm", -zlim, zlim, zticks, r"Residual $(v_{R,\rm data} - v_{R,\rm mod})/\sigma_{\rm stat}$"),
        ("los", "zs", "coolwarm", -zlim, zlim, zticks, r"Residual $(\sigma_{\rm LOS,data} - \sigma_{\rm LOS,mod})/\sigma_{\rm stat}$"),
        ("pm", "zst", "coolwarm", -zlim, zlim, zticks, r"Residual $(\sigma_{T,\rm data} - \sigma_{T,\rm mod})/\sigma_{\rm stat}$"),
        ("pm", "zsr", "coolwarm", -zlim, zlim, zticks, r"Residual $(\sigma_{R,\rm data} - \sigma_{R,\rm mod})/\sigma_{\rm stat}$"),
    ]
    pdf = render_twin_linear_figure(
        pack,
        R,
        quantities,
        out_name,
        notes=notes_in,
        notes_out=notes_out,
        suptitle=r"Standardized residuals (color); annotated $\Delta = \mathrm{Data} - \mathrm{Model}$ in km s$^{-1}$ (PMs at $d = 5.494$ kpc; $+v_T$: CCW)",
    )
    print(f"saved {pdf} | {summary}")


if __name__ == "__main__":
    main()
