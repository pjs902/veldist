"""Family C hook check (node, run_v5.sh env, < 1 min): load the generated config, install pfseq, pickle the config to a
forkserver worker (as DYNAMITE's model pool does), write parameters_pot.in with DYNAMITE's own orblib writer at several
M_BH, read back the sBH Gaussians and compare M_dark(<r) with pfseq.shape x 1e5 x mscale. Writes only verify/.
Usage: python verify_hook.py config_pfseq_prod_triax.yaml
"""

import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
from scipy.special import erf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import pfseq  # noqa: E402

RR = np.array([0.3, 1, 3, 10, 30, 100, 300, 1000.0])


def menc(i, s, q):
    x = RR[:, None] / (np.sqrt(2) * s[None, :])
    return (2 * np.pi * q * (s * pfseq.AS) ** 2 * i * (erf(x) - 2 / np.sqrt(np.pi) * x * np.exp(-(x**2)))).sum(1)


def work(args):
    config, row, k = args
    from dynamite.orblib import LegacyOrbitLibrary

    sbh = config.system.get_sbh_component()
    path = HERE / f"verify/m{k}/infil/"
    path.mkdir(parents=True, exist_ok=True)
    LegacyOrbitLibrary(config=config, mod_dir=str(path.parent), parset=row).create_fortran_input_orblib(str(path) + "/")
    lines = (path / "parameters_pot.in").read_text().splitlines()
    n = int(lines[0].split()[0])
    tab = np.array([[float(v) for v in ln.split()[:4]] for ln in lines[1 : 1 + n]])
    nst = len(config.system.get_unique_triaxial_visible_component().mge_pot.data)
    d = tab[nst:]
    return type(sbh).__name__, nst, len(d), menc(d[:, 0] * row["ml"], d[:, 1], d[:, 2])


def main():
    import dynamite as dyn

    cfg = Path(sys.argv[1])
    config = dyn.config_reader.Configuration(
        str(cfg), reset_logging=True, user_logfile=False, reset_existing_output=False
    )
    family = cfg.name.split("_")[1]
    pfseq.install(config, family)
    import v5_driver

    ad = v5_driver.ParAdapterV5(config)
    u = ad.sample_sobol(8, seed=1)[0]
    tasks = []
    for k, (mb, ms, rs) in enumerate(
        [(500.0, 4.0, 1.0), (20000.0, 4.0, 1.0), (45000.0, 2.0, 1.1), (21000.0, 4.0, 1.0)]
    ):
        row = ad.unit_to_row(u, 0)
        row.update({"m-bh": mb, "mscale-sbh": ms, "rscale-sbh": rs})
        tasks.append((config, row, k))
    with mp.get_context("forkserver").Pool(2) as p:
        out = p.map(work, tasks)
    for (_, row, _k), (cls, nst, nd, m) in zip(tasks, out, strict=True):
        r, s = pfseq.shape(row["m-bh"], pfseq.VARIANTS[family])
        ref = np.interp(RR / row["rscale-sbh"], r, s) * 1e5 * row["mscale-sbh"]
        print(
            f"M_BH {row['m-bh']:7.0f} ms {row['mscale-sbh']} rs {row['rscale-sbh']} ml {row['ml']:.3f}: worker class {cls}, "
            f'{nst} star + {nd} sBH Gaussians; max|M_file/M_seq-1| over 0.3-1000" {np.abs(m / ref - 1).max():.2e}; '
            f'M(<1,10,100") {m[1]:.4g} {m[3]:.4g} {m[5]:.4g}'
        )


if __name__ == "__main__":
    main()
