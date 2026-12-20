"""Equal nuisance design for Grid v5: identical Sobol design for Cored and CMC-5e3.

Coordinates: log10 M_BH in [2, 4.7]; rscale in [2/3, 4/3] x family best; M_dark in [1.9, 3.2] x 1e5 Msun (same
physical range for both families, converted to mscale); ml in [2.10, 2.26]. q = 0.42, p = 0.990, u = 0.999 fixed.
Plus 3 replicate centres x 3 seeds per family to measure sigma_mc. Writes data/spec_v5_{cored,compact}.json.
"""

import json
from pathlib import Path

import numpy as np
from scipy.stats import qmc

OUT = Path(__file__).parent / "data"
FAMILY = {"cored": ("v5c", 2.10, 1.0e5), "compact": ("v5k", 1.00, 46782.5)}  # prefix, best rscale, M0 of dark MGE
LO = np.array([2.0, 2.0 / 3.0, 1.9e5, 2.10])
HI = np.array([4.7, 4.0 / 3.0, 3.2e5, 2.26])
M_SOBOL, SEED = 6, 20261220  # 2^6 = 64 points (Sobol balance needs a power of 2)
CENTRES_LOG_MBH, REP_SEEDS = (2.0, 4.0, 4.342), (4242, 42, 1337)


def spec(pid: str, x: np.ndarray, r_best: float, m0: float, seed: int) -> dict:
    return {
        "id": pid, "m_bh": round(10 ** x[0], 1), "mscale_sbh": round(x[2] / m0, 4),
        "rscale_sbh": round(x[1] * r_best, 4), "q": 0.42, "p": 0.99, "u": 0.999, "ml": round(x[3], 4), "seed": seed,
    }  # fmt: skip


def main() -> None:
    unit = qmc.Sobol(d=4, scramble=True, rng=SEED).random_base2(M_SOBOL)
    pts = qmc.scale(unit, LO, HI)
    mid = 0.5 * (LO + HI)
    for fam, (pre, r_best, m0) in FAMILY.items():
        specs = [spec(f"{pre}_s{i:03d}", x, r_best, m0, 4242) for i, x in enumerate(pts)]
        for j, lm in enumerate(CENTRES_LOG_MBH):
            x = np.array([lm, *mid[1:]])
            specs += [spec(f"{pre}_rep{j}_seed{s}", x, r_best, m0, s) for s in REP_SEEDS]
        ids = [s["id"] for s in specs]
        assert len(ids) == len(set(ids))
        (OUT / f"spec_v5_{fam}.json").write_text(json.dumps(specs, indent=1) + "\n")
        print(fam, len(specs), "models")


if __name__ == "__main__":
    main()
