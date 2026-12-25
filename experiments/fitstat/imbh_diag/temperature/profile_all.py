"""M_BH profile (raw and tempered) over all per-shell-decomposed Grid v3 models."""

import json
from pathlib import Path

from tempered_chi2 import _taus, tempered_m2lnl

HERE = Path(__file__).parent
EDGES = [0, 300, 1e3, 3e3, 1e4, 1.5e4, 2e4, 2.5e4, 3e4, 4e4, 5e4, 7e4, 1e6]


def main() -> None:
    cal = json.loads((HERE / "tau_table.json").read_text())
    dec = json.loads((HERE / "grid_v3_decomp_all.json").read_text())["models"]
    pool = {
        k: (m["params"]["m_bh"], {ds: {s: v["chi2_kin"] for s, v in d["shells"].items()} for ds, d in m["datasets"].items()})
        for k, m in dec.items()
    }
    taus = _taus(cal)
    rows = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:], strict=True):
        sel = {k: v for k, v in pool.items() if lo <= v[0] < hi}
        if sel:
            rows.append({"bin": [lo, hi], "n": len(sel), **{n: min(tempered_m2lnl(v[1], t) for v in sel.values()) for n, t in taus.items()}})
    for n in taus:
        best = min(r[n] for r in rows)
        for r in rows:
            r[n] -= best
    (HERE / "profile_all.json").write_text(json.dumps({"n_models": len(pool), "rows": rows}, indent=1))
    print(f"{len(pool)} models; Delta(-2lnL) vs best, per M_BH bin (best model in bin)")
    print("bin".ljust(16), "n".rjust(4), *[n.rjust(12) for n in taus])
    for r in rows:
        print(f"{r['bin'][0]:>7.0f}-{r['bin'][1]:<7.0f}", f"{r['n']:4d}", *[f"{r[n]:12.1f}" for n in taus])


if __name__ == "__main__":
    main()
