"""Count bins whose inputs differ from production, per selection (no fitting)."""
import json
import pickle

import numpy as np

import build_t3_pack as B

out = {}
for s in ("prod_fast", "quality"):
    st = B.load_hst_stars(B.selection_mask(s))
    bins, meta = B.stars_to_bins(st["x"], st["y"], st["pm1"], st["pm2"], st["cov"])
    ch = [i for i, bd in enumerate(bins)
          if pickle.load((B.PROD_CKPT / f"bin_{i:04d}.pkl").open("rb"))["key"] != B._key(i, bd)]
    n = np.array([len(b["pm1"]) for b in bins])
    r = [float(np.hypot(meta["bins"][i]["xbin"], meta["bins"][i]["ybin"])) for i in ch]
    out[s] = {"n_stars": int(n.sum()), "n_changed": len(ch), "changed": [(i, int(n[i]), round(rr, 1)) for i, rr in zip(ch, r)][:20]}
print(json.dumps(out))
(B.HERE / "plan_check.json").write_text(json.dumps(out, indent=1))
