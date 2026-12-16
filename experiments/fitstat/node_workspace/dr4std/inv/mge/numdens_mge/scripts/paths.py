"""Layout of numdens/mge: the one place that knows where things live.  Imported by every script (scripts/ is on sys.path)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # numdens/mge
SCRIPTS, DATA, PRODUCTS, PLOTS, DOCS = (ROOT / d for d in ("scripts", "data", "products", "plots", "docs"))
LIT = DATA / "literature"                           # digitised literature (Geyer+83, Calamida+20, Renuka)
PREV = DATA / "previous"                            # earlier Refits read as start points / comparisons
