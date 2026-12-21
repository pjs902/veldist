"""Make fast_star_lik and the paper1_grid_v3 helpers importable for pytest."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "paper1_grid_v3")]
