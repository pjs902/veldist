"""Plot helpers for the numbered MGE plots (mge/plots/NN_*.png), trimmed from the archived refit/_archive_storyboard/story_style.py.

tex(), texify(): make plain text LaTeX-safe under the user's usetex rc (unicode, %, _, ...); the rc itself is never touched.
save(fig, name, data): texify, write PLOTS/<name> (dpi 160, white) and PLOTS/<stem>.npz with the plotted data; PLOTS = $MGE_PLOTS or mge/plots.
"""
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PLOTS = Path(os.environ.get("MGE_PLOTS", Path(__file__).resolve().parents[1] / "plots"))
DPI = 160

_TEX = {"Å": r"\AA{}", "≈": r"$\approx$", "–": "--", "—": "---", "−": "$-$", "±": r"$\pm$", "σ": r"$\sigma$",
        "λ": r"$\lambda$", "Δ": r"$\Delta$", "°": r"$^\circ$", "μ": r"$\mu$", "µ": r"$\mu$", "×": r"$\times$",
        "≤": r"$\leq$", "≥": r"$\geq$", "→": r"$\rightarrow$", "″": r"$''$", "′": r"$'$", "·": r"$\cdot$",
        "<": r"$<$", ">": r"$>$", "|": r"$|$", "~": r"$\sim$", "α": r"$\alpha$", "β": r"$\beta$", "χ": r"$\chi$"}
_ESC = re.compile(r"(?<!\\)([%&#_])")
_CARET = re.compile(r"(?<!\\)\^")


def tex(s):
    """LaTeX-safe text outside $...$ (idempotent); unchanged when usetex is off or the $ are unbalanced."""
    if not isinstance(s, str) or not matplotlib.rcParams.get("text.usetex"):
        return s
    parts = re.split(r"(?<!\\)(\$[^$]*(?<!\\)\$)", s)
    if len(parts) % 2 == 0 or "$" in "".join(parts[0::2]).replace(r"\$", ""):
        return s
    out = []
    for i, p in enumerate(parts):
        if i % 2:
            out.append(p)
            continue
        p = _CARET.sub(r"\\^{}", _ESC.sub(r"\\\1", p))
        out.append("".join(_TEX.get(c, c) for c in p))
    return "".join(out)


def texify(fig):
    """Apply tex() to every Text artist of fig, including fixed tick labels."""
    from matplotlib.text import Text
    from matplotlib.ticker import FixedFormatter
    for t in fig.findobj(Text):
        if t.get_text():
            t.set_text(tex(t.get_text()))
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            for fmt in (axis.get_major_formatter(), axis.get_minor_formatter()):
                if isinstance(fmt, FixedFormatter):
                    fmt.seq = [tex(x) for x in fmt.seq]


def save(fig, name, data=None, dpi=DPI):
    """Texify, save PLOTS/<name> at dpi on white, close; with data (dict of arrays) also PLOTS/<stem>.npz. Returns the PNG path."""
    PLOTS.mkdir(parents=True, exist_ok=True)
    out = PLOTS / name
    texify(fig)
    fig.savefig(out, dpi=dpi, facecolor="white")
    plt.close(fig)
    if data is not None:
        np.savez(out.with_suffix(".npz"), **{k: np.asarray(v) for k, v in data.items()})
    print(out)
    return out
