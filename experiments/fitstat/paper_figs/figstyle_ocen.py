"""Shared plot style and provenance helpers for Omega Centauri Paper I figures.

Matches the personal styling from specphot-models/scripts/figstyle.py:
- Inherits ~/.matplotlib/matplotlibrc with zero rcParams overrides.
- No panel titles, no grids, no boxed notes, frameless legends above panels,
  plain (a), (b), ... panel letters, large readable text, black-edged points.
- WIDE = 14.0 in (two-column), COLUMN = 7.0 in (single-column) so rc text
  prints at ~11 pt at ApJ page width.
- save() writes vector PDF + PNG preview + JSON input-fingerprint manifest.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from collections.abc import Iterable
from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.figure import Figure

REPO_ROOT = Path(__file__).resolve().parents[3]
PAPER_DIR = Path("/Users/pesmith/research/oCen_Dynamite_Paper_I")
FIG_OUT = PAPER_DIR / "figures"

WIDE, COLUMN = 14.0, 7.0  # drawn width [inch] for two-column and single-column ApJ figures

# Exact Tol / ColorBrewer palette shared with specphot-models/scripts/figstyle.py
PALETTE = {
    "rose": "#BB5566",
    "ochre": "#DDAA33",
    "blue": "#4477AA",
    "teal": "#1b9e77",
    "orange": "#d95f02",
    "black": "#000000",
    "grey": "#666666",
}

# Dataset semantic color map (consistent across every Paper I figure)
DATASET_COLOR = {
    "hst_pm": PALETTE["blue"],
    "gaia_pm": PALETTE["orange"],
    "muse": PALETTE["teal"],
    "rvs": PALETTE["rose"],
    "outer": PALETTE["ochre"],
    "model": PALETTE["black"],
}

TWO = (PALETTE["teal"], PALETTE["orange"])
THREE = (PALETTE["blue"], PALETTE["ochre"], PALETTE["rose"])
BAND = 0.3

_used: set[Path] = set()


def reset_inputs() -> None:
    """Clear registered input paths before starting a new figure."""
    _used.clear()


def fingerprint(path: Path) -> str:
    """Size and SHA-256 of the first and last MiB for fast provenance checks."""
    size = path.stat().st_size
    with path.open("rb") as fh:
        head = fh.read(1 << 20)
        fh.seek(max(size - (1 << 20), 0))
        return f"{size}-{hashlib.sha256(head + fh.read()).hexdigest()[:16]}"


def uses(path: str | Path) -> Path:
    """Register a figure input path for provenance tracking and return it."""
    full = Path(path).resolve()
    _used.add(full)
    return full


def letters(axes: Iterable[Axes], *, on_map: bool = False, start: int = 0) -> None:
    """Write (a), (b), ... in the top-left corner; on_map adds a pale semi-transparent backing."""
    box = {"boxstyle": "square,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.75} if on_map else None
    for i, ax in enumerate(axes, start):
        ax.text(0.03, 0.97, f"({chr(97 + i)})", transform=ax.transAxes, ha="left", va="top", bbox=box, zorder=20)


def legend_above(fig: Figure, ax: Axes | None = None, ncol: int = 3, *, handles=None, labels=None) -> None:
    """Place one frameless legend centered above all panels."""
    if handles is None or labels is None:
        if ax is None:
            msg = "Provide ax or both handles and labels"
            raise ValueError(msg)
        handles, labels = ax.get_legend_handles_labels()
    if fig.get_layout_engine() is not None:
        fig.legend(handles, labels, loc="outside upper center", ncol=ncol, frameon=False, borderaxespad=0.2)
        return
    top = max(a.get_position().y1 for a in fig.axes)
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, top), ncol=ncol, frameon=False)


def save(fig: Figure, name: str, out_dir: Path | None = None) -> Path:
    """Save <name>.pdf, <name>.png, and <name>.json provenance manifest."""
    dest = out_dir or FIG_OUT
    dest.mkdir(parents=True, exist_ok=True)
    pdf_path = dest / f"{name}.pdf"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(dest / f"{name}.png", dpi=180, bbox_inches="tight")
    inputs = {}
    for p in sorted(_used):
        if p.is_file():
            try:
                key = os.path.relpath(p, REPO_ROOT)
            except ValueError:
                key = str(p)
            inputs[key] = fingerprint(p)
    record = {"script": Path(sys.argv[0]).name, "inputs": inputs}
    (dest / f"{name}.json").write_text(json.dumps(record, indent=1) + "\n")
    _used.clear()
    return pdf_path
