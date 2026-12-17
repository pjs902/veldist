#!/usr/bin/env python3
"""Thin wrapper delegating to the single canonical Option-B builder (prevents split provenance)."""

from __future__ import annotations

import runpy
from pathlib import Path

CANONICAL = Path(__file__).resolve().parents[1] / "node_workspace/dr4std/option_b_ml/build_option_b_mge.py"

if __name__ == "__main__":
    runpy.run_path(str(CANONICAL), run_name="__main__")
