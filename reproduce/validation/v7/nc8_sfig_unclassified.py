"""Supplementary figure: the two Fig. 5 panels moved to the supplement (2026-11-17).

  a  secondary-structure elements per domain, unclassified vs TED superfamily (was Fig. 5c)
  b  domains that a looser ContrasTED cutoff would add, with the conformal bound on absent-superfamily assignments (was Fig. 5d)

Drawn by panel_c and panel_d of nc8_fig5.py, unchanged.

    uv run --frozen --no-sync python analysis/natcomms_v7/nc8_sfig_unclassified.py
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("nc8_fig5", HERE / "nc8_fig5.py")
F = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(F)
C, S = F.C, F.S


def build() -> None:
    F.SOURCE.clear()
    fig, cv = C.new_fig(42.0)
    S.letter(fig, 0.5, 1.0, "a")
    S.letter(fig, 62.0, 1.0, "b")
    F.panel_c(fig, 1.0)
    F.panel_d(fig, 1.0)
    for row in F.SOURCE:
        row["panel"] = {"c": "a", "d": "b"}[row["panel"]]
    C.save(fig, "nc8_sfig_unclassified", F.SOURCE)


if __name__ == "__main__":
    build()
