"""Fig. 4 (v15): Clean single-example layout (nc11_fig4 geometry + teal/plum L. donovani USB1
matching locked Fig. 3e), with 'Same topology, other superfamily' in panels a-b updated to forest
green (#5b7314) to match locked Fig. 2b. (Human ESCO2 moves to a dedicated Supplementary Figure.)

    MPLCONFIGDIR=/tmp/mpl_cache .venv/bin/python analysis/natcomms_v15/nc15_fig4.py
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, ROOT / "reproduce/_compat/analysis/natcomms_v6", ROOT / "reproduce/_compat/analysis/natcomms_v10", ROOT / "reproduce/_compat/analysis/natcomms_v11", ROOT / "reproduce"):
    sys.path.insert(0, str(p))

import common as C  # noqa: E402
import nc11_fig4 as N11  # noqa: E402
from figs import colors as FC  # noqa: E402

V, F4 = N11.V, N11.F4
P = FC.PAPER

# Match locked Fig. 2b: Same superfamily = gold, Same topology = forest green (#5b7314)
F4.HOM = V.HOM = P["same_superfamily"]
F4.ANA = V.ANA = P["same_topology"]
F4.NAVY = V.NAVY = P["contrasted"]
F4.INK = V.INK = FC.INK

N11.S.MS_FIGS = ROOT / "_contrasted-manuscript/figures/nc15"
N11.S.MS_FIGS.mkdir(parents=True, exist_ok=True)
N11.STEM = "nc15_fig4"

_orig_T = C.T


def _patched_T(ax, x, y, text, *args, **kwargs):
    if text == "TM-score 0.52 · identity 9%":
        text = "TM-score 0.52 · sequence identity 9%"
    return _orig_T(ax, x, y, text, *args, **kwargs)


C.T = _patched_T

if __name__ == "__main__":
    N11.build()
