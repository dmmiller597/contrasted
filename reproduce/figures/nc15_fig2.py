"""Fig. 2 (v15): Option B method-family palette (nc13_fig2) with legend ordered by overall S20
accuracy (left-to-right across the two rows, matching the bar order). Panels a-d unchanged (A2, C2).

    MPLCONFIGDIR=/tmp/mpl_cache .venv/bin/python analysis/natcomms_v15/nc15_fig2.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "reproduce", ROOT / "reproduce/_compat/analysis/natcomms_v13"):
    sys.path.insert(0, str(p))

import nc13_fig2 as B  # noqa: E402  (Option B: FC.PAPER)

B.S.MS_FIGS = ROOT / "_contrasted-manuscript/figures/nc15"
B.S.MS_FIGS.mkdir(parents=True, exist_ok=True)
B.STEM = "nc15_fig2"
B.LEGEND_ORDER = list(B.bar_models()[0])  # match left-to-right bar performance order

if __name__ == "__main__":
    B.build()
