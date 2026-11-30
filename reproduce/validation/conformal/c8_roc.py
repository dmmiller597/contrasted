"""Draft ROC-style comparison on the H50 model: recall on 1,491 known-superfamily queries (correct superfamily) against the share of 1,401 withheld domains
assigned any superfamily. ContrasTED sweeps the distance cutoff t; Foldseek sweeps the minimum TM-score s of the HomCheck rule (E <= 0.01, coverage >= 0.6).
Curves are the stored G1 operating curves (the same ones behind the manuscript's Foldseek comparison).

    uv run --frozen --no-sync python analysis/natcomms_v6/conformal/c8_roc.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common as C  # noqa: E402

S = C.S
ROOT = HERE.parents[2]
G = ROOT / "outputs/natcomms_figures_2026-10-29/ws_g_fig3_calibration/g1_operating_curves"
OUT = ROOT / "outputs/natcomms_v6/conformal"
XMAX = 0.10  # partial area up to 10% false assignment


def prep(g: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    g = g.sort_values(["withheld_rate", "known_recall"])
    x, y = g["withheld_rate"].to_numpy(), g["known_recall"].to_numpy()
    y = np.maximum.accumulate(y)  # best recall reachable at or below each false-assignment rate
    return np.r_[0.0, x], np.r_[0.0, y]


def partial(x, y, m=XMAX):
    xs = np.r_[x[x <= m], m]
    ys = np.r_[y[x <= m], y[x <= m][-1]]  # step: recall stays at the last reachable value
    return float(np.sum(np.diff(xs) * ys[:-1]) / m)


def main() -> None:
    cur = pd.read_csv(G / "g1_curves.tsv", sep="\t")
    cur = cur[cur["head"] == "H50"]
    pts = pd.read_csv(G / "g1_operating_points.tsv", sep="\t")
    pts = pts[pts["head"] == "H50"].set_index(["arm", "setting"])
    xc, yc = prep(cur[cur.arm == "contrasted"])
    xf, yf = prep(cur[cur.arm == "foldseek"])
    pc, pf = pts.loc[("contrasted", "d <= 0.25")], pts.loc[("foldseek", "s = 0.58")]
    ac, af = partial(xc, yc), partial(xf, yf)
    print(f"normalised partial area (0-{100 * XMAX:.0f}% false assignment): ContrasTED {ac:.3f}  Foldseek {af:.3f}")
    print(f"ContrasTED d<=0.25: {100 * pc.withheld_rate:.1f}% / {100 * pc.known_recall:.1f}%;  Foldseek HomCheck s=0.58: {100 * pf.withheld_rate:.1f}% / {100 * pf.known_recall:.1f}%")
    print(f"max reachable: ContrasTED {100 * yc.max():.1f}% recall; Foldseek {100 * yf.max():.1f}% (at {100 * xf[np.argmax(yf)]:.1f}% false)")

    fig, cv = C.new_fig(82.0)
    ax = S.axes_mm(fig, 16, 8, 92, 62)
    ax.axvspan(0, 100 * XMAX, color="#F3F3F3", lw=0, zorder=0)
    ax.plot(100 * xf, 100 * yf, color=C.SKY, lw=1.6, drawstyle="steps-post", zorder=3)
    ax.plot(100 * xc, 100 * yc, color=C.NAVY, lw=1.6, drawstyle="steps-post", zorder=4)
    ax.plot(100 * pf.withheld_rate, 100 * pf.known_recall, "o", color=C.SKY, mec="white", ms=6, zorder=5)
    ax.plot(100 * pc.withheld_rate, 100 * pc.known_recall, "o", color=C.NAVY, mec="white", ms=6, zorder=5)
    ax.annotate("d ≤ 0.25", (100 * pc.withheld_rate, 100 * pc.known_recall), xytext=(8, -12), textcoords="offset points", fontsize=S.FS_TICK, color=C.NAVY)
    ax.annotate("HomCheck rule", (100 * pf.withheld_rate, 100 * pf.known_recall), xytext=(6, -12), textcoords="offset points", fontsize=S.FS_TICK, color="#5d7a91")
    S.apply_style(ax, "both")
    ax.set(xlim=(0, 25), ylim=(0, 100), xticks=[0, 5, 10, 15, 20, 25], yticks=[0, 25, 50, 75, 100])
    ax.set_xlabel("Withheld-superfamily domains assigned (%)", labelpad=1.5)
    ax.set_ylabel("Known queries, correct superfamily (%)", labelpad=1.5)
    for i, (col, lab, a) in enumerate(((C.NAVY, "ContrasTED (distance cutoff)", ac), (C.SKY, "Foldseek (minimum TM-score)", af))):
        y = 14 + i * 7
        cv.plot([116, 124], [y, y], color=col, lw=1.6)
        C.T(cv, 126, y, lab)
        C.T(cv, 126, y + 3.2, f"partial area to 10%: {a:.2f}", color=C.MUTED)
    C.T(cv, 116, 36, "H50 model; 1,491 known S20 queries,\n1,401 withheld domains. Shading:\nthe 0–10% range of the partial area.", color=C.MUTED, va="top", linespacing=1.15)
    fig.savefig(OUT / "roc_draft.png", dpi=300)
    print("wrote", OUT / "roc_draft.png")


if __name__ == "__main__":
    main()
