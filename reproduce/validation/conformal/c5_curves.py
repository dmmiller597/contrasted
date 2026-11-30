"""Review plot: how the two risks, recall/precision and TED gains change with the production-model distance cutoff (absent risk domain-weighted).

    uv run --frozen --no-sync python analysis/natcomms_v6/conformal/c5_curves.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import c2_conformal as K  # noqa: E402
import common as C  # noqa: E402

S = C.S
TED = {0.10: 871_554, 0.15: 3_077_214, 0.20: 7_023_351, 0.21: 8_010_781, 0.22: 9_044_874, 0.23: 10_114_249, 0.24: 11_228_728, 0.25: 12_379_247}  # TED v1.1 gains (Robin, dist_contrasted)
MARKS = [(0.212, "2%"), (0.293, "3%"), (0.310, "5%")]


def main() -> None:
    P, H = K.load_known("prod_s40"), K.load_known("h50")
    W = pd.read_csv(K.D / "withheld_h50.tsv", sep="\t")
    W["ok"] = W["ratio"] >= K.RATIO
    n_w = len(W)
    hd = np.sort(H.loc[H["ok"], "d"].to_numpy())
    grid = np.round(np.arange(0.05, 0.45001, 0.0025), 4)
    rows = []
    for g in grid:
        m = K.known_metrics(P, g)
        k = min(int(round(K.acceptance(P, g) * len(H))), len(hd))
        lh = hd[k - 1] if k > 0 else 0.0
        a = int(((W["d"] <= lh) & W["ok"]).sum())
        rows.append({"lambda": g, "known_wrong": m["wrong_rate"], "known_bound": (m["wrong"] + 1) / (m["n"] + 1), "recall": m["coverage"], "precision": m["precision"],
                     "h50_lambda": lh, "absent_rate": a / n_w, "absent_bound": (a + 1) / (n_w + 1)})
    f = pd.DataFrame(rows)

    fig, cv = C.new_fig(150.0)
    xl = (0.05, 0.45)

    def marks(ax, top_text=False):
        for (x, lab), ha in zip(MARKS, ("center", "right", "left")):
            ax.axvline(x, color=C.MUTED, lw=0.5, ls=(0, (1, 1.2)))
            if top_text:
                dx = {"center": 0, "right": -0.003, "left": 0.003}[ha]
                ax.text(x + dx, 1.02, f"absent ≤ {lab}\nd = {x:.3f}", transform=ax.get_xaxis_transform(), ha=ha, va="bottom", fontsize=S.FS_TICK, color=C.MUTED, linespacing=1.0)
        ax.axvline(0.25, color=C.INK, lw=0.5)

    S.letter(fig, 0.5, 1.0, "a")
    ax = S.axes_mm(fig, 18, 14, 112, 48)
    ax.plot(f["lambda"], 100 * f["absent_bound"], color=C.RED, lw=1.4)
    ax.plot(f["lambda"], 100 * f["absent_rate"], color=C.RED, lw=0.8, ls=(0, (2, 1.5)))
    ax.plot(f["lambda"], 100 * f["known_bound"], color=C.NAVY, lw=1.4)
    ax.plot(f["lambda"], 100 * f["known_wrong"], color=C.NAVY, lw=0.8, ls=(0, (2, 1.5)))
    for y in (2, 3, 5):
        ax.axhline(y, color=C.GREY, lw=0.5)
        ax.text(0.452, y, f"{y}%", va="center", ha="left", fontsize=S.FS_TICK, color=C.MUTED)
    marks(ax, top_text=True)
    S.apply_style(ax, "y")
    ax.set(xlim=xl, ylim=(0, 12), xticklabels=[])
    ax.set_ylabel("Error rate (%)", labelpad=1.5)

    S.letter(fig, 0.5, 66.0, "b")
    ax = S.axes_mm(fig, 18, 68, 112, 36)
    ax.plot(f["lambda"], 100 * f["recall"], color=C.NAVY, lw=1.2)
    ax.plot(f["lambda"], 100 * f["precision"], color=C.GOLD, lw=1.2)
    marks(ax)
    S.apply_style(ax, "y")
    ax.set(xlim=xl, ylim=(0, 100), yticks=[0, 25, 50, 75, 100], xticklabels=[])
    ax.set_ylabel("Known queries (%)", labelpad=1.5)

    S.letter(fig, 0.5, 106.0, "c")
    ax = S.axes_mm(fig, 18, 108, 112, 30)
    xs, ys = np.array(list(TED)), np.array(list(TED.values())) / 1e6
    ax.plot(xs, ys, color=C.NAVY, lw=1.0, marker="o", ms=2.5)
    ax.axvspan(0.2695, 0.45, color="#EEEEEE", lw=0, zorder=0)
    ax.text(0.36, 6.5, "not stored above 0.2695\n(needs a new TED search)", ha="center", va="center", fontsize=S.FS_TICK, color=C.MUTED, linespacing=1.1)
    marks(ax)
    S.apply_style(ax, "y")
    ax.set(xlim=xl, ylim=(0, 14), yticks=[0, 5, 10])
    ax.set_xlabel("Distance cutoff d (production model)", labelpad=1.5)
    ax.set_ylabel("TED gains (M)", labelpad=1.5)

    items = [(C.RED, "-", 1.4, "Absent SF (H50): conformal bound"), (C.RED, (0, (2, 1.5)), 0.8, "Absent SF: observed share assigned"),
             (C.NAVY, "-", 1.4, "Known SF: conformal bound (wrong SF)"), (C.NAVY, (0, (2, 1.5)), 0.8, "Known SF: observed wrong rate"),
             (C.NAVY, "-", 1.2, "Recall, known (b)"), (C.GOLD, "-", 1.2, "Precision, known (b)"), (C.INK, "-", 0.5, "Current cutoff 0.25")]
    for i, (c, ls, lw, t) in enumerate(items):
        y = 18 + i * 7.0
        cv.plot([138, 145], [y, y], color=c, ls=ls, lw=lw)
        C.T(cv, 147, y, t, va="center")
    C.T(cv, 138, 74, "Absent risk weighted by domain\n(1,401 H50 domains), mapped to the\nproduction model by matched\nacceptance. Known: 1,542 S20\nvalidation + test queries.", color=C.MUTED, va="top", linespacing=1.1)
    out = K.ROOT / "outputs/natcomms_v6/conformal"
    fig.savefig(out / "curves_review.png", dpi=300)
    fig.savefig(out / "curves_review.pdf")
    f.to_csv(out / "curves_domain_weighted.tsv", sep="\t", index=False)
    print("wrote", out / "curves_review.png")


if __name__ == "__main__":
    main()
