"""Domain census for the ContrasTED manuscript figures."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from reproduce.figures.panels import embedding_overview as F1  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from reproduce.figures.panels import common as C
from reproduce.figures.panels import palette as PAL  # noqa: E402

S = C.S
STEM = "domain_census"
DISCOVERY = ROOT / "outputs/analysis/superfamily_discovery"
TOTAL = 296_093_143
SOURCE = F1.SOURCE                     # panels a, b, d, e append here through F1.src


def src(**kw) -> None:
    SOURCE.append(kw)


def panel_c(ax, info) -> None:
    S.letter(ax.figure, 0.5, F1.A_TOP + 1.0, "c")
    C.T(ax, 4.1, 2.58, "Assigning TED domains to superfamilies", weight="bold", fontsize=S.FS)
    # AFDB -> CATH hierarchy, as embedding_overview.panel_a, 3.5 mm higher (DY) together with the two bars
    DX, DY = 13.5, -3.5
    F1.database(ax, 7.0, 23.4 + DY, 8.6, 10.5)
    C.T(ax, 7.0, 32.0 + DY, "AFDB", ha="center", weight="bold")
    C.arrow(ax, 12.2, 23.4 + DY, 3.4 + DX, 23.4 + DY, color=C.INK, lw=0.6)
    for i, (lab, nm) in enumerate(zip("CATH", ["Class", "Architecture", "Topology", "Homologous superfamily"])):
        y = 11 + i * 6.4 + DY
        C.rect(ax, 4 + DX, y, 6.2, 5.2, C.GOLD if lab == "H" else C.GREY_L, edge="white")
        C.T(ax, 7.1 + DX, y + 2.7, lab, ha="center", color=C.INK, weight="bold")
        C.T(ax, 12 + DX, y + 2.7, nm)
    BX = 44.0 + DX
    ax.plot([BX, BX + 1.7, BX + 1.7, BX], [11.2 + DY, 11.2 + DY, 29.6 + DY, 29.6 + DY], color=C.MUTED, lw=0.6, zorder=2)
    C.T(ax, BX + 3.5, 20.4 + DY, "same fold", color=C.MUTED)
    ax.plot([BX, BX + 1.7, BX + 1.7, BX], [30.8 + DY, 30.8 + DY, 36.0 + DY, 36.0 + DY], color=C.NAVY, lw=0.6, zorder=2)
    C.T(ax, BX + 3.5, 33.4 + DY, "common ancestor", color=C.NAVY)

    # all TED domains: TED v1.1 (top) -> with ContrasTED (bottom)
    ct = pd.read_csv(DISCOVERY / "sankey_crosstab.tsv", sep="\t", index_col=0)
    uni = int(ct.values.sum()); sf = TOTAL - uni
    assert sf == info["H"] and uni == info["pool"], (sf, info["H"], uni, info["pool"])
    srcs = [("Foldseek topology", C.SKY), ("Foldclass topology", C.MINT), ("No label", C.RED)]
    pool_cols = [c for c in ct.columns if c.startswith("pool:")]
    outs = [("ContrasTED", ["ContrasTED superfamily"], C.GOLD), ("Foldseek", ["Foldseek superfamily"], C.tint(C.GOLD, 0.5)),
            ("pool", pool_cols, PAL.NOVEL), ("rest", ["Short", "Fold label only", "Failed quality filters"], "#A9ADB3")]
    flow = {(s, o): int(ct.loc[s, cols].sum()) for s, _ in srcs for o, cols, _ in outs}
    n_out = {o: sum(flow[(s, o)] for s, _ in srcs) for o, _, _ in outs}
    assert n_out["ContrasTED"] == info["gain"], (n_out["ContrasTED"], info["gain"])
    x0, x1 = 98.0, S.WIDTH - 2.0
    yt, yb, hb = 15.5 + DY, 33.5 + DY, 6.5
    k = (x1 - x0) / TOTAL
    sand = F1.OTHER_FOLDS
    gold_ink = F1.shade(C.GOLD, 0.45)
    # top bar: unclassified classes, then superfamily
    top, x = {}, x0
    for s, col in srcs:
        top[s] = x; C.rect(ax, x, yt, int(ct.loc[s].sum()) * k, hb, col); x += int(ct.loc[s].sum()) * k
    sf_x = x
    C.rect(ax, sf_x, yt, sf * k, hb, sand)
    C.rect(ax, sf_x, yb, sf * k, hb, sand)
    # bottom bar: outcomes of the unclassified domains, then the same superfamily block
    bot, x = {}, x0
    for o, _, col in outs:
        bot[o] = x; C.rect(ax, x, yb, n_out[o] * k, hb, col); x += n_out[o] * k
    assert abs(x - sf_x) < 1e-6

    def ribbon(xa, xb, wd_a, wd_b, face, alpha, z):
        ys = np.linspace(0, 1, 40); s_ = ys * ys * (3 - 2 * ys)
        yy = yt + hb + (yb - yt - hb) * ys
        left = xa + (xb - xa) * s_; right = (xa + wd_a) + ((xb + wd_b) - (xa + wd_a)) * s_
        ax.fill(np.r_[left, right[::-1]], np.r_[yy, yy[::-1]], facecolor=face, alpha=alpha, lw=0, zorder=z)

    run_top = dict(top); run_bot = dict(bot)
    for o, _, col in outs:                            # each class leaves in outcome order; each outcome receives classes in class order
        for s, scol in srcs:
            w = flow[(s, o)] * k
            strong = o in ("ContrasTED", "pool")
            ribbon(run_top[s], run_bot[o], w, w, col if strong else C.tint(col, 0.35), 0.9 if strong else 0.45, 3 if strong else 1)
            run_top[s] += w; run_bot[o] += w
            src(panel="c", ted_v11=s, outcome=o, domains=flow[(s, o)])
    ribbon(sf_x, sf_x, sf * k, sf * k, C.tint(sand, 0.3), 0.6, 1)
    src(panel="c", ted_v11="superfamily", outcome="superfamily", domains=sf, note="includes 3.3 M pool domains (HomCheck abstained)")
    # top bar labels
    C.T(ax, x0 - 1.5, yt + hb / 2, "TED v1.1", ha="right", weight="bold")
    fo = int(ct.loc["Foldseek topology"].sum() + ct.loc["Foldclass topology"].sum())
    C.T(ax, (x0 + top["No label"]) / 2, yt + hb / 2, C.millions(fo), ha="center", weight="bold")
    C.T(ax, (top["No label"] + sf_x) / 2, yt + hb / 2, C.millions(int(ct.loc["No label"].sum())), ha="center", weight="bold", color="white")
    C.T(ax, sf_x + sf * k / 2, yt + hb / 2, C.millions(sf), ha="center", weight="bold")
    by = yt - 2.0
    for a, b, lab, col in ((x0, top["No label"], "Fold only", C.INK), (top["No label"], sf_x, "No label", C.RED), (sf_x, x1, "Superfamily", C.INK)):
        C.bracket(ax, a + 0.3, b - 0.3, by); C.T(ax, (a + b) / 2, by - 2.6, lab, ha="center", color=col)
    # bottom bar labels
    C.T(ax, x0 - 1.5, yb + hb / 2, "+ ContrasTED", ha="right", weight="bold", color=C.NAVY)
    C.T(ax, bot["rest"] + n_out["rest"] * k / 2, yb + hb / 2, C.millions(n_out["rest"]), ha="center", weight="bold")
    C.T(ax, sf_x + sf * k / 2, yb + hb / 2, C.millions(sf), ha="center", weight="bold")
    # outcome labels, each tied to its own segment: bracket + tick in the segment colour
    ly = yb + hb + 1.4
    y1, y2 = ly + 4.0, ly + 7.8                     # label rows: gold and grey on the first, teal centred on the second
    gold_end = bot["pool"]
    gm, tm, rm = (x0 + gold_end) / 2, (bot["pool"] + bot["rest"]) / 2, (bot["rest"] + sf_x) / 2
    C.bracket(ax, x0 + 0.2, gold_end - 0.2, ly, up=False, color=gold_ink)
    C.bracket(ax, bot["pool"] + 0.2, bot["rest"] - 0.2, ly, up=False, color=PAL.NOVEL)
    C.bracket(ax, bot["rest"] + 0.2, sf_x - 0.2, ly, up=False)
    ax.plot([gm, gm, x0 - 1.0], [ly, y1, y1], color=gold_ink, lw=0.6, solid_capstyle="butt", zorder=2)   # elbow out to the left
    C.T(ax, x0 - 1.6, y1, f"+{C.millions(n_out['ContrasTED'])} ContrasTED, +{C.millions(n_out['Foldseek'])} Foldseek superfamilies",
        ha="right", weight="bold", color=gold_ink)
    ax.plot([tm, tm], [ly, y2 - 1.7], color=PAL.NOVEL, lw=0.6, solid_capstyle="butt", zorder=2)
    C.T(ax, tm, y2, f"{C.millions(n_out['pool'])} discovery pool (Fig. 6)", ha="center", weight="bold", color=PAL.NOVEL)
    ax.plot([rm, rm], [ly, y1 - 1.6], color=C.MUTED, lw=0.6, solid_capstyle="butt", zorder=2)
    C.T(ax, bot["rest"] + 0.2, y1, "short, low quality or fold only (Fig. 5)")
    for o, _, _ in outs:
        src(panel="c", outcome_total=o, domains=n_out[o])


def build() -> None:
    fig, _ = C.new_fig(F1.HEIGHT)
    info = C.label_sets()
    F1.overview(fig)
    panel_c(F1.region(fig, F1.A_TOP, 0.0, 52.0), info)
    low = F1.region(fig, F1.LOW_TOP, 49.0, F1.LOW_BOT)
    F1.panel_sunburst(low)
    F1.panel_b(low)
    C.save(fig, STEM, SOURCE)


if __name__ == "__main__":
    build()
