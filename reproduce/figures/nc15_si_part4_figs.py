"""Redesigned publication-grade Nature Communications Supplementary Figures:
  - SFig. 8 (nc15_figS_nsf_protocol): Minimalist 4-tier discovery protocol schematic
  - SFig. 9 (nc15_figS_nsf_validation): Clean 5-panel matplotlib validation & calibration figure

Strictly uses figs/figs/colors.py (zero grey text, zero teal, zero pastel cards, zero badges)
and passes figs.audit at the natcomms profile (>= 7.5 pt text everywhere).

Run:
    MPLCONFIGDIR=/tmp/mpl_cache .venv/bin/python analysis/natcomms_v15/nc15_si_part4_figs.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "reproduce"):
    sys.path.insert(0, str(p))

from figs.audit import audit as run_audit  # noqa: E402
from figs import colors as FC  # noqa: E402
from figs import layout as FL  # noqa: E402
from figs import style as FS  # noqa: E402

OUT = ROOT / "_contrasted-manuscript/figures/nc15"
OUT.mkdir(parents=True, exist_ok=True)
DATA = ROOT / "outputs/natcomms_v9/supplement/data"

INK = FC.INK
NAVY = FC.NAVY
SKY_DARK = FC.SKY_DARK
BROWN = FC.BROWN
GOLD = FC.GOLD
GOLD_DARK = FC.GOLD_DARK
RED = FC.RED
RED_DARK = FC.RED_DARK
GREY_DARK = FC.GREY_DARK
GREY_LIGHT = FC.GREY_LIGHT
GRID = FC.GRID


def _save_and_audit(fig: plt.Figure, stem: str) -> list[str]:
    issues = run_audit(fig)
    for ext in (".pdf", ".png"):
        fig.savefig(OUT / f"{stem}{ext}", dpi=300, bbox_inches=None)
    plt.close(fig)
    print(f"Wrote {OUT / stem}.{{pdf,png}}  (audit issues: {len(issues)})")
    for issue in issues:
        print(f"  AUDIT: {issue}")
    return issues


# ---------------------------------------------------------------------------
# SFig. 8: Minimalist scientific schematic (nc15_figS_nsf_protocol)
# ---------------------------------------------------------------------------
def build_nsf_protocol() -> list[str]:
    FS.init("natcomms")
    H = 142.0
    fig, cv = FL.new_figure(H)

    def T(x: float, y: float, s: str, *, size: float = 7.5, color: str = INK,
          ha: str = "left", va: str = "center", weight: str = "normal", **kw):
        return cv.text(x, y, s, fontsize=size, color=color, ha=ha, va=va,
                       fontweight=weight, linespacing=1.22, zorder=6, **kw)

    def frame(x: float, y: float, w: float, h: float, edge: str, *,
              face: str = "white", lw: float = 0.85, ls: str = "-", r: float = 0.8,
              accent: str | None = None, accent_w: float = 1.7, z: int = 2) -> FancyBboxPatch:
        outer = FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0,rounding_size={r}",
            facecolor=face, edgecolor=edge, linewidth=lw, linestyle=ls, zorder=z,
        )
        cv.add_patch(outer)
        if accent is not None:
            # Clipped to the outer rounded patch so corners match cleanly with zero overhang
            strip = Rectangle((x, y), accent_w, h, facecolor=accent, edgecolor="none", zorder=z + 0.5)
            cv.add_patch(strip)
            strip.set_clip_path(outer)
            # Crisp border stroke on top of the clipped strip
            border = FancyBboxPatch(
                (x, y), w, h,
                boxstyle=f"round,pad=0,rounding_size={r}",
                facecolor="none", edgecolor=edge, linewidth=lw, linestyle=ls, zorder=z + 1,
            )
            cv.add_patch(border)
        return outer

    def arrow(x0: float, y0: float, x1: float, y1: float, *, color: str = INK,
              lw: float = 0.85, ms: float = 7.0) -> None:
        cv.add_patch(FancyArrowPatch(
            (x0, y0), (x1, y1),
            arrowstyle="-|>", mutation_scale=ms, linewidth=lw,
            color=color, zorder=4, shrinkA=0, shrinkB=0,
        ))

    def unit_node(cx: float, cy: float, r: float = 2.1, *, edge: str = SKY_DARK,
                  n_dots: int = 3, lw: float = 0.8) -> None:
        cv.add_patch(Circle((cx, cy), r, facecolor="white", edgecolor=edge, linewidth=lw, zorder=4))
        for i in range(n_dots):
            ang = 2 * math.pi * i / n_dots + 0.45
            cv.add_patch(Circle(
                (cx + 0.48 * r * math.cos(ang), cy + 0.48 * r * math.sin(ang)),
                0.28, facecolor=GREY_DARK, edgecolor="none", zorder=5,
            ))
        cv.add_patch(Circle((cx, cy), 0.42, facecolor=RED, edgecolor="none", zorder=5))

    def divider(y: float) -> None:
        cv.plot([2.0, 178.0], [y, y], color=GRID, lw=0.6, zorder=1)

    # =========================================================================
    # Panel a: Discovery pool -> S50 -> Foldseek units
    # =========================================================================
    FL.letter(fig, 1.0, 1.8, "a")
    T(6.5, 3.3, "Discovery pool to sequence–structure units", size=8.0, weight="bold")

    # Stage 1: 32.5 M domains
    cx1, cy_mid = 25.0, 14.5
    bars = [(15.0, RED), (11.5, GREY_LIGHT), (13.5, RED), (9.5, RED), (12.5, GREY_LIGHT), (14.0, RED)]
    for i, (bw, col) in enumerate(bars):
        cv.add_patch(Rectangle((cx1 - 7.5, 8.8 + i * 2.0), bw, 1.1, facecolor=col, edgecolor="none", zorder=3))
    T(cx1, 24.4, "32.5 M domains", weight="bold", ha="center")
    T(cx1, 28.4, "29.2 M unassigned + 3.3 M controls", ha="center")

    # Arrow 1: MMseqs2
    arrow(47.0, cy_mid, 72.0, cy_mid, color=INK, lw=0.85)
    T(59.5, cy_mid - 3.6, "MMseqs2", weight="bold", ha="center")
    T(59.5, cy_mid + 3.8, "50% id., 90% cov.", ha="center")

    # Stage 2: 10.3 M S50 clusters
    cx2 = 90.0
    for (ux, uy, ur) in ((cx2 - 3.4, 12.6, 3.6), (cx2 + 3.6, 16.4, 3.0)):
        cv.add_patch(Circle((ux, uy), ur, facecolor="white", edgecolor=GREY_DARK, lw=0.8, zorder=3))
        for dx, dy in ((-0.45, -0.30), (0.42, -0.35), (0.05, 0.48)):
            cv.add_patch(Circle((ux + dx * ur, uy + dy * ur), 0.35, facecolor=GREY_DARK, edgecolor="none", zorder=4))
        cv.add_patch(Circle((ux, uy), 0.55, facecolor=RED, edgecolor="none", zorder=5))
    T(cx2, 24.4, "10.3 M S50 clusters", weight="bold", ha="center")
    T(cx2, 28.4, "sequence families", ha="center")

    # Arrow 2: Foldseek
    arrow(108.5, cy_mid, 136.5, cy_mid, color=SKY_DARK, lw=0.95)
    T(122.5, cy_mid - 3.6, "Foldseek", weight="bold", ha="center")
    T(122.5, cy_mid + 3.8, r"90% cov., $E < 10^{-4}$", ha="center")

    # Stage 3: 7.02 M Foldseek units
    cx3 = 157.5
    for (ux, uy, ur) in ((cx3 - 5.2, 11.8, 2.7), (cx3 + 4.8, 12.2, 2.5), (cx3 - 0.3, 17.6, 2.9)):
        unit_node(ux, uy, ur, edge=SKY_DARK, n_dots=4, lw=0.85)
    T(cx3, 24.4, "7.02 M Foldseek units", weight="bold", ha="center")
    T(cx3, 28.4, "structural families", ha="center")

    divider(32.5)

    # =========================================================================
    # Panel b: Fold-constrained ContrasTED average-linkage clustering
    # =========================================================================
    FL.letter(fig, 1.0, 35.0, "b")
    T(6.5, 36.5, "Fold-constrained average-linkage clustering", size=8.0, weight="bold")

    # Minimalist graph schematic on left
    pts = {
        0: (10.5, 50.5), 1: (18.5, 45.2), 2: (18.5, 55.8), 3: (26.5, 50.5),
        4: (40.0, 46.8), 5: (48.0, 51.5), 6: (41.0, 56.2),
    }
    frame(6.0, 41.2, 24.8, 18.6, NAVY, face="none", lw=0.7, ls=(0, (3, 2)), r=2.2, z=2)
    frame(36.0, 42.2, 16.0, 17.6, NAVY, face="none", lw=0.7, ls=(0, (3, 2)), r=2.2, z=2)
    for u, v in ((0, 1), (0, 2), (1, 3), (2, 3), (4, 5), (5, 6), (4, 6)):
        cv.plot([pts[u][0], pts[v][0]], [pts[u][1], pts[v][1]], color=NAVY, lw=1.1, zorder=3)
    cv.plot([pts[3][0], pts[4][0]], [pts[3][1], pts[4][1]], color=GREY_DARK, lw=0.8, ls=(0, (2.2, 1.8)), zorder=3)
    T(33.2, 46.0, "×", size=8.5, weight="bold", ha="center")
    for px, py in pts.values():
        unit_node(px, py, r=2.0, edge=SKY_DARK, n_dots=3, lw=0.75)

    # Clean inline graph key
    cv.plot([6.0, 10.5], [63.4, 63.4], color=NAVY, lw=1.1, zorder=3)
    T(12.0, 63.4, "merged")
    cv.plot([28.5, 33.0], [63.4, 63.4], color=GREY_DARK, lw=0.8, ls=(0, (2.2, 1.8)), zorder=3)
    T(34.5, 63.4, "no fold match")

    # Box 1: Fold-matched unit pairs
    bx1, bw1, by_b, bh_b = 59.5, 54.0, 41.5, 22.5
    frame(bx1, by_b, bw1, bh_b, SKY_DARK, lw=0.9, accent=SKY_DARK)
    T(bx1 + 4.2, by_b + 4.3, "Fold-matched unit pairs", weight="bold")
    T(bx1 + 4.2, by_b + 9.0, "All-vs-all Foldseek · GPU dist.")
    T(bx1 + 4.2, by_b + 13.4, "TM ≥ 0.5, ≥ 70% both domains")
    T(bx1 + 4.2, by_b + 18.6, "906 M pairs", weight="bold")

    arrow(bx1 + bw1 + 1.0, by_b + bh_b / 2, bx1 + bw1 + 6.5, by_b + bh_b / 2, color=NAVY, lw=0.95)

    # Box 2: ContrasTED average linkage
    bx2, bw2 = 121.0, 57.0
    frame(bx2, by_b, bw2, bh_b, NAVY, lw=0.9, accent=NAVY)
    T(bx2 + 4.2, by_b + 4.3, "ContrasTED average linkage", weight="bold")
    T(bx2 + 4.2, by_b + 9.0, "Mean d ≤ 0.35 + fold-matched pair")
    T(bx2 + 4.2, by_b + 13.4, "1.75 M clusters total")
    T(bx2 + 4.2, by_b + 18.6, "585,215 clusters (≥ 2 S50)", weight="bold")

    divider(67.5)

    # =========================================================================
    # Panel c: Comparison against CATH (structure + TEDLH profile)
    # =========================================================================
    FL.letter(fig, 1.0, 70.0, "c")
    T(6.5, 71.5, "CATH structure and TEDLH profile classification", size=8.0, weight="bold")

    # Left stacked search boxes (aligned Swiss-grid left/right columns)
    cx_l, cw_l = 5.0, 79.0
    rx_l = cx_l + cw_l - 2.8
    frame(cx_l, 77.5, cw_l, 10.8, SKY_DARK, lw=0.9, accent=SKY_DARK)
    T(cx_l + 4.0, 80.7, "Structure vs CATH S95", weight="bold")
    T(rx_l, 80.7, "Foldseek (≤ 3 reps)", ha="right")
    T(cx_l + 4.0, 85.1, "TM ≥ 0.5, ≥ 70% either")
    T(rx_l, 85.1, "186 k no CATH fold", weight="bold", ha="right")

    frame(cx_l, 91.2, cw_l, 10.8, BROWN, lw=0.9, accent=BROWN)
    T(cx_l + 4.0, 94.4, "Profile vs TEDLH", weight="bold")
    T(rx_l, 94.4, "HHblits (934 k HMMs)", ha="right")
    T(cx_l + 4.0, 98.8, "prob. ≥ 95%, ≥ 70% either")
    T(rx_l, 98.8, "585,213 HMMs · 25 M hits", weight="bold", ha="right")

    # Joining bracket -> arrow into 2x2 decision matrix
    cv.plot([85.3, 87.3, 87.3, 85.3], [82.9, 82.9, 96.6, 96.6], color=INK, lw=0.75, zorder=3)
    arrow(87.3, 89.75, 95.2, 89.75, color=INK, lw=0.85)

    # 2x2 classification grid (right)
    gx1, gw1 = 109.5, 33.2
    gx2, gw2 = 144.8, 33.2
    T(gx1 + gw1 / 2, 74.5, "CATH fold", weight="bold", ha="center")
    T(gx2 + gw2 / 2, 74.5, "No CATH fold", weight="bold", ha="center")
    T(107.6, 82.9, "Profile\nhit", weight="bold", ha="right")
    T(107.6, 96.6, "No\nhit", weight="bold", ha="right")

    # Known
    frame(gx1, 77.5, gw1, 10.8, GOLD, lw=1.1, accent=GOLD, accent_w=2.0)
    T(gx1 + 4.2, 80.8, "Known", weight="bold")
    T(gx1 + 4.2, 85.1, "102,089 (17%)")

    # Related
    frame(gx2, 77.5, gw2, 10.8, GOLD_DARK, lw=0.85, accent=FC.tint(GOLD, 0.55), accent_w=2.0)
    T(gx2 + 4.2, 80.8, "Related", weight="bold")
    T(gx2 + 4.2, 85.1, "16,732 (3%)")

    # Unassigned (spanning)
    frame(gx1, 91.2, (gx2 + gw2) - gx1, 10.8, NAVY, lw=0.95, accent=NAVY, accent_w=2.0)
    T(gx1 + 4.2, 94.5, "Unassigned · 466,392 (80%)", weight="bold")
    T(gx1 + 4.2, 98.8, "Proceeds to reciprocal profile merge (d)")

    divider(105.5)

    # =========================================================================
    # Panel d: Reciprocal profile merging & annotation
    # =========================================================================
    FL.letter(fig, 1.0, 108.0, "d")
    T(6.5, 109.5, "Reciprocal profile merging and annotation", size=8.0, weight="bold")

    by_d, bh_d = 114.5, 24.5

    # Box 1: Reciprocal profile merge
    dx1, dw1 = 5.0, 54.5
    frame(dx1, by_d, dw1, bh_d, NAVY, lw=0.9, accent=NAVY)
    T(dx1 + 4.0, by_d + 4.2, "Reciprocal profile merge", weight="bold")
    T(dx1 + 4.0, by_d + 8.8, "466,392 unassigned vs all HMMs")
    T(dx1 + 4.0, by_d + 13.4, "prob. ≥ 95%, ≥ 70% both · TM ≥ 0.5")
    T(dx1 + 4.0, by_d + 19.6, "678,624 links → 272,453 groups", weight="bold")

    arrow(dx1 + dw1 + 0.9, by_d + bh_d / 2, dx1 + dw1 + 6.1, by_d + bh_d / 2, color=RED, lw=1.0)

    # Box 2: Headline Putative novel superfamilies (clipped solid RED header bar)
    dx2, dw2 = 66.5, 60.0
    hero = FancyBboxPatch(
        (dx2, by_d), dw2, bh_d,
        boxstyle="round,pad=0,rounding_size=0.8",
        facecolor="white", edgecolor=RED, linewidth=1.15, zorder=2,
    )
    cv.add_patch(hero)
    hdr = Rectangle((dx2, by_d), dw2, 6.8, facecolor=RED, edgecolor="none", zorder=3)
    cv.add_patch(hdr)
    hdr.set_clip_path(hero)
    hero_border = FancyBboxPatch(
        (dx2, by_d), dw2, bh_d,
        boxstyle="round,pad=0,rounding_size=0.8",
        facecolor="none", edgecolor=RED, linewidth=1.15, zorder=4,
    )
    cv.add_patch(hero_border)

    T(dx2 + dw2 / 2, by_d + 3.5, "Putative novel superfamilies", color="white", weight="bold", ha="center")
    T(dx2 + dw2 / 2, by_d + 10.6, "24,298 (≥ 20 S50; 15.4 M domains)", weight="bold", ha="center")
    cv.plot([dx2 + 2.5, dx2 + dw2 - 2.5], [by_d + 14.0, by_d + 14.0], color=GRID, lw=0.6, zorder=4)
    cv.plot([dx2 + dw2 / 2, dx2 + dw2 / 2], [by_d + 14.8, by_d + bh_d - 1.5], color=GRID, lw=0.6, zorder=4)

    T(dx2 + dw2 * 0.25, by_d + 17.4, "18,705", weight="bold", ha="center")
    T(dx2 + dw2 * 0.25, by_d + 21.4, "CATH fold", ha="center")
    T(dx2 + dw2 * 0.75, by_d + 17.4, "5,593", weight="bold", ha="center")
    T(dx2 + dw2 * 0.75, by_d + 21.4, "no CATH fold", ha="center")

    arrow(dx2 + dw2 + 0.9, by_d + bh_d / 2, dx2 + dw2 + 6.1, by_d + bh_d / 2, color=INK, lw=0.85)

    # Box 3: Annotation & size tiers
    dx3, dw3 = 133.5, 44.5
    frame(dx3, by_d, dw3, bh_d, GREY_DARK, lw=0.85, accent=GREY_DARK)
    T(dx3 + 4.0, by_d + 4.2, "Annotation & tiers", weight="bold")
    T(dx3 + 4.0, by_d + 9.0, "ECOD F40 · PDB · CATH 4")
    T(dx3 + 4.0, by_d + 13.8, "Pfam 38.2 · boundary audit")
    T(dx3 + 4.0, by_d + 19.2, "≥ 2: 251,860 · ≥ 5: 85,233")

    return _save_and_audit(fig, "nc15_figS_nsf_protocol")


# ---------------------------------------------------------------------------
# SFig. 9: Intuitive 4-panel (2x2) calibration & robustness figure
# ---------------------------------------------------------------------------
def build_nsf_validation() -> list[str]:
    FS.init("natcomms")
    H = 108.0
    fig, cv = FL.new_figure(H)

    P = json.loads((DATA / "purity.json").read_text())
    kn = pd.read_parquet(DATA / "groups.parquet")
    E = pd.read_csv(DATA / "sf_equivalents.tsv", sep="\t")
    C = pd.read_csv(DATA / "compare.tsv", sep="\t")
    ng = pd.read_parquet(DATA / "novel_group_chopping.parquet")

    def clean_ax(ax: plt.Axes, grid: str | None = "x") -> None:
        FS.apply_style(ax, grid=grid)
        ax.spines[["left", "bottom"]].set_color(INK)
        ax.spines[["left", "bottom"]].set_linewidth(0.6)
        ax.tick_params(colors=INK, labelsize=7.5, length=2.5, width=0.6, pad=2.5)

    def legend_swatch(x: float, y: float, label: str, fc: str, ec: str = "none", lw: float = 0.6) -> None:
        cv.add_patch(Rectangle((x, y - 1.1), 3.0, 2.2, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3))
        cv.text(x + 4.0, y, label, fontsize=7.5, color=INK, ha="left", va="center", zorder=4)

    # =========================================================================
    # Panel a: Merge accuracy on known CATH clusters (3 core levels)
    # =========================================================================
    FL.letter(fig, 1.0, 1.8, "a")
    FL.T(cv, 6.5, 3.3, "Merge accuracy on known CATH clusters", fontsize=8.0, fontweight="bold")
    legend_swatch(6.5, 8.6, "Reciprocal (protocol)", GOLD)
    legend_swatch(48.5, 8.6, "One-way", GREY_LIGHT)

    ax_a = FL.axes_mm(fig, 41.0, 13.5, 44.0, 27.0)
    clean_ax(ax_a, grid="x")

    levels = [
        ("link_precision_sf", "Same superfamily"),
        ("link_precision_sf_lenient", "Same SF (lenient)"),
        ("link_precision_topology", "Same fold (topology)"),
    ]
    y_a = np.arange(len(levels))
    bh = 0.34
    rec_vals = [P["reciprocal"][k] * 100.0 for k, _ in levels]
    one_vals = [P["oneway"][k] * 100.0 for k, _ in levels]

    ax_a.barh(y_a - bh / 2 - 0.02, rec_vals, height=bh, color=GOLD, edgecolor="none", zorder=3)
    ax_a.barh(y_a + bh / 2 + 0.02, one_vals, height=bh, color=GREY_LIGHT, edgecolor="none", zorder=3)

    for yi, (rv, ov) in enumerate(zip(rec_vals, one_vals)):
        ax_a.text(rv + 0.45, yi - bh / 2 - 0.02, f"{rv:.1f}%", fontsize=7.5, color=INK,
                  fontweight="bold", ha="left", va="center", zorder=5)
        ax_a.text(ov + 0.45, yi + bh / 2 + 0.02, f"{ov:.1f}%", fontsize=7.5, color=INK,
                  ha="left", va="center", zorder=5)

    ax_a.set_yticks(y_a)
    ax_a.set_yticklabels([lab for _, lab in levels])
    ax_a.invert_yaxis()
    ax_a.set_xlim(80.0, 106.5)
    ax_a.set_xticks([80, 85, 90, 95, 100])
    ax_a.set_xlabel("Matching links (%)", fontsize=7.5, labelpad=2.5)
    ax_a.set_ylim(len(levels) - 0.45, -0.55)

    # =========================================================================
    # Panel b: Splitting of known CATH superfamilies (+ 24,298 equivalent callout)
    # =========================================================================
    FL.letter(fig, 94.0, 1.8, "b")
    FL.T(cv, 99.5, 3.3, "Splitting of known CATH superfamilies", fontsize=8.0, fontweight="bold")
    med_col = FC.tint(GOLD, 0.65)
    legend_swatch(99.5, 8.6, "Mean", GOLD)
    legend_swatch(118.5, 8.6, "Median", med_col, ec=GOLD_DARK, lw=0.6)

    gs = kn.groupby("group_reciprocal").s50.sum()
    sub = kn[kn.group_reciprocal.map(gs) >= 20]
    per = sub.groupby("sf").group_reciprocal.nunique()
    sz = kn.groupby("sf").s50.sum().reindex(per.index)
    q = pd.qcut(sz, 4)

    q_names = ["Smallest (Q1)", "Q2", "Q3", "Largest (Q4)"]
    q_rows = []
    for qn, (_, grp) in zip(q_names, sz.groupby(q, observed=True)):
        p = per.loc[grp.index]
        q_rows.append((qn, float(p.mean()), float(p.median())))

    ax_b = FL.axes_mm(fig, 123.5, 13.5, 53.0, 27.0)
    clean_ax(ax_b, grid="x")

    y_b = np.arange(len(q_rows))
    bh_b = 0.34
    means = [r[1] for r in q_rows]
    meds = [r[2] for r in q_rows]

    ax_b.barh(y_b - bh_b / 2 - 0.02, means, height=bh_b, color=GOLD, edgecolor="none", zorder=3)
    ax_b.barh(y_b + bh_b / 2 + 0.02, meds, height=bh_b, color=med_col, edgecolor=GOLD_DARK, linewidth=0.55, zorder=3)

    for yi, (mn, md) in enumerate(zip(means, meds)):
        ax_b.text(max(mn, md) + 0.55, yi, f"{mn:.1f} / {md:.0f}", fontsize=7.5, color=INK,
                  ha="left", va="center", zorder=5)

    # Calibrated CATH superfamily-equivalent callout for headline 24,298 novel groups
    eq20 = E[(E.min_s50 == 20) & (E.set == "novel")].iloc[0]
    ax_b.text(23.5, 0.35, f"{int(eq20.groups):,} novel groups", fontsize=7.5, color=INK,
              ha="right", va="center", zorder=5)
    ax_b.text(23.5, 1.15, f"≈ {int(eq20.size_matched):,} CATH eq.", fontsize=7.5, color=RED_DARK,
              fontweight="bold", ha="right", va="center", zorder=5)

    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels([r[0] for r in q_rows])
    ax_b.invert_yaxis()
    ax_b.set_xlim(0.0, 24.0)
    ax_b.set_xticks([0, 5, 10, 15, 20])
    ax_b.set_xlabel("Groups per superfamily (≥ 20 S50)", fontsize=7.5, labelpad=2.5)
    ax_b.set_ylim(len(q_rows) - 0.45, -0.55)

    # =========================================================================
    # Panel c: Sensitivity to clustering cutoff (d <= 0.30 vs 0.35)
    # =========================================================================
    FL.letter(fig, 1.0, 56.5, "c")
    FL.T(cv, 6.5, 58.0, "Sensitivity to clustering cutoff (d ≤ 0.30 vs 0.35)", fontsize=8.0, fontweight="bold")
    red_pale = FC.tint(RED, 0.50)
    legend_swatch(6.5, 63.3, "≥ 20 S50", RED)
    legend_swatch(32.0, 63.3, "≥ 5 S50", red_pale)

    ax_c = FL.axes_mm(fig, 41.0, 68.0, 44.0, 27.0)
    clean_ax(ax_c, grid="x")

    c_specs = [
        (20, "novel_superfamilies", "All putative novel", RED),
        (20, "novel_fold", "No CATH fold", RED),
        (5, "novel_superfamilies", "All putative novel ", red_pale),
        (5, "novel_fold", "No CATH fold ", red_pale),
    ]
    c_vals = []
    for k, m, lab, col in c_specs:
        v35 = float(C[(C.run == "t0.35_s5") & (C.min_s50 == k)].iloc[0][m])
        v30 = float(C[(C.run == "t0.3_s5") & (C.min_s50 == k)].iloc[0][m])
        c_vals.append((lab, 100.0 * (v30 / v35 - 1.0), col))

    y_c = np.arange(len(c_vals))
    ax_c.axvline(0.0, color=INK, lw=0.7, zorder=4)
    ax_c.barh(y_c, [v for _, v, _ in c_vals], height=0.56,
              color=[col for _, _, col in c_vals], edgecolor="none", zorder=3)
    for yi, (_, pct, _) in enumerate(c_vals):
        lbl = f"{pct:.1f}%".replace("-", FC.MINUS)
        ax_c.text(pct - 0.6, yi, lbl, fontsize=7.5, color=INK, fontweight="bold" if yi < 2 else "normal",
                  ha="right", va="center", zorder=5)

    ax_c.set_yticks(y_c)
    ax_c.set_yticklabels([lab.strip() for lab, _, _ in c_vals])
    ax_c.invert_yaxis()
    ax_c.set_xlim(-18.5, 0.5)
    ax_c.set_xticks([-15, -10, -5, 0])
    ax_c.set_xticklabels([f"{FC.MINUS}15", f"{FC.MINUS}10", f"{FC.MINUS}5", "0"])
    ax_c.set_xlabel("Change at d ≤ 0.30 (%)", fontsize=7.5, labelpad=2.5)
    ax_c.set_ylim(len(c_vals) - 0.45, -0.55)

    # =========================================================================
    # Panel d: Domain-boundary audit across all 24,298 putative novel groups
    # =========================================================================
    FL.letter(fig, 94.0, 56.5, "d")
    FL.T(cv, 99.5, 58.0, "Domain-boundary audit (≥ 20 S50)", fontsize=8.0, fontweight="bold")
    near_col = FC.tint(RED, 0.58)
    legend_swatch(99.5, 63.3, "Clean", RED)
    legend_swatch(118.0, 63.3, "Near-miss", near_col)
    legend_swatch(143.5, 63.3, "Straddling (0.3%)", GREY_DARK)

    g_all = ng[(ng["status"] == "novel") & (ng["s50"] >= 20)]
    g_nf = g_all[g_all["novel_fold"]]

    def boundary_shares(df: pd.DataFrame) -> tuple[float, float, float]:
        n = len(df)
        s = float(df["any_straddling"].sum()) / n * 100.0
        nm = float((df["any_near_miss"] & ~df["any_straddling"]).sum()) / n * 100.0
        cl = float((~df["any_straddling"] & ~df["any_near_miss"]).sum()) / n * 100.0
        return cl, nm, s

    d_rows = [
        (f"All putative novel\n({len(g_all):,})", *boundary_shares(g_all)),
        (f"No CATH fold\n({len(g_nf):,})", *boundary_shares(g_nf)),
    ]

    ax_d = FL.axes_mm(fig, 123.5, 68.0, 53.0, 27.0)
    clean_ax(ax_d, grid="x")

    y_d = np.arange(len(d_rows))
    bar_h = 0.44
    for yi, (_, cl, nm, st) in enumerate(d_rows):
        ax_d.barh(yi, cl, height=bar_h, left=0.0, color=RED, edgecolor="white", linewidth=0.5, zorder=3)
        ax_d.barh(yi, nm, height=bar_h, left=cl, color=near_col, edgecolor="white", linewidth=0.5, zorder=3)
        ax_d.barh(yi, st, height=bar_h, left=cl + nm, color=GREY_DARK, edgecolor="none", zorder=3)
        ax_d.text(cl / 2.0, yi, f"{cl:.1f}%", fontsize=7.5, color="white", fontweight="bold",
                  ha="center", va="center", zorder=5)
        if nm >= 12.0:
            ax_d.text(cl + nm / 2.0, yi, f"{nm:.1f}%", fontsize=7.5, color=INK,
                      ha="center", va="center", zorder=5)
        else:
            ax_d.annotate(f"{nm:.1f}%", xy=(cl + nm / 2.0, yi + bar_h / 2.0),
                          xytext=(cl + nm / 2.0 - 4.5, yi + bar_h / 2.0 + 0.19),
                          fontsize=7.5, color=INK, ha="center", va="top",
                          arrowprops={"arrowstyle": "-", "color": INK, "lw": 0.6}, zorder=5)

    ax_d.set_yticks(y_d)
    ax_d.set_yticklabels([r[0] for r in d_rows])
    ax_d.invert_yaxis()
    ax_d.set_xlim(0.0, 100.0)
    ax_d.set_xticks([0, 25, 50, 75, 100])
    ax_d.set_xlabel("Share of putative novel groups (%)", fontsize=7.5, labelpad=2.5)
    ax_d.set_ylim(len(d_rows) - 0.18, -0.52)

    return _save_and_audit(fig, "nc15_figS_nsf_validation")


def main() -> None:
    issues_8 = build_nsf_protocol()
    issues_9 = build_nsf_validation()
    total = len(issues_8) + len(issues_9)
    print(f"Done. Total audit issues: {total}")


if __name__ == "__main__":
    main()
