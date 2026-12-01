"""Quality filters for the ContrasTED manuscript figures."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from reproduce.figures.panels import common as C  # noqa: E402
import matplotlib.image as mpimg  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from reproduce.plotting import colors as FC  # noqa: E402

S = C.S
STEM = "quality_filters"
HEIGHT = 176.0

DISCOVERY = ROOT / "outputs/analysis/superfamily_discovery"
FOLD_STATISTICS = ROOT / "outputs/analysis/fold_statistics"
EXEMPLARS = ROOT / "outputs/analysis/family_annotations/exemplar_structures"

INK, MUTED, GRID = FC.INK, FC.MUTED, FC.GRID
GOLD, RED, SKY, MINT, NAVY = FC.GOLD, FC.RED, FC.SKY, FC.MINT, FC.NAVY
GREY, GREY_DARK, GREY_LIGHT, TRACK = FC.GREY, FC.GREY_DARK, FC.GREY_LIGHT, FC.TRACK
T = C.T

PLDDT_KEY = (
    ("> 90", "#0053D6"),
    ("70–90", "#65CBF3"),
    ("50–70", "#FFDB13"),
    ("< 50", "#FF7D45"),
)

SOURCE: list[dict] = []


def src(**kw) -> None:
    SOURCE.append(kw)


# ------------------------------------------------------------------ a: 5-outcome Sankey
def panel_a(cv, top: float) -> None:
    ct = pd.read_csv(DISCOVERY / "sankey_crosstab.tsv", sep="\t", index_col=0)
    total_all = int(ct.values.sum())
    assert total_all == 121_851_827, total_all

    pool_cols = [c for c in ct.columns if c.startswith("pool:")]
    sources = [
        ("Foldseek topology", SKY),
        ("Foldclass topology", MINT),
        ("No label", RED),
    ]
    outcomes = [
        ("ContrasTED superfamily", ["ContrasTED superfamily"], "ContrasTED superfamily", GOLD, True),
        ("Foldseek superfamily",   ["Foldseek superfamily"],   "Foldseek superfamily",   FC.tint(GOLD, 0.50), True),
        ("Discovery pool",         pool_cols,                  "Discovery pool (Fig. 6)", NAVY, True),
        ("Short",                  ["Short"],                  "Short (< 6 SSEs)",        GREY, False),
        ("Failed quality filters", ["Failed quality filters"], "Failed quality filters",  GREY_DARK, False),
    ]
    # Exact plotted total (excludes 0.43 M [0.35%] fold-label-only domains; shares still reported over all 121.9 M)
    plotted_cols = [c for _, cols, _, _, _ in outcomes for c in cols]
    ct_plot = ct[plotted_cols]
    total_plot = int(ct_plot.values.sum())
    fold_only_n = total_all - total_plot
    src(panel="a_omitted", outcome="Fold label only", domains=fold_only_n, pct_of_unclassified=round(100 * fold_only_n / total_all, 3))

    H = 60.0
    gap_s, gap_o = 2.2, 2.0
    k = (H - gap_o * (len(outcomes) - 1)) / total_plot
    xs0, xs1 = 31.0, 36.0
    xo0, xo1 = 96.0, 101.0
    y0 = top + 7.0

    # Source bars (left)
    src_h = total_plot * k + gap_s * (len(sources) - 1)
    sy, y = {}, y0 + (H - src_h) / 2
    for nm, col in sources:
        n = int(ct_plot.loc[nm].sum())
        h = n * k
        C.rect(cv, xs0, y, xs1 - xs0, h, col, edge="none")
        T(cv, xs0 - 1.8, y + h / 2 - 1.6, nm, ha="right")
        T(cv, xs0 - 1.8, y + h / 2 + 1.7, f"{n / 1e6:.1f} M", ha="right")
        sy[nm] = y
        y += h + gap_s
        src(panel="a", source=nm, domains=n)

    # Outcome bars (right)
    oy, y = {}, y0
    for key, cols, lab, col, strong in outcomes:
        n = int(ct_plot[cols].values.sum())
        h = max(n * k, 1.0)
        C.rect(cv, xo0, y, xo1 - xo0, h, col, edge="none")
        oy[key] = [y, h, n]
        y += h + gap_o

    # Non-overlapping right-side labels (pure INK, regular weight)
    ly, prev = {}, -1e9
    for key, _, _, _, _ in outcomes:
        c = oy[key][0] + oy[key][1] / 2
        ly[key] = max(c, prev + 3.8)
        prev = ly[key]

    xl = xo1 + 4.8
    for key, _, lab, col, strong in outcomes:
        yb, h, n = oy[key]
        c = yb + h / 2
        if abs(ly[key] - c) > 0.4:
            cv.plot([xo1 + 0.5, xo1 + 2.2, xl - 1.0], [c, ly[key], ly[key]], color=GREY_LIGHT, lw=0.5, zorder=1)
        share = 100.0 * n / total_all
        T(cv, xl, ly[key], lab)
        T(cv, xl + 54.0, ly[key], f"{n / 1e6:.1f} M", ha="right")
        T(cv, xl + 66.5, ly[key], f"{share:.1f}%", ha="right")
        src(panel="a", outcome=key, domains=n, pct_of_unclassified=round(share, 2))

    # Smooth cubic ribbons
    t = np.linspace(0, 1, 64)
    s_ = t * t * (3 - 2 * t)
    xx = xs1 + (xo0 - xs1) * t
    run_o = {key: oy[key][0] for key in oy}
    for key, cols, lab, col, strong in outcomes:
        ntot = oy[key][2]
        for nm, _ in sources:
            n = int(ct_plot.loc[nm, cols].sum())
            if n == 0:
                continue
            ha = n * k
            hb = oy[key][1] * n / ntot
            a0, b0 = sy[nm], run_o[key]
            top_ = a0 + (b0 - a0) * s_
            bot_ = (a0 + ha) + ((b0 + hb) - (a0 + ha)) * s_
            cv.fill(
                np.r_[xx, xx[::-1]],
                np.r_[top_, bot_[::-1]],
                facecolor=col if strong else FC.tint(col, 0.48),
                alpha=0.88 if strong else 0.50,
                lw=0,
                zorder=2 if strong else 1,
            )
            sy[nm] += ha
            run_o[key] += hb
            src(panel="a", source=nm, outcome=key, domains=n)

    T(cv, (xs0 + xs1) / 2, top + 2.4, "TED v1.1", ha="center", fontweight="bold")
    T(cv, (xo0 + xo1) / 2, top + 2.4, "Outcome", ha="center", fontweight="bold")
    T(cv, xl + 54.0, top + 2.4, "Domains", ha="right", fontweight="bold")
    T(cv, xl + 66.5, top + 2.4, "Share", ha="right", fontweight="bold")


# ------------------------------------------------------------------ b: 4 exemplary structures
def panel_b(fig, cv, top: float) -> None:
    T(cv, 6.0, top + 1.2, "Exemplary domains from the retained pool and excluded categories", fontweight="bold")

    tiles = [
        ("Discovery pool", NAVY, EXEMPLARS / "pool_navy_crop.png",
         "A0A7W4TPF5_TED02", "180 aa, 15 SSEs, pLDDT 91",
         dict(id="AF-A0A7W4TPF5-F1-model_v4_TED02", nres=180, nsse=15, plddt=91.4)),
        ("Short (< 6 SSEs)", GREY, EXEMPLARS / "short_crop.png",
         "A0A0K2ZJR5_TED01", "37 aa, 2 SSEs, pLDDT 91",
         dict(id="AF-A0A0K2ZJR5-F1-model_v4_TED01", nres=37, nsse=2, plddt=90.5)),
        ("Non-globular", GREY_DARK, EXEMPLARS / "nonglob_crop.png",
         "A0A0A0KGR4_TED01", "266 aa, 17 SSEs, pLDDT 94",
         dict(id="AF-A0A0A0KGR4-F1-model_v4_TED01", nres=266, nsse=17, plddt=93.9)),
        ("Low confidence", "#FF7D45", EXEMPLARS / "lowconf_crop.png",
         "A0A0J6E939_TED01", "121 aa, mean pLDDT 43",
         dict(id="AF-A0A0J6E939-F1-model_v4_TED01", nres=121, nsse=9, plddt=43.2)),
    ]

    col_w = 43.0
    gap = 1.6
    x_start = 2.0
    box_h = 25.0
    for idx, (title, sw_col, img_p, acc, meta, extra) in enumerate(tiles):
        cx = x_start + idx * (col_w + gap)
        # Category header with swatch in exact house colour (text in pure INK)
        mid = cx + col_w / 2
        if title != "Low confidence":
            # Measure approximate title width to place swatch cleanly left of centered title
            tw = len(title) * 1.38
            sx = mid - tw / 2 - 2.2
            C.rect(cv, sx, top + 5.8 - 1.1, 2.4, 2.2, sw_col, edge="none")
            T(cv, sx + 3.4, top + 5.8, title, fontweight="bold")
        else:
            T(cv, mid, top + 5.8, title, ha="center", fontweight="bold")

        img = mpimg.imread(img_p)
        box_w = (col_w - 11.0) if title.startswith("Short") else (col_w - 4.0)
        bh_cur = 18.0 if title.startswith("Short") else box_h
        aspect = img.shape[1] / img.shape[0]
        if box_w / bh_cur > aspect:
            hh = bh_cur; ww = hh * aspect
        else:
            ww = box_w; hh = ww / aspect
        ax = S.axes_mm(fig, cx + (col_w - ww) / 2, top + 8.4 + (box_h - hh) / 2, ww, hh)
        ax.imshow(img, interpolation="lanczos")
        ax.axis("off")

        T(cv, mid, top + 36.2, acc, ha="center")
        T(cv, mid, top + 39.5, meta, ha="center")

        if title == "Low confidence":
            # Compact 1-row pLDDT swatch bar directly below
            ky = top + 43.2
            xs_k = [cx + 0.5, cx + 10.6, cx + 22.0, cx + 33.4]
            for (klab, khex), kx in zip(PLDDT_KEY, xs_k):
                C.rect(cv, kx, ky - 1.0, 2.0, 2.0, khex, edge="none")
                T(cv, kx + 2.5, ky, klab, fontsize=S.FS_TICK)

        src(panel="b", category=title, **extra)


# ------------------------------------------------------------------ c: SSE histogram
def panel_c(fig, cv, top: float) -> None:
    sse = pd.read_csv(ROOT / "outputs/analysis/model_evaluation/nsse_hist.tsv", sep="\t")
    ax = S.axes_mm(fig, 13.0, top + 7.5, 43.0, 27.0)
    T(cv, 6.0, top + 1.4, "Secondary-structure elements", fontweight="bold")

    k = sse["nsse"].to_numpy()
    m = k <= 20
    x = np.r_[k[m], 21]
    u = 100.0 * sse.loc[m, "unclassified"].to_numpy() / sse["unclassified"].sum()
    cl = 100.0 * sse.loc[m, "ted_superfamily"].to_numpy() / sse["ted_superfamily"].sum()
    u_lt6 = 100.0 * sse.loc[sse["nsse"] < 6, "unclassified"].sum() / sse["unclassified"].sum()
    c_lt6 = 100.0 * sse.loc[sse["nsse"] < 6, "ted_superfamily"].sum() / sse["ted_superfamily"].sum()

    ax.stairs(u, x, fill=True, facecolor=FC.tint(RED, 0.72), edgecolor=RED, lw=0.9, zorder=2)
    ax.stairs(cl, x, fill=True, facecolor=FC.tint(GOLD, 0.72), edgecolor=GOLD, lw=0.9, zorder=3)
    ax.axvline(6, color=INK, lw=0.8, ls=(0, (2.5, 2)), zorder=4)

    # Compact swatch legend in pure INK (no coloured text)
    ax.plot([7.6, 9.6], [11.6, 11.6], color=RED, lw=1.8)
    ax.text(10.2, 11.6, f"unclassified ({u_lt6:.0f}% < 6)", va="center", fontsize=S.FS_TICK, color=INK)
    ax.plot([7.6, 9.6], [10.0, 10.0], color=GOLD, lw=1.8)
    ax.text(10.2, 10.0, f"superfamily ({c_lt6:.0f}% < 6)", va="center", fontsize=S.FS_TICK, color=INK)

    ax.set_xlim(0, 20.5)
    ax.set_ylim(0, 13.2)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_yticks([0, 5, 10])
    ax.set_xlabel("Secondary-structure elements", labelpad=2.0)
    ax.set_ylabel("Domains (%)", labelpad=2.0)
    S.apply_style(ax, None)
    src(panel="c", unclassified_lt6_pct=round(float(u_lt6), 2), superfamily_lt6_pct=round(float(c_lt6), 2))


# ------------------------------------------------------------------ d: UpSet of quality failures
def panel_d(cv, top: float) -> None:
    fb = json.loads((FOLD_STATISTICS / "fail_breakdown.json").read_text())
    tot = fb["failed"]
    filters = [
        ("consensus", "Consensus below high", fb["fail_consensus"]),
        ("plddt",     "Mean pLDDT ≤ 70",      fb["fail_plddt"]),
        ("globular",  "Not globular",         fb["fail_globularity"]),
    ]
    combos = []
    for k, v in fb["combos"].items():
        bits = {name: flag == "1" for name, flag in re.findall(r"([a-z]+)([01])", k)}
        combos.append((bits, v))
    combos.sort(key=lambda c: -c[1])
    assert sum(v for _, v in combos) == tot

    x0, lab_w, pitch, bar_h, row = 67.0, 31.0, 7.2, 20.5, 3.8
    mx = x0 + lab_w
    T(cv, x0, top + 1.4, f"Why {tot / 1e6:.1f} M domains fail the quality filters", fontweight="bold")
    base = top + 8.0 + bar_h
    vmax = combos[0][1]

    for j, (bits, v) in enumerate(combos):
        cx = mx + (j + 0.5) * pitch
        hgt = bar_h * v / vmax
        C.rect(cv, cx - 2.2, base - hgt, 4.4, hgt, GREY_DARK, edge="none")
        T(cv, cx, base - hgt - 1.6, f"{v / 1e6:.1f}", ha="center")
        for i, (key, _, _) in enumerate(filters):
            yy = base + 3.4 + i * row
            on = bits[key]
            cv.scatter([cx], [yy], s=14 if on else 9, color=INK if on else TRACK, zorder=4, clip_on=False)
        on_rows = [i for i, (key, _, _) in enumerate(filters) if bits[key]]
        if len(on_rows) > 1:
            cv.plot([cx, cx], [base + 3.4 + min(on_rows) * row, base + 3.4 + max(on_rows) * row], color=INK, lw=0.9, zorder=3)
        src(panel="d", consensus_fails=bits["consensus"], plddt_fails=bits["plddt"], globularity_fails=bits["globular"],
            domains=int(v), share=round(v / tot, 4))

    for i, (key, name, n) in enumerate(filters):
        yy = base + 3.4 + i * row
        T(cv, mx - 1.6, yy, name, ha="right")
        T(cv, mx + len(combos) * pitch + 1.6, yy, f"{n / 1e6:.1f} M ({100 * n / tot:.0f}%)")
        src(panel="d", filter=name, domains_failing=int(n), share=round(n / tot, 4))

    cv.plot([mx, mx + len(combos) * pitch], [base, base], color=MUTED, lw=0.6)
    T(cv, mx - 1.6, base - bar_h / 2, "Domains (M)", ha="right")
    T(cv, mx + len(combos) * pitch + 1.6, base - 1.6, "per filter")


def build() -> None:
    fig, cv = C.new_fig(HEIGHT)
    S.letter(fig, 0.5, 1.0, "a"); panel_a(cv, 2.0)

    r2 = 74.0
    S.letter(fig, 0.5, r2, "b"); panel_b(fig, cv, r2 + 1.0)

    r3 = 127.0
    S.letter(fig, 0.5, r3, "c"); panel_c(fig, cv, r3 + 1.0)
    S.letter(fig, 63.0, r3, "d"); panel_d(cv, r3 + 1.0)

    issues = C.save(fig, STEM, SOURCE)
    print("audit issues:", len(issues), issues[:10])


if __name__ == "__main__":
    build()
