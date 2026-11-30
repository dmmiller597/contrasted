"""Fig. 1 (v15): A1 (British spelling 'learned centre'), C1 (Superfamily 174.2 M on the left in both
bars so superfamily coverage visibly expands left-to-right), and E1 (distinguish TED v1.1 vs.
+ ContrasTED points in the UMAP, with a subtle Rossmann-fold 3-superfamily key).

    uv run --frozen --no-sync python analysis/natcomms_v15/nc15_fig1.py
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "reproduce"))
sys.path.insert(0, str(ROOT / "reproduce/_compat/analysis/natcomms_v9"))
sys.path.insert(0, str(ROOT / "reproduce/_compat/analysis/natcomms_v6"))
import common as C  # noqa: E402
import nc6_fig1 as F1  # noqa: E402
import nc9_fig1 as F9  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from reproduce._compat.analysis.natcomms_v2 import nc2_fig1 as N2  # noqa: E402
from figs import colors as FC  # noqa: E402

S = C.S
STEM = "nc15_fig1"
S.MS_FIGS = ROOT / "_contrasted-manuscript/figures/nc15"
S.MS_FIGS.mkdir(parents=True, exist_ok=True)
P = FC.PAPER
INK = FC.INK
SOURCE = F1.SOURCE
TOTAL = F9.TOTAL
V9 = F9.V9


def src(**kw) -> None:
    SOURCE.append(kw)


# ------------------------------------------------------------------ text colour: dark enough on white
def _lum(hex_: str) -> float:
    def ch(c):
        c /= 255
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (int(hex_[i : i + 2], 16) for i in (1, 3, 5))
    return 0.2126 * ch(r) + 0.7152 * ch(g) + 0.0722 * ch(b)


_orig_shade = F1.shade


def shade(hex_: str, f: float) -> str:
    """As nc6_fig1.shade, but darkened further if needed so text in it has >= 4.5:1 contrast on white."""
    while True:
        out = _orig_shade(hex_, f)
        if 1.05 / (_lum(out) + 0.05) >= 4.5 or f >= 0.9:
            return out
        f += 0.02


F1.shade = shade

# ------------------------------------------------------------------ panels a, b (A1: British spelling)
V3 = N2.V3
_ab_text = V3.text
_TEXT_MAP = {V3.MUTED.lower(): INK, V3.RED.lower(): FC.RED_DARK}


def _text(ax, x, y, s, size=None, **kw):
    if isinstance(s, str):
        s = s.replace("learned center", "learned centre")
    col = kw.get("color")
    if isinstance(col, str) and col.lower() in _TEXT_MAP:
        kw["color"] = _TEXT_MAP[col.lower()]
    return _ab_text(ax, x, y, s, size=size, **kw)


V3.text = _text
FAM_COLOUR = {"1.10.260.40": FC.PERIWINKLE, "3.10.20.10": FC.SKY_DARK, "2.60.40.10": FC.ROSE}
V3.FAMILIES = tuple(f._replace(colour=FAM_COLOUR[f.code]) for f in V3.FAMILIES)
V3.GREEN = FAM_COLOUR["3.10.20.10"]
F1.CATH_TILES = (("C", "#B64A48", 0, 1), ("A", "#468647", 1, 1), ("T", "#3A85AA", 0, 0), ("H", "#F59206", 1, 0))

# ------------------------------------------------------------------ panels d, e palette
SF = FC.SUPERFAMILIES
F1.TOP8 = [
    ("3.40.50.300", "P-loop NTPases", SF["P-loop NTPases"]),
    ("3.40.50.720", "NAD(P)-binding Rossmann", SF["NAD(P)-binding Rossmann-like"]),
    ("3.40.50.2300", "Response regulator", SF["Response regulator"]),
    ("1.10.10.10", "Winged helix", SF["Winged helix-like DNA-binding"]),
    ("2.60.40.10", "Immunoglobulins", SF["Immunoglobulins"]),
    ("3.40.190.10", "Periplasmic binding protein-like II", SF["Periplasmic binding protein-like II"]),
    ("1.20.1250.20", "MFS transporter", SF["MFS transporter"]),
    ("2.40.50.140", "OB fold", SF["Nucleic acid-binding proteins"]),
]
F1.FOLD_BASE = {
    "3.40.50": FC.SAGE,
    "1.10.10": SF["Winged helix-like DNA-binding"],
    "2.60.40": SF["Immunoglobulins"],
    "3.40.190": SF["Periplasmic binding protein-like II"],
    "1.20.1250": SF["MFS transporter"],
    "2.40.50": SF["Nucleic acid-binding proteins"],
}
F1.OTHER_FOLDS = P["superfamily_existing"]
F1.OTHER_TEXT = FC.GOLD_DARK


# ------------------------------------------------------------------ panel c (C1: Superfamily on LEFT)
def panel_c(ax, info) -> None:
    S.letter(ax.figure, 0.5, F1.A_TOP + 1.0, "c")
    C.T(ax, 4.1, 2.58, "Assigning TED domains to superfamilies", weight="bold", fontsize=S.FS)
    DX, DY = 13.5, -3.5
    F1.database(ax, 7.0, 23.4 + DY, 8.6, 10.5)
    C.T(ax, 7.0, 32.0 + DY, "AFDB", ha="center", weight="bold")
    C.arrow(ax, 12.2, 23.4 + DY, 3.4 + DX, 23.4 + DY, color=INK, lw=0.6)
    for i, (lab, nm) in enumerate(zip("CATH", ["Class", "Architecture", "Topology", "Homologous superfamily"])):
        y = 11 + i * 6.4 + DY
        C.rect(ax, 4 + DX, y, 6.2, 5.2, FC.GOLD if lab == "H" else FC.GREY_LIGHT, edge="white")
        C.T(ax, 7.1 + DX, y + 2.7, lab, ha="center", color=INK, weight="bold")
        C.T(ax, 12 + DX, y + 2.7, nm)
    BX = 44.0 + DX
    ax.plot([BX, BX + 1.7, BX + 1.7, BX], [11.2 + DY, 11.2 + DY, 29.6 + DY, 29.6 + DY], color=FC.MUTED, lw=0.6, zorder=2)
    C.T(ax, BX + 3.5, 20.4 + DY, "same fold", color=INK)
    ax.plot([BX, BX + 1.7, BX + 1.7, BX], [30.8 + DY, 30.8 + DY, 36.0 + DY, 36.0 + DY], color=INK, lw=0.6, zorder=2)
    C.T(ax, BX + 3.5, 33.4 + DY, "common ancestor", color=INK)

    ct = pd.read_csv(V9 / "sankey_crosstab.tsv", sep="\t", index_col=0)
    uni = int(ct.values.sum())
    sf = TOTAL - uni
    assert sf == info["H"] and uni == info["pool"], (sf, info["H"], uni, info["pool"])
    srcs = [
        ("Foldseek topology", P["topology_foldseek"]),
        ("Foldclass topology", P["topology_foldclass"]),
        ("No label", P["unclassified"]),
    ]
    pool_cols = [c for c in ct.columns if c.startswith("pool:")]
    outs = [
        ("ContrasTED", ["ContrasTED superfamily"], P["superfamily_contrasted"]),
        ("pool", pool_cols, P["unclassified"]),
        ("rest", ["Short", "Fold label only", "Failed quality filters", "Foldseek superfamily"], "#A9ADB3"),
    ]
    flow = {(s, o): int(ct.loc[s, cols].sum()) for s, _ in srcs for o, cols, _ in outs}
    n_out = {o: sum(flow[(s, o)] for s, _ in srcs) for o, _, _ in outs}
    assert n_out["ContrasTED"] == info["gain"], (n_out["ContrasTED"], info["gain"])

    x0, x1 = 98.0, S.WIDTH - 2.0
    yt, yb, hb = 15.5 + DY, 33.5 + DY, 6.5
    k = (x1 - x0) / TOTAL
    sand = P["superfamily_existing"]
    gold_line, red_line = FC.GOLD_DARK, FC.RED_DARK

    # Superfamily block sits on the LEFT in both bars; unclassified segments sit to its right.
    sf_w = sf * k
    ux0 = x0 + sf_w
    C.rect(ax, x0, yt, sf_w, hb, sand)
    C.rect(ax, x0, yb, sf_w, hb, sand)

    top, x = {}, ux0
    for s, col in srcs:
        top[s] = x
        C.rect(ax, x, yt, int(ct.loc[s].sum()) * k, hb, col)
        x += int(ct.loc[s].sum()) * k
    assert abs(x - x1) < 1e-6

    bot, x = {}, ux0
    for o, _, col in outs:
        bot[o] = x
        C.rect(ax, x, yb, n_out[o] * k, hb, col)
        x += n_out[o] * k
    assert abs(x - x1) < 1e-6

    def ribbon(xa, xb, wd_a, wd_b, face, alpha, z):
        ys = np.linspace(0, 1, 40)
        s_ = ys * ys * (3 - 2 * ys)
        yy = yt + hb + (yb - yt - hb) * ys
        left = xa + (xb - xa) * s_
        right = (xa + wd_a) + ((xb + wd_b) - (xa + wd_a)) * s_
        ax.fill(np.r_[left, right[::-1]], np.r_[yy, yy[::-1]], facecolor=face, alpha=alpha, lw=0, zorder=z)

    ribbon(x0, x0, sf_w, sf_w, C.tint(sand, 0.3), 0.6, 1)
    src(panel="c", ted_v11="superfamily", outcome="superfamily", domains=sf, note="includes 3.3 M pool domains (HomCheck abstained)")

    run_top = dict(top)
    run_bot = dict(bot)
    for o, _, col in outs:
        for s, _scol in srcs:
            w = flow[(s, o)] * k
            strong = o in ("ContrasTED", "pool")
            ribbon(run_top[s], run_bot[o], w, w, col if strong else C.tint(col, 0.35), 0.9 if strong else 0.45, 3 if strong else 1)
            run_top[s] += w
            run_bot[o] += w
            src(panel="c", ted_v11=s, outcome=o, domains=flow[(s, o)])

    # Top bar labels
    C.T(ax, x0 - 1.5, yt + hb / 2, "TED", ha="right", weight="bold")
    fo = int(ct.loc["Foldseek topology"].sum() + ct.loc["Foldclass topology"].sum())
    C.T(ax, x0 + sf_w / 2, yt + hb / 2, C.millions(sf), ha="center", weight="bold")
    C.T(ax, (ux0 + top["No label"]) / 2, yt + hb / 2, C.millions(fo), ha="center", weight="bold")
    C.T(ax, (top["No label"] + x1) / 2, yt + hb / 2, C.millions(int(ct.loc["No label"].sum())), ha="center", weight="bold", color="white")
    by = yt - 2.0
    for a, b, lab in ((x0, ux0, "Superfamily"), (ux0, top["No label"], "Fold only"), (top["No label"], x1, "No label")):
        C.bracket(ax, a + 0.3, b - 0.3, by)
        C.T(ax, (a + b) / 2, by - 2.6, lab, ha="center", color=INK)

    # Bottom bar labels
    C.T(ax, x0 - 1.5, yb + hb / 2, "+ ContrasTED", ha="right", weight="bold", color=FC.NAVY)
    C.T(ax, x0 + sf_w / 2, yb + hb / 2, C.millions(sf), ha="center", weight="bold")
    C.T(ax, bot["rest"] + n_out["rest"] * k / 2, yb + hb / 2, C.millions(n_out["rest"]), ha="center", weight="bold")

    # Callout brackets and labels below the bottom bar (non-overlapping, clear of left ladder)
    ly = yb + hb + 1.4
    y1 = ly + 3.8
    y2 = ly + 8.6
    gold_end = bot["pool"]
    gm = (ux0 + gold_end) / 2
    tm = (bot["pool"] + bot["rest"]) / 2
    rm = (bot["rest"] + x1) / 2

    C.bracket(ax, ux0 + 0.2, gold_end - 0.2, ly, up=False, color=gold_line)
    C.bracket(ax, bot["pool"] + 0.2, bot["rest"] - 0.2, ly, up=False, color=red_line)
    C.bracket(ax, bot["rest"] + 0.2, x1 - 0.2, ly, up=False)

    # Gold gains: elbow left under the existing superfamily block
    ax.plot([gm, gm, ux0 - 1.5], [ly, y1, y1], color=gold_line, lw=0.6, solid_capstyle="butt", zorder=2)
    C.T(
        ax,
        ux0 - 2.2,
        y1,
        f"+{C.millions(n_out['ContrasTED'])} superfamily assignments",
        ha="right",
        weight="bold",
        color=INK,
    )

    # Discovery-pool domains: drops to row 2, right-aligned neatly under pool/gold so it clears the right label
    ax.plot([tm, tm, tm - 1.5], [ly, y2, y2], color=red_line, lw=0.6, solid_capstyle="butt", zorder=2)
    C.T(ax, tm - 2.2, y2, f"{C.millions(n_out['pool'])} retained for family discovery (Fig. 6)", ha="right", weight="bold", color=INK)

    # Failed quality / other: two-line label neatly tucked under the grey block
    ax.plot([rm, rm], [ly, y1 - 1.5], color=FC.MUTED, lw=0.6, solid_capstyle="butt", zorder=2)
    C.T(ax, rm, y1 - 0.8, "failed quality\nor other (Fig. 5)", ha="center", va="top", linespacing=1.15, color=INK)

    for o, _, _ in outs:
        src(panel="c", outcome_total=o, domains=n_out[o])


# ------------------------------------------------------------------ panel e (E1: TED v1.1 vs + ContrasTED + Rossmann key)
def panel_e(ax) -> None:
    import matplotlib.patheffects as pe

    fig = ax.figure
    S.letter(fig, F1.X_E, F1.fy(49.0), "e")
    C.T(ax, F1.X_E + 3.6, 50.64, "The eight largest CATH superfamilies in TED", weight="bold", fontsize=S.FS)
    z = np.load(F1.UMAP_SAMPLE)
    emb = z["emb"] / np.linalg.norm(z["emb"], axis=1, keepdims=True)
    sf, kind = z["sf"].astype(str), z["kind"]
    xy = F1.umap_xy(emb)
    F1.neighbour_agreement(emb, sf, kind)

    W_MM, H_MM = S.WIDTH - F1.X_E - 2.5, F1.LOW_BOT - 57.0
    axm = S.axes_mm(fig, F1.X_E + 2.0, F1.fy(55.5), W_MM, H_MM)
    col = {s: c for s, _, c in F1.TOP8}

    lo, hi = np.percentile(xy, 0.2, axis=0), np.percentile(xy, 99.8, axis=0)
    cy = (lo[1] + hi[1]) / 2
    LBL_MM = 24.5
    k = max((hi[1] - lo[1] + 4.4) / H_MM, (hi[0] - lo[0] + 2.8) / (W_MM - 2 * LBL_MM))
    yr, xr = k * H_MM / 2, k * W_MM / 2
    cx = (lo[0] + hi[0]) / 2
    ext = (cx - xr, cx + xr, cy - yr, cy + yr)
    axm.set_xlim(ext[0], ext[1])
    axm.set_ylim(ext[2], ext[3])
    axm.set_aspect("equal")
    axm.axis("off")

    # Soft territories computed on TED v1.1 domains (kind == 0)
    terr = {}
    for s, _, c in F1.TOP8:
        dens = F1.density(xy[(sf == s) & (kind == 0)], ext)
        lvl = 0.04 * dens.max()
        terr[s] = dens >= lvl
        axm.contourf(dens, levels=[lvl, dens.max() + 1], colors=[C.tint(c, 0.85)], extent=ext, zorder=1, antialiased=True)
        axm.contour(dens, levels=[lvl], colors=[C.tint(c, 0.50)], linewidths=0.35, extent=ext, zorder=1.5)

    # Draw TED v1.1 domains lightly underneath, and + ContrasTED assignments crisply on top
    rng = np.random.default_rng(1)
    idx_ted = np.flatnonzero(kind == 0)
    idx_con = np.flatnonzero(kind == 1)
    rng.shuffle(idx_ted)
    rng.shuffle(idx_con)

    axm.scatter(
        xy[idx_ted, 0],
        xy[idx_ted, 1],
        s=0.7,
        c=[C.tint(col[x], 0.45) for x in sf[idx_ted]],
        alpha=0.40,
        lw=0,
        rasterized=True,
        zorder=2,
    )
    axm.scatter(
        xy[idx_con, 0],
        xy[idx_con, 1],
        s=1.4,
        c=[_orig_shade(col[x], 0.14) for x in sf[idx_con]],
        alpha=0.82,
        lw=0,
        rasterized=True,
        zorder=3,
    )

    # Callouts in left/right margin columns
    gapx = 1.4
    heights = {s: k * (2.9 * (F1.wrap(F1.short(s)).count("\n") + 1) + 1.2) for s, _, _ in F1.TOP8}
    place = F1.callouts(xy, sf, lo[0] - gapx, hi[0] + gapx, lo[1] - 4.0, hi[1] + 4.0, 15, terr, ext, heights)
    halo = [pe.withStroke(linewidth=2.2, foreground="white")]
    for s, name, c in F1.TOP8:
        cur, (sx, sy, ha) = place[s]
        a = cur[0]
        dark = shade(c, 0.28)
        axm.plot(
            cur[:, 0],
            cur[:, 1],
            color=dark,
            lw=0.5,
            zorder=4,
            solid_capstyle="round",
            path_effects=[pe.withStroke(linewidth=1.15, foreground="white")],
        )
        axm.scatter([a[0]], [a[1]], s=7, facecolor=dark, edgecolor="white", lw=0.5, zorder=5)
        off = 0.5 if ha == "left" else -0.5
        axm.text(
            sx + off,
            sy,
            F1.wrap(F1.short(s)),
            ha=ha,
            va="center",
            fontsize=S.FS_TICK,
            weight="bold",
            color=dark,
            linespacing=1.1,
            zorder=6,
            path_effects=halo,
        )
        src(
            panel="d",
            superfamily=s,
            name=F1.NAMES[s],
            ted_v11_sampled=int(((sf == s) & (kind == 0)).sum()),
            contrasted_sampled=int(((sf == s) & (kind == 1)).sum()),
        )

    # Compact two-part micro-key along top-left / bottom-right of panel e (drawn on parent region ax in mm)
    ky = 55.6
    kx = F1.X_E + 3.6
    # 1. TED (shaded territory) vs + ContrasTED (dark dot)
    ax.scatter([kx + 1.0], [ky], s=18, facecolor=C.tint(FC.GREY_DARK, 0.72), edgecolor=FC.GREY, lw=0.45, zorder=5)
    C.T(ax, kx + 3.0, ky, "TED", fontsize=S.FS_TICK, color=INK)
    kx2 = kx + 11.2
    ax.scatter([kx2 + 1.0], [ky], s=9, facecolor=INK, edgecolor="none", zorder=5)
    C.T(ax, kx2 + 2.8, ky, "+ ContrasTED", fontsize=S.FS_TICK, weight="bold", color=INK)

    # 2. Subtle Rossmann-fold 3-superfamily swatch cue right-aligned at bottom-right of panel e
    ry = F1.LOW_BOT - 1.5
    rx_end = S.WIDTH - 2.5
    C.T(ax, rx_end - 7.4, ry, "Rossmann fold (3 superfamilies)", ha="right", fontsize=S.FS_TICK, color=shade(FC.SAGE, 0.2), weight="bold")
    for j, gc in enumerate((FC.SAGE_DARK, FC.SAGE, FC.SAGE_LIGHT)):
        ax.scatter([rx_end - 5.2 + j * 2.2], [ry], s=10, facecolor=gc, edgecolor="white", lw=0.3, zorder=5)


def build() -> None:
    fig, _ = C.new_fig(F1.HEIGHT)
    info = C.label_sets()
    F1.overview(fig)
    panel_c(F1.region(fig, F1.A_TOP, 0.0, 52.0), info)
    low = F1.region(fig, F1.LOW_TOP, 49.0, F1.LOW_BOT)
    F1.panel_sunburst(low)
    panel_e(low)
    C.save(fig, STEM, SOURCE)


if __name__ == "__main__":
    build()
