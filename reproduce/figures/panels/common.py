"""Shared drawing helpers and domain counts for the manuscript figures.

Globular-like domains have at least six secondary-structure elements, at least
50 residues and a mean pLDDT of at least 70. The baseline assignments are the
TED v1.1 superfamily labels."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

from reproduce.figures.panels import figure_style as S  # noqa: E402

D = ROOT / "outputs/analysis/model_evaluation"
ANNOTATION_GAINS = ROOT / "outputs/analysis/annotation_gains"

NAVY, RED, GOLD, SKY = S.NAVY, S.RED, S.GOLD, S.COLORS[6]
MINT, LAV, BROWN, FOREST, ORANGE = S.COLORS[5], S.COLORS[8], S.COLORS[9], S.COLORS[4], S.COLORS[1]
NAVY_T = "#B7BAD8"  # lighter navy: short / non-globular gains
GREY, GREY_L, INK, MUTED = S.GREY, S.GREY_LIGHT, S.INK, S.MUTED
TOTAL = 296_093_143


def tint(hex_: str, f: float) -> str:
    r, g, b = (int(hex_[i : i + 2], 16) for i in (1, 3, 5))
    return "#%02x%02x%02x" % tuple(round(c + (255 - c) * f) for c in (r, g, b))


def canvas(fig, height: float):
    """Full-figure axes in millimetres from the top-left corner, for schematics and text."""
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, S.WIDTH)
    ax.set_ylim(height, 0)
    ax.axis("off")
    ax.set_zorder(0)
    return ax


def T(ax, x, y, s, **kw):
    kw.setdefault("fontsize", S.FS_TICK)
    kw.setdefault("color", INK)
    kw.setdefault("ha", "left")
    kw.setdefault("va", "center")
    return ax.text(x, y, s, **kw)


def box(ax, x, y, w, h, face="white", edge=GREY, lw=0.6, r=1.2, z=2):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", facecolor=face, edgecolor=edge, linewidth=lw, zorder=z)
    ax.add_patch(p)
    return p


def rect(ax, x, y, w, h, face, edge="white", lw=0.4, z=2):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=face, edgecolor=edge, linewidth=lw, zorder=z))


def arrow(ax, x0, y0, x1, y1, color=MUTED, lw=0.8, z=3):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=6, linewidth=lw, color=color, zorder=z, shrinkA=0, shrinkB=0))


def bracket(ax, x0, x1, y, up=True, color=MUTED, lw=0.6, h=1.4):
    s = -h if up else h
    ax.plot([x0, x0, x1, x1], [y - s, y, y, y - s], color=color, lw=lw, solid_capstyle="butt", zorder=2)


def pct(x, nd=1):
    return f"{100 * x:.{nd}f}"


def millions(n, nd=1):
    return f"{n / 1e6:.{nd}f} M"


def gain_split() -> tuple[int, int]:
    """ContrasTED gains on the TED v1.1 baseline: (globular-like, short / non-globular)."""
    t = pd.read_csv(ANNOTATION_GAINS / "globular_tally.tsv", sep="\t")
    return int(t.loc[t["globular_like"], "domains"].sum()), int(t.loc[~t["globular_like"], "domains"].sum())


def label_sets() -> dict:
    d = pd.read_csv(ANNOTATION_GAINS / "label_sets.tsv", sep="\t")
    get = {(r.set, r.level): int(r.domains) for r in d.itertuples(index=False)}
    v, c = "TED v1.1", "TED v1.1 + ContrasTED"
    flows = {k: get[("flow v1.1 -> ContrasTED H", k)] for k in ("T_fs", "T_fc", "none")}
    out = {"H": get[(v, "H")], "T_fs": get[(v, "T_fs")], "T_fc": get[(v, "T_fc")], "none": get[(v, "none")], "flows": flows, "gain": get[(c, "H_contrasted")]}
    out["pool"] = out["T_fs"] + out["T_fc"] + out["none"]
    assert out["H"] + out["pool"] == TOTAL and sum(flows.values()) == out["gain"]
    return out


def new_fig(height: float):
    S.init()
    plt.rcParams["hatch.linewidth"] = 0.7
    fig = S.new_figure(height)
    return fig, canvas(fig, height)


def save(fig, stem: str, source: list[dict] | None = None):
    issues = S.save(fig, stem)
    if source is not None:
        pd.DataFrame(source).to_csv(S.MS_FIGS / f"{stem}_source.tsv", sep="\t", index=False)
    return issues
