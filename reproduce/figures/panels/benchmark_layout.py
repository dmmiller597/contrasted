"""Benchmark layout for the ContrasTED manuscript figures."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import pandas as pd  # noqa: E402
import polars as pl  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from reproduce.plotting.benchmark_style import COLORS  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

from reproduce.figures.panels import common as C  # noqa: E402
from reproduce.figures.panels import benchmark_metrics as V  # noqa: E402

S = C.S
STEM = "benchmark_layout"
HEIGHT = V.HEIGHT
SOURCE = V.SOURCE
src = V.src
INK = C.INK
YLAB = "Superfamily accuracy (%)"


BAR_W = 0.085  # bar pitch in group units; ten bars fill 0.85 of a group


def bar_models() -> tuple[list[str], dict]:
    """The ten Table 1 methods of the original bar panel, in order of overall accuracy, with their colours."""
    q = pd.read_csv(V.QUART, sep="\t")
    order = q.groupby("model")["overall_H"].first().sort_values(ascending=False).index.tolist()
    return order, {m: COLORS[int(q.loc[q.model == m, "colour_index"].iloc[0])] for m in order}


def bars(ax, centres, vals, lo, hi, order, colour) -> None:
    order = [m for m in order if m in vals]  # methods without a value are left out, not drawn as an empty slot
    for i, m in enumerate(order):
        xs = np.asarray(centres) + (i - (len(order) - 1) / 2) * BAR_W
        ax.bar(xs, vals[m], width=BAR_W * 0.9, color=colour[m], edgecolor="white", linewidth=0.2, zorder=3)
        if m == "ContrasTED":
            ax.vlines(xs, lo[m], hi[m], color=INK, lw=0.6, zorder=4)
    ax.spines["bottom"].set_zorder(5)


def shared_key(fig) -> None:
    order, colour = bar_models()
    hs = [Patch(facecolor=colour[m], edgecolor="none") for m in order]
    idx = [j for i in range(5) for j in (i, i + 5)]  # columns fill top to bottom, so rows read left to right in accuracy order
    labs = [("Foldseek (sensitive)" if m == "Foldseek (sensitive)" else m) for m in order]
    key = S.axes_mm(fig, 8, 0.5, 170, 9); key.axis("off")
    key.legend([hs[i] for i in idx], [labs[i] for i in idx], loc="center", ncol=5, fontsize=S.FS_TICK, frameon=False,
               handlelength=1.2, handletextpad=0.4, columnspacing=1.4, labelspacing=0.35, borderaxespad=0)


def panel_a(fig) -> None:
    S.letter(fig, 0.5, 11.5, "a")
    q = pd.read_csv(V.QUART, sep="\t")
    order, colour = bar_models()
    ax = S.axes_mm(fig, 14.0, 15.0, 164.0, 31.0)
    centres = [0.0, 1.2, 2.2, 3.2, 4.2]
    vals, lo, hi = {}, {}, {}
    for m in order:
        t = q[q.model == m].set_index("quartile").loc[["Q1", "Q2", "Q3", "Q4"]]
        vals[m] = [100 * float(t.overall_H.iloc[0])] + list(t.acc)
        lo[m] = [np.nan] + list(t.lo); hi[m] = [np.nan] + list(t.hi)
        src(panel="a", model=m, group="all", acc=round(vals[m][0], 2))
        for k, r in t.iterrows():
            src(panel="a", model=m, quartile=k, range=r["range"], n=int(r["n"]), acc=round(r.acc, 2), lo=round(r.lo, 2), hi=round(r.hi, 2))
    d = pd.read_csv(V.DETECT, sep="\t")  # overall interval for ContrasTED, from the same seeds
    ca = d[(d.model == "ContrasTED") & (d.tier == "all")].iloc[0]
    lo["ContrasTED"][0], hi["ContrasTED"][0] = float(ca.lo), float(ca.hi)
    bars(ax, centres, vals, lo, hi, order, colour)
    ax.axvline(0.6, color=C.GREY, lw=0.6, zorder=1)
    n = q[q.model == order[0]].set_index("quartile")
    fmt = lambda r: "–".join(f"{int(v):,}" for v in r.split("–"))  # noqa: E731
    labels = [f"All\n({int(n['n'].sum()):,})"] + [f"{fmt(n.loc[k, 'range'])}\n({int(n.loc[k, 'n'])})" for k in ("Q1", "Q2", "Q3", "Q4")]
    ax.set(ylim=(0, 100), yticks=[0, 20, 40, 60, 80, 100], xlim=(-0.5, 4.7), xticks=centres)
    ax.set_xticklabels(labels)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel(YLAB, labelpad=2)
    ax.set_xlabel("CATH training domains per superfamily\n(test superfamilies)", labelpad=2, linespacing=1.0)
    S.apply_style(ax, "y")


LETTERS = {"a": "a", "c": "b", "d": "c", "e": "d"}  # panel b (accuracy as searches fail) was removed; it is Fig. 3b


def panel_c(fig, pairs, stats) -> None:
    letter = S.letter  # nc10's panel c draws its own letter; redraw it as b
    S.letter = lambda f, x, y, s: letter(f, x, y, LETTERS[s])
    try:
        V.panel_c(fig, pairs, stats)
    finally:
        S.letter = letter


def panel_d(fig) -> None:
    S.letter(fig, 95.0, 60.0, LETTERS["d"])
    rows = json.loads(V.BINS.read_text())
    ax = S.axes_mm(fig, 109, 66, 69, 27)
    bins = [r["bin"] if not r["bin"].startswith("0.70") else "≥0.70" for r in rows]
    spec = (("d_trained", C.NAVY, "o", "ContrasTED distance", -0.2), ("log_bits", C.SKY, "s", "Foldseek bit score", 0.0),
            ("max_tm", C.GREY, "D", "TM-score", 0.2))
    for i in range(1, len(bins), 2):
        ax.axvspan(i - 0.5, i + 0.5, color="#F4F4F4", lw=0, zorder=0)
    for key, col, mk, lab, off in spec:
        xs = np.arange(len(bins)) + off
        ys = [r[f"auc_{key}"] for r in rows]
        lo, hi = [r[f"auc_{key}_ci"][0] for r in rows], [r[f"auc_{key}_ci"][1] for r in rows]
        ax.plot(xs, ys, "-", color=col, lw=0.7, alpha=0.8, zorder=2)
        ax.vlines(xs, lo, hi, color=col, lw=0.9, zorder=2)
        ax.plot(xs, ys, mk, color=col, ms=3.8 if mk != "D" else 3.2, ls="none", mec="white", mew=0.3, zorder=3)
        for r in rows:
            src(panel="d", score=lab, bin=r["bin"], pairs=r["pairs"], queries=r["queries"], auc=round(r[f"auc_{key}"], 4),
                lo=round(r[f"auc_{key}_ci"][0], 4), hi=round(r[f"auc_{key}_ci"][1], 4))
    ax.axhline(0.5, color=S.MUTED, lw=0.6, ls=(0, (3, 3)), zorder=1)
    S.apply_style(ax, "y")
    ax.set_xticks(range(len(bins))); ax.set_xticklabels(bins); ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.5, len(bins) - 0.5)
    ax.set(ylim=(0.3, 1.0), yticks=[0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("TM-score of the pair", labelpad=2)
    ax.set_ylabel("Homologue–analogue AUC", labelpad=2)
    ax.text(len(bins) - 0.55, 0.49, "chance", ha="right", va="top", fontsize=S.FS_TICK, color=INK)
    key = S.axes_mm(fig, 103, 103.5, 75, 4); key.axis("off")
    key.legend([Line2D([], [], color=col, lw=0.7, marker=mk, mfc=col, mec="white", mew=0.3, ms=3.8) for _, col, mk, _, _ in spec],
               [lab for *_, lab, _ in spec], loc="center", ncol=3, columnspacing=0.9, fontsize=S.FS_TICK, frameon=False, handlelength=1.4,
               handletextpad=0.35, borderaxespad=0)


def panel_e(fig, res: dict, cur: pd.DataFrame) -> None:
    top = 113.0
    S.letter(fig, 0.5, top, LETTERS["e"])
    alpha, lam, cut = 100 * res["alpha"], res["lambda"], V.CUT
    key = S.axes_mm(fig, 6, top - 0.7, 90, 4); key.axis("off")
    key.legend([Line2D([], [], color=INK, lw=1.5), Line2D([], [], color=INK, lw=0.7, ls=(0, (1, 1.2))), Line2D([], [], color="#E6E6E6", lw=5)],
               ["conformal bound", "observed", "both errors ≤ target"], loc="center left", ncol=3, fontsize=S.FS_TICK, handlelength=1.4,
               handletextpad=0.4, columnspacing=0.9, borderaxespad=0)
    YMAX = 6.5
    ax = S.axes_mm(fig, 14, top + 7, 73, 36)
    ax.axvspan(0.10, lam, color="#F1F1F1", lw=0, zorder=0)
    ax.axhline(alpha, color=INK, lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.plot(cur["d"], 100 * cur["absent_bound"], color=C.RED, lw=1.5, zorder=4)
    ax.plot(cur["d"], 100 * cur["absent_rate"], color=C.RED, lw=0.7, ls=(0, (1, 1.2)), zorder=4)
    ax.plot(cur["d"], 100 * cur["known_bound"], color=C.NAVY, lw=1.5, zorder=4)
    ax.plot(cur["d"], 100 * cur["known_wrong"], color=C.NAVY, lw=0.7, ls=(0, (1, 1.2)), zorder=4)
    ax.axvline(cut, color=INK, lw=0.9, zorder=3)
    ax.text(0.103, alpha + 0.2, f"target {alpha:.1f}%", color=INK, fontsize=S.FS_TICK, va="bottom")
    ax.text(cut + 0.004, 6.05, "d ≤ 0.25", color=INK, fontsize=S.FS_TICK, va="center")
    # the withheld bound leaves the axis: mark where, and give its value at d = 0.40
    x_exit = float(cur.loc[cur.absent_bound * 100 > YMAX, "d"].min())
    at40 = float(100 * cur.loc[(cur.d - 0.40).abs().idxmin(), "absent_bound"])
    ax.annotate("", xy=(x_exit + 0.002, YMAX + 0.45), xytext=(x_exit + 0.002, YMAX - 0.05), annotation_clip=False,
                arrowprops=dict(arrowstyle="-|>", color=C.RED, lw=0.8, mutation_scale=5, shrinkA=0, shrinkB=0))
    src(panel="e", note="withheld bound at d = 0.40 (%)", value=round(at40, 2))
    ax.text(x_exit + 0.008, 5.9, "withheld\nsuperfamily", color=INK, fontsize=S.FS_TICK, ha="left", va="center",
            linespacing=1.0)
    ax.text(0.397, 1.95, "known\nsuperfamily", color=INK, fontsize=S.FS_TICK, ha="right", va="top", linespacing=1.0)
    S.apply_style(ax, "y")
    ax.set(xlim=(0.10, 0.40), ylim=(0, YMAX), yticks=[0, 2, 4, 6], xticks=[0.1, 0.2, 0.3, 0.4])
    ax.set_ylabel("Error rate (%)", labelpad=1.5); ax.set_xlabel("Distance cutoff d", labelpad=1.5)
    ax2 = S.axes_mm(fig, 109, top + 7, 69, 36)
    ax2.axvspan(0.10, lam, color="#F1F1F1", lw=0, zorder=0)
    ax2.plot(cur["d"], 100 * cur["precision"], color=C.GOLD, lw=1.4)
    ax2.plot(cur["d"], 100 * cur["recall"], color=C.NAVY, lw=1.4)
    ax2.axvline(cut, color=INK, lw=0.9)
    k = res["at_cutoff"]["known"]
    ax2.plot([cut, cut], [100 * k["precision"], 100 * k["coverage"]], "o", color=INK, ms=3.2, zorder=5)
    ax2.text(cut + 0.006, 100 * k["precision"] - 3, f"{100 * k['precision']:.1f}%", fontsize=S.FS_TICK, color=INK, va="top")
    ax2.text(cut + 0.006, 100 * k["coverage"] - 3, f"{100 * k['coverage']:.1f}%", fontsize=S.FS_TICK, color=INK, va="top")
    ax2.text(0.103, 100 * k["precision"] - 6, "precision", color=INK, fontsize=S.FS_TICK, va="top")
    ax2.text(0.33, 64, "recall", color=INK, fontsize=S.FS_TICK, va="center")
    S.apply_style(ax2, "y")
    ax2.set(xlim=(0.10, 0.40), ylim=(0, 105), yticks=[0, 25, 50, 75, 100], xticks=[0.1, 0.2, 0.3, 0.4])
    ax2.set_xlabel("Distance cutoff d", labelpad=1.5); ax2.set_ylabel("Known-superfamily\nqueries (%)", labelpad=1.5, linespacing=1.0)
    for r in cur.to_dict("records"):
        src(panel="e", **{k_: r[k_] for k_ in ("d", "known_bound", "known_wrong", "absent_bound", "absent_rate", "precision", "recall")})


def build() -> None:
    fig, _ = C.new_fig(HEIGHT)
    res = json.loads((V.CF / "final.json").read_text())
    cur = pd.read_csv(V.CF / "final_curves.tsv", sep="\t")
    pairs = V.F.geometry.relabel_classes(pl.read_csv(V.F.PAIRS, separator="\t"))
    stats = json.loads(V.F.PAIR_STATS.read_text())
    shared_key(fig)
    panel_a(fig); panel_c(fig, pairs, stats); panel_d(fig); panel_e(fig, res, cur)
    for x0, x_mm in ((14.0, 5.6), (109.0, 100.5)):
        for a in fig.axes:
            if a.get_ylabel() and abs(a.get_position().x0 * S.WIDTH - x0) < 1.0:
                a.yaxis.set_label_coords(x_mm / S.WIDTH, 0.5, transform=blended_transform_factory(fig.transFigure, a.transAxes))
    for r in SOURCE:
        r["panel"] = LETTERS[r["panel"]]
    issues = C.save(fig, STEM, SOURCE)
    print("audit issues:", len(issues), issues[:5])


if __name__ == "__main__":
    build()
