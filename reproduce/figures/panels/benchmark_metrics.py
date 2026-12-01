"""Benchmark metrics for the ContrasTED manuscript figures."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import polars as pl  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

from reproduce.figures.panels import common as C  # noqa: E402
from reproduce.figures.panels import pair_similarity as F  # noqa: E402

S = C.S
STEM = "benchmark_metrics"
HEIGHT = 166.0
CF = ROOT / "outputs/analysis/model_evaluation/conformal"
QUART = ROOT / "outputs/analysis/model_evaluation/identity_quartiles.tsv"
DETECT = ROOT / "outputs/analysis/functional_evidence/sequence_detectability/e10_by_detectability.tsv"
BINS = ROOT / "outputs/analysis/model_evaluation/homology_auc_by_tm.json"
CUT = 0.25
SOURCE: list[dict] = []

# one series style for a and b: ContrasTED and Foldseek in colour, comparators in greys (design brief: muted comparators)
SERIES = {  # model: (label, line colour, label colour, marker, lw, ms, z)
    "ContrasTED": ("ContrasTED", C.NAVY, C.NAVY, "o", 1.8, 4.4, 6),
    "Foldseek (sensitive)": ("Foldseek", C.SKY, S.SKY_EDGE, "s", 1.3, 3.6, 5),
    "CATHe2": ("CATHe2", "#6B7077", "#4A4F55", "^", 0.9, 3.4, 4),
    "TM-Vec (CATH)": ("TM-Vec", "#9A9FA6", "#4A4F55", "D", 0.9, 2.9, 3),
    "ProstT5-AA‖3Di": ("ProstT5, untrained", "#B9BDC3", "#4A4F55", "v", 0.9, 3.4, 3),
    "HH-suite3": ("HH-suite3", "#CDD0D5", "#4A4F55", "P", 0.9, 3.4, 2),
    "ContrasTED (CATH only)": ("ContrasTED, CATH only", C.tint(C.NAVY, 0.45), C.tint(C.NAVY, 0.15), "o", 1.0, 3.0, 5),
}


def src(**kw) -> None:
    SOURCE.append(kw)


def end_labels(ax, ends: list[tuple], x_end: float, h_mm: float, ylim: tuple[float, float], pitch_mm: float = 3.3) -> None:
    """Direct labels at the right end of each series, pushed apart to at least pitch_mm."""
    ends = sorted(ends, key=lambda e: e[1])
    ys = [e[1] for e in ends]
    gap = pitch_mm * (ylim[1] - ylim[0]) / h_mm
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + gap)
    over = ys[-1] - (ylim[1] + 0.5 * gap)
    if over > 0:
        ys = [y - over for y in ys]
    for (lab, _, col, bold), y in zip(ends, ys):
        ax.text(x_end, y, lab, color=col, fontsize=S.FS_TICK, va="center", ha="left", clip_on=False, fontweight="bold" if bold else "normal")


def series(ax, xs, ys, model, lo=None, hi=None):
    lab, col, tcol, mk, lw, ms, z = SERIES[model]
    ls = (0, (3, 1.6)) if "CATH only" in model else "-"
    ax.plot(xs, ys, ls=ls, color=col, lw=lw, zorder=z)
    ax.plot(xs, ys, mk, color=col, ms=ms, mec="white" if model == "ContrasTED" else col, mew=0.4, zorder=z + 0.1)
    if lo is not None:
        ax.vlines(xs, lo, hi, color=col, lw=1.0, zorder=z - 0.5)
    return lab, tcol


def shared_key(fig) -> None:
    """One key for a and b, which draw the same series in the same style."""
    order = ["ContrasTED", "Foldseek (sensitive)", "CATHe2", "TM-Vec (CATH)", "ContrasTED (CATH only)", "ProstT5-AA‖3Di", "HH-suite3"]
    hs, labs = [], []
    for m in order:
        lab, col, _, mk, lw, ms, _ = SERIES[m]
        hs.append(Line2D([], [], color=col, lw=lw, ls=(0, (3, 1.6)) if "CATH only" in m else "-", marker=mk, ms=ms, mec="white" if m == "ContrasTED" else col, mew=0.4))
        labs.append("Foldseek (sensitive)" if m == "Foldseek (sensitive)" else lab)
    key = S.axes_mm(fig, 8, 0.5, 170, 9); key.axis("off")
    leg = key.legend(hs, labs, loc="center", ncol=4, fontsize=S.FS_TICK, frameon=False, handlelength=2.0, handletextpad=0.4, columnspacing=1.4,
                     labelspacing=0.35, borderaxespad=0)
    for t in leg.get_texts():
        if t.get_text() in ("ContrasTED", "Foldseek (sensitive)"):
            t.set_fontweight("bold")


def panel_a(fig) -> None:
    S.letter(fig, 0.5, 11.5, "a")
    q = pd.read_csv(QUART, sep="\t")
    models = ["ContrasTED", "Foldseek (sensitive)", "CATHe2", "TM-Vec (CATH)", "ProstT5-AA‖3Di", "HH-suite3"]
    x, w, h, ylim = 14.0, 72.0, 31.0, (50.0, 100.0)
    ax = S.axes_mm(fig, x, 15.0, w, h)
    ends = []
    for m in models:
        t = q[q.model == m].set_index("quartile").loc[["Q1", "Q2", "Q3", "Q4"]]
        lab, tcol = series(ax, range(4), t.acc, m, *((t.lo, t.hi) if m == "ContrasTED" else (None, None)))
        ends.append((lab, float(t.acc.iloc[-1]), tcol, m in ("ContrasTED", "Foldseek (sensitive)")))
        for k, r in t.iterrows():
            src(panel="a", model=m, quartile=k, range=r["range"], n=int(r["n"]), acc=round(r.acc, 2), lo=round(r.lo, 2), hi=round(r.hi, 2))
    n = q[q.model == "ContrasTED"].set_index("quartile").loc[["Q1", "Q2", "Q3", "Q4"]]
    fmt = lambda r: "–".join(f"{int(v):,}" for v in r.split("–"))  # noqa: E731
    ax.set(xlim=(-0.3, 3.3), ylim=ylim, yticks=[50, 60, 70, 80, 90, 100])
    ax.set_xticks(range(4)); ax.set_xticklabels([f"{fmt(r['range'])}\n({int(r['n'])})" for _, r in n.iterrows()])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("H-level accuracy (%)", labelpad=2)
    ax.set_xlabel("CATH training domains per superfamily\n(test superfamilies)", labelpad=2, linespacing=1.0)
    S.apply_style(ax, "y")


def panel_b(fig) -> None:
    S.letter(fig, 95.0, 11.5, "b")
    d = pd.read_csv(DETECT, sep="\t")
    tiers = ["all", "seq_fails", "seq_prof_fail"]
    names = ["All", "Sequence\nsearch fails", "Profile search\nalso fails"]
    models = ["ContrasTED", "ContrasTED (CATH only)", "Foldseek (sensitive)", "CATHe2", "TM-Vec (CATH)", "ProstT5-AA‖3Di"]
    x, w, h, ylim = 109.0, 69.0, 31.0, (40.0, 100.0)
    ax = S.axes_mm(fig, x, 15.0, w, h)
    ends = []
    for m in models:
        t = d[d.model == m].set_index("tier").loc[tiers]
        lab, tcol = series(ax, range(3), t.acc, m, *((t.lo, t.hi) if m == "ContrasTED" else (None, None)))
        ends.append((lab, float(t.acc.iloc[-1]), tcol, m in ("ContrasTED", "Foldseek (sensitive)")))
        for k, r in t.iterrows():
            src(panel="b", model=m, tier=k, n=int(r.n), acc=round(r.acc, 2), lo=round(r.lo, 2), hi=round(r.hi, 2))
    n = d[d.model == "ContrasTED"].set_index("tier").loc[tiers].n.astype(int)
    ax.set(xlim=(-0.3, 2.3), ylim=ylim, yticks=[40, 60, 80, 100])
    ax.set_xticks(range(3)); ax.set_xticklabels([f"{a}\n({k:,})" for a, k in zip(names, n)])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("H-level accuracy (%)", labelpad=2)
    S.apply_style(ax, "y")


def panel_c(fig, pairs, stats) -> None:
    S.letter(fig, 0.5, 60.0, "c")
    ax = [S.axes_mm(fig, 14, 66, 33, 27), S.axes_mm(fig, 51, 66, 33, 27)]
    F.plot_tm(ax, pairs, stats)
    handles = [Line2D([], [], color=F.geometry.COLORS[g], lw=1.6) for g in F.geometry.ORDER]
    ax[0].legend(handles, ["Same superfamily", "Same topology", "Different topology"], loc="upper left", bbox_to_anchor=(-0.32, -0.32), ncol=3,
                 fontsize=S.FS_TICK, handlelength=1.2, columnspacing=0.7, borderaxespad=0)
    src(panel="c", note="pairs and contours as in nc2_fig2 (PAIRS, PAIR_STATS)", pairs=int(pairs.height))


def panel_d(fig) -> None:
    S.letter(fig, 95.0, 60.0, "d")
    rows = json.loads(BINS.read_text())
    ax = S.axes_mm(fig, 109, 66, 69, 27)
    bins = [r["bin"] if not r["bin"].startswith("0.70") else "≥0.70" for r in rows]
    spec = (("d_trained", C.NAVY, "o", "ContrasTED distance", -0.2), ("log_bits", C.SKY, "s", "Foldseek bit score", 0.0),
            ("max_tm", C.GREY, "D", "TM-score", 0.2))
    for key, col, mk, lab, off in spec:
        xs = np.arange(len(bins)) + off
        ys = [r[f"auc_{key}"] for r in rows]
        lo, hi = [r[f"auc_{key}_ci"][0] for r in rows], [r[f"auc_{key}_ci"][1] for r in rows]
        ax.vlines(xs, lo, hi, color=col, lw=0.9, zorder=2)
        ax.plot(xs, ys, mk, color=col, ms=3.8 if mk != "D" else 3.2, ls="none", zorder=3)
        for r in rows:
            src(panel="d", score=lab, bin=r["bin"], pairs=r["pairs"], queries=r["queries"], auc=round(r[f"auc_{key}"], 4),
                lo=round(r[f"auc_{key}_ci"][0], 4), hi=round(r[f"auc_{key}_ci"][1], 4))
    ax.axhline(0.5, color=S.MUTED, lw=0.6, ls=(0, (3, 3)), zorder=1)
    S.apply_style(ax, "y")
    ax.set_xticks(range(len(bins))); ax.set_xticklabels(bins); ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.55, len(bins) - 0.45)
    ax.set(ylim=(0.3, 1.0), yticks=[0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("TM-score of the pair", labelpad=2)
    ax.set_ylabel("Homologue–analogue AUC", labelpad=2)
    ax.text(len(bins) - 0.5, 0.49, "chance", ha="right", va="top", fontsize=S.FS_TICK, color=C.INK)
    key = S.axes_mm(fig, 103, 103.5, 75, 4); key.axis("off")
    key.legend([Line2D([], [], ls="none", marker=mk, mfc=col, mec=col, ms=3.8) for _, col, mk, _, _ in spec], [lab for *_, lab, _ in spec],
               loc="center", ncol=3, columnspacing=0.7, fontsize=S.FS_TICK, frameon=False, handlelength=0.8, handletextpad=0.3, borderaxespad=0)


def panel_e(fig, res: dict, cur: pd.DataFrame) -> None:
    top = 113.0
    S.letter(fig, 0.5, top, "e")
    alpha, lam = 100 * res["alpha"], res["lambda"]
    key = S.axes_mm(fig, 6, top - 0.7, 90, 4); key.axis("off")
    key.legend([Line2D([], [], color=C.INK, lw=1.5), Line2D([], [], color=C.INK, lw=0.7, ls=(0, (1, 1.2))), Line2D([], [], color="#E6E6E6", lw=5)],
               ["conformal bound", "observed", "both errors ≤ target"], loc="center left", ncol=3, fontsize=S.FS_TICK, handlelength=1.4, handletextpad=0.4,
               columnspacing=0.9, borderaxespad=0)
    ax = S.axes_mm(fig, 14, top + 7, 73, 36)
    ax.axvspan(0.10, lam, color="#F1F1F1", lw=0, zorder=0)
    ax.axhline(alpha, color=C.MUTED, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.plot(cur["d"], 100 * cur["absent_bound"], color=C.RED, lw=1.5, zorder=4)
    ax.plot(cur["d"], 100 * cur["absent_rate"], color=C.RED, lw=0.7, ls=(0, (1, 1.2)), zorder=4)
    ax.plot(cur["d"], 100 * cur["known_bound"], color=C.NAVY, lw=1.5, zorder=4)
    ax.plot(cur["d"], 100 * cur["known_wrong"], color=C.NAVY, lw=0.7, ls=(0, (1, 1.2)), zorder=4)
    ax.axvline(CUT, color=C.INK, lw=0.7, zorder=3)
    ax.text(0.103, alpha + 0.25, f"target {alpha:.1f}%", color=C.INK, fontsize=S.FS_TICK, va="bottom")
    ax.text(CUT + 0.004, 5.9, "d ≤ 0.25", color=C.INK, fontsize=S.FS_TICK, va="center", weight="bold")
    ax.text(0.33, 4.6, "withheld\nsuperfamily", color=C.RED, fontsize=S.FS_TICK, ha="left", va="center", linespacing=1.0)
    ax.text(0.397, 1.3, "known\nsuperfamily", color=C.NAVY, fontsize=S.FS_TICK, ha="right", va="center", linespacing=1.0)
    S.apply_style(ax, "y")
    ax.set(xlim=(0.10, 0.40), ylim=(0, 6.5), yticks=[0, 2, 4, 6], xticks=[0.1, 0.2, 0.3, 0.4])
    ax.set_ylabel("Error rate (%)", labelpad=1.5); ax.set_xlabel("Distance cutoff d", labelpad=1.5)
    ax2 = S.axes_mm(fig, 109, top + 7, 69, 36)
    ax2.axvspan(0.10, lam, color="#F1F1F1", lw=0, zorder=0)
    ax2.plot(cur["d"], 100 * cur["precision"], color=C.GOLD, lw=1.4)
    ax2.plot(cur["d"], 100 * cur["recall"], color=C.NAVY, lw=1.4)
    ax2.axvline(CUT, color=C.INK, lw=0.7)
    k = res["at_cutoff"]["known"]
    ax2.plot([CUT, CUT], [100 * k["precision"], 100 * k["coverage"]], "o", color=C.INK, ms=3.2, zorder=5)
    ax2.text(CUT + 0.006, 100 * k["precision"] + 2.5, f"{100 * k['precision']:.1f}%", fontsize=S.FS_TICK, color=C.INK, va="bottom", weight="bold")
    ax2.text(CUT + 0.006, 100 * k["coverage"] - 3, f"{100 * k['coverage']:.1f}%", fontsize=S.FS_TICK, color=C.INK, va="top", weight="bold")
    ax2.text(0.103, 100 * k["precision"] - 6, "precision", color=C.INK, fontsize=S.FS_TICK, va="top")
    ax2.text(0.33, 64, "recall", color=C.INK, fontsize=S.FS_TICK, va="center")
    S.apply_style(ax2, "y")
    ax2.set(xlim=(0.10, 0.40), ylim=(0, 105), yticks=[0, 25, 50, 75, 100], xticks=[0.1, 0.2, 0.3, 0.4])
    ax2.set_xlabel("Distance cutoff d", labelpad=1.5); ax2.set_ylabel("Known-superfamily\nqueries (%)", labelpad=1.5, linespacing=1.0)
    for r in cur.to_dict("records"):
        src(panel="e", **{k_: r[k_] for k_ in ("d", "known_bound", "known_wrong", "absent_bound", "absent_rate", "precision", "recall")})


def build() -> None:
    fig, _ = C.new_fig(HEIGHT)
    res = json.loads((CF / "final.json").read_text())
    cur = pd.read_csv(CF / "final_curves.tsv", sep="\t")
    pairs = F.geometry.relabel_classes(pl.read_csv(F.PAIRS, separator="\t"))
    stats = json.loads(F.PAIR_STATS.read_text())
    shared_key(fig)
    panel_a(fig); panel_b(fig); panel_c(fig, pairs, stats); panel_d(fig); panel_e(fig, res, cur)
    # y-axis titles in each column share one vertical line
    for x0, x_mm in ((14.0, 5.6), (109.0, 100.5)):
        for a in fig.axes:
            if a.get_ylabel() and abs(a.get_position().x0 * S.WIDTH - x0) < 1.0:
                a.yaxis.set_label_coords(x_mm / S.WIDTH, 0.5, transform=blended_transform_factory(fig.transFigure, a.transAxes))
    issues = C.save(fig, STEM, SOURCE)
    print("audit issues:", len(issues), issues[:5])


if __name__ == "__main__":
    build()
