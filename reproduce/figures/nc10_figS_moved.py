"""Supplementary figures for the panels moved out of the main figures in v10 (data and drawing code unchanged).

  nc10_figS_benchmark  a  benchmark evidence classes, ContrasTED and Foldseek under the HomCheck rules (v9 Fig. 3a; nc7_fig3.panel_a)
                       b  recall on known queries against withheld-superfamily domains assigned, H50 model (v9 Fig. 2e)
                       c  queries per second (v9 Fig. 2f)
  nc10_figS_folds      a  TED v1.1 superfamily labels by CATH topology and superfamily (v9 Fig. 1d; nc6_fig1.panel_sunburst)
                       b  UMAP of ContrasTED embeddings for the eight largest superfamilies (v9 Fig. 1e; nc6_fig1.panel_b)
  nc10_figS_distance   a  site and EC differences by ContrasTED distance of the assignment (v9 Fig. 4c)
                       b  domains added by relaxing the ContrasTED distance cutoff, with the conformal bound (v9 Fig. 5d)

    uv run --frozen --no-sync python analysis/natcomms_v10/nc10_figS_moved.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "reproduce/_compat/analysis/natcomms_v6"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common as C  # noqa: E402
from reproduce._compat.analysis.natcomms_v7 import nc7_fig3 as F3  # noqa: E402
from reproduce._compat.analysis.natcomms_v7 import nc7_fig4 as F4  # noqa: E402

S = C.S
G1 = ROOT / "outputs/natcomms_figures_2026-10-29/ws_g_fig3_calibration/g1_operating_curves"
SPEED = ROOT / "outputs/natcomms_v6/speed_benchmark.json"


def h50_curves(fig, x: float, top: float, src: list) -> None:
    cur = pd.read_csv(G1 / "g1_curves.tsv", sep="\t"); cur = cur[cur["head"] == "H50"]
    bands = pd.read_csv(G1 / "g1_bands.tsv", sep="\t"); bands = bands[bands["head"] == "H50"]
    pts = pd.read_csv(G1 / "g1_operating_points.tsv", sep="\t"); pts = pts[pts["head"] == "H50"].set_index(["arm", "setting"])
    ax = S.axes_mm(fig, x, top, 66, 33)
    for arm, col, lab in (("foldseek", C.SKY, "Foldseek (minimum TM-score)"), ("contrasted", C.NAVY, "ContrasTED (distance)")):
        g = cur[cur.arm == arm].sort_values(["withheld_rate", "known_recall"])
        xx, yy = np.r_[0.0, g.withheld_rate.to_numpy()], np.r_[0.0, np.maximum.accumulate(g.known_recall.to_numpy())]
        b = bands[(bands.arm == arm) & bands.band_low.notna()]
        ax.fill_betweenx(100 * b.known_recall, 100 * np.minimum(b.band_low, xx.max()), 100 * np.minimum(b.band_high, xx.max()), color=col, alpha=0.18, lw=0)
        ax.plot(100 * xx, 100 * yy, color=col, lw=1.5, drawstyle="steps-post", label=lab, zorder=4)
        src += [{"panel": "b", "arm": arm, "withheld_rate": a, "known_recall": r} for a, r in zip(xx, yy)]
    pc = pts.loc[("contrasted", "d <= 0.25")]
    ax.plot(100 * pc.withheld_rate, 100 * pc.known_recall, "o", color=C.NAVY, mec="white", ms=5.5, zorder=5)
    ax.annotate("d ≤ 0.25", (100 * pc.withheld_rate, 100 * pc.known_recall), xytext=(-4, 7), textcoords="offset points", ha="right", fontsize=S.FS_TICK,
                color=C.NAVY)
    S.apply_style(ax, "both")
    ax.set(xlim=(0, 20), ylim=(0, 100), xticks=[0, 5, 10, 15, 20], yticks=[0, 50, 100])
    ax.set_xlabel("Withheld-superfamily domains assigned (%)", labelpad=1.5)
    ax.set_ylabel("Recall, known\nsuperfamilies (%)", labelpad=1.5, linespacing=1.0)
    h, lab = ax.get_legend_handles_labels()
    ax.legend(h[::-1], lab[::-1], loc="lower right", frameon=False, fontsize=S.FS_TICK, handlelength=1.4)


def speed(fig, cv, x: float, top: float, src: list, w: float = 60.0) -> None:
    q = json.loads(SPEED.read_text())["queries_per_second"]
    rows = [("ContrasTED", q["contrasted_lookup_t1"], C.NAVY), ("Foldseek (sensitive)", q["foldseek_exhaustive_t1"], C.SKY), None,
            ("ContrasTED, 1 GPU", q["contrasted_end_to_end_gpu"], C.NAVY), ("Foldseek (sensitive), 16 threads", q["foldseek_exhaustive_t16"], C.SKY)]
    ax = S.axes_mm(fig, x + 47.0, top + 7, w, 24)
    ys, labels, y = [], [], 0.0
    for r in rows:
        if r is None:
            y += 0.9; continue
        name, v, col = r
        ax.axhline(y, color=C.GREY, lw=0.4, ls=(0, (1, 1.5)), zorder=1)
        ax.plot(v, y, "o", color=col, ms=5.0, mec="white", mew=0.5, zorder=3)
        ax.text(v * 2.2, y, f"{v:,.0f}" if v >= 10 else f"{v:.1f}", va="center", ha="left", fontsize=S.FS_TICK, color=C.INK, zorder=4,
                bbox=dict(facecolor="white", edgecolor="none", boxstyle="square,pad=0.15"))
        ys.append(y); labels.append(name); src.append({"panel": "c", "method": name, "queries_per_second": v}); y += 1.0
    ax.set_xscale("log"); ax.set(xlim=(0.1, 3e6), ylim=(y - 0.4, -0.6), yticks=ys); ax.set_yticklabels(labels)
    ax.set_xticks([1, 100, 10000]); ax.set_xticklabels(["1", "100", "10,000"]); ax.tick_params(axis="y", length=0)
    S.apply_style(ax, "x"); ax.set_xlabel("Queries per second (log scale)", labelpad=1.5)
    C.T(cv, x, top + 3.4, "Search, one CPU thread", weight="bold")
    C.T(cv, x, top + 19.5, "Including query encoding", weight="bold")


def build_benchmark() -> None:
    fig, cv = C.new_fig(48.0)                     # the evidence-class Venn diagram stays in main-text Fig. 3a
    src: list = []
    S.letter(fig, 0.5, 1, "a"); h50_curves(fig, 16.0, 7.0, src)
    S.letter(fig, 92.0, 1, "b"); speed(fig, cv, 96.0, 4.0, src, w=34.0)
    print("benchmark", C.save(fig, "nc10_figS_benchmark", src))


def build_folds() -> None:
    spec = importlib.util.spec_from_file_location("nc6_fig1", ROOT / "reproduce/_compat/analysis/natcomms_v6/nc6_fig1.py")
    F1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(F1)
    F1.LOW_TOP = 2.0                                     # draw the lower row of the v9 Fig. 1 at the top of a new figure
    fig, _ = C.new_fig(F1.LOW_BOT - 49.0 + 4.0)
    low = F1.region(fig, F1.LOW_TOP, 49.0, F1.LOW_BOT)
    F1.panel_sunburst(low); F1.panel_b(low)
    for t in fig.texts:                                  # the panel letters were d and e in the main figure
        if t.get_text() in ("d", "e") and abs(t.get_fontsize() - S.FS_LETTER) < 0.1:
            t.set_text({"d": "a", "e": "b"}[t.get_text()])
    print("folds", C.save(fig, "nc10_figS_folds", F1.SOURCE))


def build_distance() -> None:
    spec = importlib.util.spec_from_file_location("nc8_fig5", ROOT / "reproduce/_compat/analysis/natcomms_v7/nc8_fig5.py")
    N8 = importlib.util.module_from_spec(spec); spec.loader.exec_module(N8)
    fig, cv = C.new_fig(44.0)
    src: list = []
    N8.SOURCE = src; F4.SOURCE.clear()
    S.letter(fig, 0.5, 1.0, "a")
    F4.panel_bands(fig, cv, 0.0)                          # axes at x 126 in the main figure; moved below
    S.letter(fig, 96.0, 1.0, "b")
    N8.panel_d(fig, 0.0)                                  # axes at x 76
    ax_bands, ax_near = fig.axes[-2], fig.axes[-1]
    for ax, x in ((ax_bands, 16.0), (ax_near, 112.0)):
        p = ax.get_position(); ax.set_position([x / S.WIDTH, p.y0, p.width, p.height])
    for t in ax_near.texts:
        if t.get_text() == "Near miss":
            t.set_text("shaded: d 0.25–0.30"); t.set_fontweight("normal")
            t.set_transform(ax.transAxes); t.set_position((0.0, 1.06)); t.set_ha("left"); t.set_va("bottom")
    src += [{**r, "panel": "a"} for r in F4.SOURCE]
    print("distance", C.save(fig, "nc10_figS_distance", src))


if __name__ == "__main__":
    build_benchmark(); build_distance()     # build_folds() retired: those panels are main-text Fig. 1d,e again
