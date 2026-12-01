"""Ted assignments for the ContrasTED manuscript figures."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import matplotlib.image as mpimg  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from scipy.stats import gaussian_kde  # noqa: E402

from reproduce.figures.panels import figure_style as S  # noqa: E402

EXP = S.OUT / "ted_expansion"
MID = S.OUT / "midnight_zone"
WSB = ROOT / "outputs/analysis/reference_evidence/ted_precision/tables"
Q_LANE = "#A9ADD0"  # light navy: TED query assigned by ContrasTED
R_LANE = "#F3D08A"  # light gold: CATH reference


def short_id(dom: str) -> str:
    m = re.match(r"AF-(\w+)-F1-model_v4_(TED\d+)", dom)
    return f"{m.group(1)}_{m.group(2)}" if m else dom


# ------------------------------------------------------------------ a

STATES = (("H", "TED superfamily"), ("T_fs", "TED topology,\nFoldseek"), ("T_fc", "TED topology,\nFoldclass"),
          ("none", "TED none"))


def plot_transitions(ax, lt: pd.DataFrame) -> None:
    lt = lt.set_index("state")
    ys = np.arange(len(STATES))[::-1]
    for y, (key, _) in zip(ys, STATES, strict=True):
        r = lt.loc[key]
        tot = r["total"]
        segs = (
            (r["agreed"] + r["contrasted_only"] + r["contrasted_h_foldseek_t"], S.NAVY),
            (r["foldseek_only"] + r["disagree"], S.SKY),
            (r["t_seed"] + r["neither"], S.GREY_LIGHT),
        )
        left = 0.0
        for v, colour in segs:
            ax.barh(y, 100 * v / tot, left=left, height=0.62, color=colour, lw=0)
            left += 100 * v / tot
        ax.text(101.5, y, f"{tot / 1e6:.1f} M", va="center", ha="left", fontsize=S.FS_TICK, color=S.MUTED)
        if key != "H":
            w = 100 * segs[0][0] / tot
            inside = w > 12
            ax.text(1.0 if inside else w + 1.0, y, f"{segs[0][0] / 1e6:.1f} M", va="center", ha="left",
                    fontsize=S.FS_TICK, color="white" if inside else S.NAVY, fontweight="bold")
    ax.set_yticks(ys)
    ax.set_yticklabels([lab for _, lab in STATES])
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 50, 100])
    ax.set_ylim(-0.6, len(STATES) - 0.4)
    S.apply_style(ax, None)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Domains (%)", labelpad=2)
    ax.legend([Rectangle((0, 0), 1, 1, color=c) for c in (S.NAVY, S.SKY, S.GREY_LIGHT)],
              ["ContrasTED superfamily", "Foldseek only", "No superfamily"], loc="lower left",
              bbox_to_anchor=(-0.02, 1.0), ncol=3, frameon=False, fontsize=S.FS_TICK, handlelength=1.0,
              handletextpad=0.3, columnspacing=0.8, borderaxespad=0.1)


# ------------------------------------------------------------------ b


def agreement_rows() -> list[tuple]:
    g = pd.read_csv(EXP / "gene3d_tonly.tsv", sep="\t")
    agr = pd.read_csv(WSB / "agreement.tsv", sep="\t")
    agr = agr[(agr["rule"] == "primary") & (agr["stratum"] == "all") & (agr["restriction"] == "representable")
              & (agr["unit"] == "protein") & (agr["level"] == "H")]
    fs = agr[(agr["class"] == "foldseek_only") & (agr["method"] == "foldseek")].iloc[0]

    def pick(cls, state):
        r = g[(g["class"] == cls) & (g["ted_state"] == state)].iloc[0]
        return r["agreement"], r["lo"], r["hi"], int(r["n"])

    return [
        ("Agreed", *pick("agreed", "all"), S.INK, "D"),
        ("ContrasTED only", *pick("contrasted_only", "all"), S.NAVY, "o"),
        ("ContrasTED + Foldseek T", *pick("contrasted_h_foldseek_t", "all"), S.NAVY, "o"),
        ("Foldseek only", fs["agreement"], fs["lo"], fs["hi"], int(fs["n"]) if "n" in fs else -1, S.SKY, "s"),
        ("ContrasTED on TED\ntopology-only domains", *pick("contrasted_only+contrasted_h_foldseek_t", "T-only"),
         S.NAVY, "o"),
    ]


def plot_agreement(ax, rows) -> None:
    ys = np.arange(len(rows))[::-1]
    for y, (label, v, lo, hi, n, colour, marker) in zip(ys, rows, strict=True):
        ax.plot([100 * lo, 100 * hi], [y, y], color=colour, lw=1.1)
        face = "white" if "topology-only" in label else colour
        ax.plot(100 * v, y, marker, mfc=face, mec=colour, mew=1.0, ms=4.4, color=colour)
        ax.text(100 * hi + 0.25, y, f"{100 * v:.1f}", va="center", ha="left", fontsize=S.FS_TICK)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(93, 101)
    ax.set_xticks([94, 96, 98, 100])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    S.apply_style(ax, "x")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Agreement with Gene3D (%)", labelpad=2)


# ------------------------------------------------------------------ c


def plot_bands(ax) -> None:
    sub = pd.read_csv(WSB / "subclasses.tsv", sep="\t")
    bands = (("distance_0.00_0.10", "≤0.10"), ("distance_0.10_0.15", "0.10–\n0.15"),
             ("distance_0.15_0.20", "0.15–\n0.20"), ("distance_0.20_0.25", "0.20–\n0.25"))
    xs = np.arange(len(bands))
    for cls, colour, marker, dx, face in (("agreed", S.INK, "D", -0.08, S.INK), ("contrasted_only", S.NAVY, "o", 0.08,
                                                                                  S.NAVY)):
        part = sub[sub["class"] == cls].set_index("subclass")
        ys = [100 * part.loc[b, "agreement"] for b, _ in bands]
        lo = [100 * part.loc[b, "lo"] for b, _ in bands]
        hi = [100 * part.loc[b, "hi"] for b, _ in bands]
        ax.plot(xs + dx, ys, "-", color=colour, lw=1.1)
        ax.vlines(xs + dx, lo, hi, color=colour, lw=0.9)
        ax.plot(xs + dx, ys, marker, color=colour, mfc=face, ms=4.2)
    ax.set_xticks(xs)
    ax.set_xticklabels([lab for _, lab in bands])
    ax.set_xlim(-0.4, 3.4)
    ax.set_ylim(94.5, 100.3)
    ax.set_yticks([95, 97, 99])
    S.apply_style(ax, "y")
    ax.set_ylabel("Agreement (%)", labelpad=2)
    ax.set_xlabel("ContrasTED distance", labelpad=2)
    ax.legend([Line2D([], [], marker="D", color=S.INK, ms=4), Line2D([], [], marker="o", color=S.NAVY, ms=4)],
              ["Agreed", "ContrasTED only"], loc="lower left", frameon=False, fontsize=S.FS_TICK,
              handlelength=1.2, borderaxespad=0.1)


# ------------------------------------------------------------------ d


def plot_midnight(ax, pairs: pd.DataFrame, examples: pd.DataFrame) -> dict:
    ctd = pairs[pairs["class"].isin(["co_tonly", "chft_tonly"])].dropna(subset=["aa_id_shorter", "min_tm"])
    ref = pairs[pairs["class"] == "agreed"].dropna(subset=["aa_id_shorter", "min_tm"])
    hb = ax.hexbin(100 * ctd["aa_id_shorter"], ctd["min_tm"], gridsize=(34, 22), extent=(0, 60, 0.3, 1.0),
                   cmap="Blues", mincnt=1, bins="log", lw=0, zorder=1)
    hb.set_cmap(_navy_cmap())
    # Agreed reference: 50% and 80% highest-density contours.
    xx, yy = np.meshgrid(np.linspace(0, 60, 120), np.linspace(0.3, 1.0, 120))
    sub = ref.sample(min(len(ref), 6000), random_state=1)
    k = gaussian_kde(np.vstack([100 * sub["aa_id_shorter"], sub["min_tm"]]), bw_method=0.25)
    zz = k(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
    flat = np.sort(zz.ravel())[::-1]
    cum = np.cumsum(flat) / flat.sum()
    levels = sorted(flat[np.searchsorted(cum, q)] for q in (0.5, 0.8))
    ax.contour(xx, yy, zz, levels=levels, colors=S.GREY_DARK, linewidths=(0.6, 0.9), linestyles=("--", "-"),
               zorder=3)
    ax.axvline(20, color=S.MUTED, lw=0.6, ls=(0, (1, 2)), zorder=2)
    for i, r in enumerate(examples.itertuples(index=False)):
        x, y = 100 * r.aa_sw_shorter, min(r.qtm, r.ttm)
        ax.plot(x, y, "o", mfc="none", mec=S.INK, mew=1.0, ms=6, zorder=4)
    S.apply_style(ax, None)
    ax.set_xlim(0, 60)
    ax.set_ylim(0.3, 1.0)
    ax.set_xticks([0, 20, 40, 60])
    ax.set_xlabel("Sequence identity (%)", labelpad=2)
    ax.set_ylabel("TM-score, min(qTM, tTM)", labelpad=2)
    return {"lt20": float((ctd["aa_id_shorter"] < 0.2).mean()), "n": len(ctd)}


def _navy_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("navy", ["#E3E4EF", S.NAVY_LIGHT, S.NAVY])


# ------------------------------------------------------------------ e


def strip(ax, y, label, q, t, ident):
    n = len(q)
    h, gap = 1.1, 0.35
    ax.text(-1.5, y + h + gap / 2, label, ha="right", va="center", fontsize=S.FS_TICK, fontweight="bold")
    ax.text(101.5, y + h + gap / 2, ident, ha="left", va="center", fontsize=S.FS_TICK, color=S.MUTED)
    for lane_y, seq, colour in ((y + h + gap, q, Q_LANE), (y, t, R_LANE)):
        ax.add_patch(Rectangle((0, lane_y), 100, h, facecolor="#F4F4F4", edgecolor="none"))
        present = np.array([c != "-" for c in seq] + [False])
        start = None
        for i, p in enumerate(present):
            if p and start is None:
                start = i
            elif not p and start is not None:
                ax.add_patch(Rectangle((100 * start / n, lane_y), 100 * (i - start) / n, h, facecolor=colour,
                                       edgecolor="none"))
                start = None
    for i, (a, b) in enumerate(zip(q, t, strict=True)):
        if a == b and a != "-":
            x = 100 * (i + 0.5) / n
            ax.plot([x, x], [y - 0.15, y + 2 * h + gap + 0.15], color=S.INK, lw=0.35, solid_capstyle="butt")


def plot_examples(fig, x0: float, top: float, examples: pd.DataFrame, core_suffix: str = "_core",
                  numeral_colour: str = S.NAVY) -> None:
    w = 54.0
    for i, r in enumerate(examples.itertuples(index=False)):
        src = json.loads((MID / "examples" / r.png.replace(".png", "_source.json")).read_text())
        x = x0 + i * (w + 4.0)
        S.fig_text(fig, x + 1.0, top, f"{['i', 'ii', 'iii'][i]}", fontweight="bold", color=numeral_colour)
        S.fig_text(fig, x + 6.0, top, f"{short_id(r.domain)} → {r.ref}")
        S.fig_text(fig, x + 6.0, top + 4.0,
                   f"TED: topology only → {r.cath_h}",
                   color=S.MUTED, fontsize=S.FS_TICK)
        ax = S.axes_mm(fig, x + 4.0, top + 8.0, w - 8.0, 34.0)
        ax.imshow(mpimg.imread(MID / "examples" / r.png.replace(".png", core_suffix + ".png")))
        ax.axis("off")
        sa = S.axes_mm(fig, x + 7.0, top + 44.0, w - 17.0, 10.0)
        sa.set_xlim(0, 100)
        sa.set_ylim(-0.5, 7.0)
        sa.axis("off")
        aln = src["alignment"]
        S.fig_text(fig, x + w - 1.0, top + 42.0, f"d {r.d:.2f} · TM {min(r.qtm, r.ttm):.2f} · seq. identity {100 * r.aa_sw_shorter:.1f}%", ha="right",
                   fontsize=S.FS_TICK, color=S.INK)
        strip(sa, 3.6, "AA", aln["qaln"], aln["taln"], f"{100 * r.aa_tmalign_shorter:.1f}%")
        strip(sa, 0.0, "3Di", aln["q_3di_aln"], aln["t_3di_aln"], f"{100 * r.di3_id:.1f}%")


# ------------------------------------------------------------------ assemble


def build() -> None:
    S.init()
    lt = pd.read_csv(EXP / "label_transitions.tsv", sep="\t")
    pairs = pd.read_csv(MID / "pairs_annotated.tsv", sep="\t", low_memory=False)
    examples = pd.read_csv(MID / "examples/examples_assets.tsv", sep="\t").sort_values("rank")
    rows = agreement_rows()

    fig = S.new_figure(178.0)
    S.letter(fig, 0.5, 1.0, "a")
    ax_a = S.axes_mm(fig, 26.0, 9.0, 66.0, 34.0)
    plot_transitions(ax_a, lt)
    S.letter(fig, 102.0, 1.0, "b")
    ax_b = S.axes_mm(fig, 138.0, 9.0, 36.0, 34.0)
    plot_agreement(ax_b, rows)

    top2 = 58.0
    S.letter(fig, 0.5, top2 - 4.0, "c")
    ax_c = S.axes_mm(fig, 14.0, top2, 46.0, 36.0)
    plot_bands(ax_c)
    S.letter(fig, 72.0, top2 - 4.0, "d")
    ax_d = S.axes_mm(fig, 84.0, top2, 60.0, 36.0)
    stats = plot_midnight(ax_d, pairs, examples)
    ax_dk = S.axes_mm(fig, 148.0, top2 + 2.0, 30.0, 20.0)
    ax_dk.axis("off")
    ax_dk.legend([Rectangle((0, 0), 1, 1, color=S.NAVY), Line2D([], [], color=S.GREY_DARK, lw=0.9),
                  Line2D([], [], ls="none", marker="o", mfc="none", mec=S.INK, mew=1.0, ms=6)],
                 ["ContrasTED, TED\ntopology only", "Agreed, 50%\nand 80% density", "Examples (e)"],
                 loc="upper left", frameon=False, fontsize=S.FS_TICK, handlelength=1.2, labelspacing=0.8,
                 borderaxespad=0)

    top3 = 108.0
    S.letter(fig, 0.5, top3 - 1.0, "e")
    plot_examples(fig, 4.0, top3, examples)

    out = S.OUT / "ted_assignments"
    out.mkdir(exist_ok=True)
    lt.to_csv(out / "panel_a_source.tsv", sep="\t", index=False)
    pd.DataFrame([r[:5] for r in rows], columns=["class", "agreement", "lo", "hi", "n"]).to_csv(
        out / "panel_b_source.tsv", sep="\t", index=False)
    pairs[["domain", "class", "ref", "contrasted_h", "distance", "aa_id_shorter", "di3_id", "min_tm"]].to_csv(
        out / "panel_d_source.tsv.gz", sep="\t", index=False)
    print(stats)
    S.save(fig, "ted_assignments")


if __name__ == "__main__":
    build()
