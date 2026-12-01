"""Evidence panels for the ContrasTED manuscript figures."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import matplotlib.image as mpimg  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from reproduce.figures.panels import figure_style as S  # noqa: E402
from reproduce.figures.panels import foldseek_comparison as N4  # noqa: E402
from reproduce.figures.panels import assignment_evidence as F7  # noqa: E402
from reproduce.plotting import colors as FC  # noqa: E402

P = FC.PAPER
STEM = "evidence_panels"
RENDERS = ROOT / "outputs/analysis/structure_images/renders/fig3"

INK, NAVY, SKY = FC.INK, P["contrasted"], P["foldseek"]
assert NAVY == F7.NAVY and SKY == F7.SKY, "ContrasTED navy / Foldseek sky must not change"

# ---------------------------------------------------------------------------------------------------- a
# Foldseek name (panel a title, 'Correct assignment' row) and panel b label were S.SKY_EDGE (#4f6f86).
S.SKY_EDGE = FC.SKY_DARK

# ---------------------------------------------------------------------------------------------------- b
F7.DETECT_SERIES = (  # model, label, line colour, text colour, marker, linewidth, marker size
    ("ContrasTED", "ContrasTED", NAVY, NAVY, "o", 1.8, 4.5),
    ("Foldseek (sensitive)", "Foldseek", SKY, FC.SKY_DARK, "s", 1.2, 3.4),
    ("CATHe2", "CATHe2", P["cathe2"], INK, "^", 1.2, 3.4),
    ("TM-Vec (CATH)", "TM-Vec", P["tmvec"], INK, "D", 1.2, 3.0),
)


def panel_detectability(fig, x, top, w, h):
    n_before = len(fig.axes)
    rows = F7.panel_detectability(fig, x, top, w, h)
    (ax,) = fig.axes[n_before:]
    ax.set_ylabel("Superfamily accuracy (%)", labelpad=2)
    return rows


# ---------------------------------------------------------------------------------------------------- d (waffle)


def panel_waffle(cv, x0: float, y0: float) -> list[dict]:
    """assignment_evidence.panel_b with the evidence colours of PAPER (Fig. 3d)."""
    s = pd.read_csv(F7.FUNCTIONAL_EVIDENCE / "assignment_tiers/e2_summary.tsv", sep="\t")
    s = s[(s["class"] == "co_tonly") & (s["subset"] == "globular_like") & (s["arm"] == "cross")].set_index("tier")
    n = int(s["of"].iloc[0])
    cats = (
        ("both", "Structure and profile", P["support_both"]),
        ("structure_only", "Structure only", P["support_structure"]),
        ("profile_only", "Profile only", P["support_profile"]),
        ("neither", "Neither", FC.GREY_LIGHT),
    )
    share = np.array([float(s.loc[k, "share"]) for k, *_ in cats])
    cnt = np.floor(100 * share).astype(int)
    for i in np.argsort(-(100 * share - cnt))[: 100 - cnt.sum()]:  # largest remainders
        cnt[i] += 1
    pitch, side = 3.15, 2.65
    cell = np.repeat(np.arange(len(cats)), cnt)
    for i, c in enumerate(cell):
        r, col = divmod(i, 10)
        cv.add_patch(Rectangle((x0 + col * pitch, y0 + r * pitch), side, side, facecolor=cats[c][2], edgecolor="none", zorder=2))
    lx = x0 + 10 * pitch + 3.0
    ys = y0 + 1.2 + np.arange(len(cats)) * 7.4
    for (key, name, face), yy, v in zip(cats, ys, share):
        cv.add_patch(Rectangle((lx, yy - 1.3), 2.6, 2.6, facecolor=face, edgecolor="none"))
        F7.T(cv, lx + 4.2, yy, f"{100*v:.1f}%", **F7.BOLD)
        F7.T(cv, lx + 13.4, yy, name)
    F7.T(cv, lx, y0 + 10 * pitch - 1.0, "Each square is 1% of domains")
    return [{"panel": "d", "cell": k, "share": float(v), "squares": int(c), "n": n} for (k, *_), v, c in zip(cats, share, cnt)]


# ---------------------------------------------------------------------------------------------------- e


def panel_e(fig, top: float, examples: pd.DataFrame, q_lane: str, r_lane: str) -> None:
    """assignment_evidence.panel_e reading the v13 renders."""
    w = 58.0
    for i, r in enumerate(examples.itertuples(index=False)):
        src = json.loads((N4.EX / r.png.replace(".png", "_source.json")).read_text())
        x = 4.0 + i * w
        S.fig_text(fig, x, top, ("i", "ii", "iii")[i], fontweight="bold")
        S.fig_text(fig, x + 5.0, top, F7.short_id(r.domain), fontweight="bold")
        S.fig_text(fig, x + 5.0, top + 4.0, f"CATH {r.cath_h}")
        S.fig_text(fig, x + 5.0, top + 7.6, F7.SF_NAMES[r.cath_h])
        ax = S.axes_mm(fig, x + 3.0, top + 12.0, w - 9.0, 29.0)
        ax.imshow(F7.cropped(mpimg.imread(RENDERS / r.png.replace(".png", "_core_v13.png"))))
        ax.axis("off")
        S.fig_text(fig, x + 3.0 + (w - 9.0) / 2, top + 43.0, f"d {r.d:.2f} · TM {min(r.qtm, r.ttm):.2f}", ha="center")
        sa = S.axes_mm(fig, x + 8.0, top + 48.0, w - 20.0, 10.0)
        sa.set_xlim(0, 100)
        sa.set_ylim(-0.5, 7.0)
        sa.axis("off")
        aln = src["alignment"]
        F7.strip(sa, 3.6, "AA", aln["qaln"], aln["taln"], f"{100 * r.aa_sw_shorter:.1f}%", q_lane, r_lane)
        F7.strip(sa, 0.0, "3Di", aln["q_3di_aln"], aln["t_3di_aln"], f"{100 * r.di3_id:.1f}%", q_lane, r_lane)


# ---------------------------------------------------------------------------------------------------- build


def build() -> list[str]:
    # the three examples as foldseek_comparison.prepare() last wrote them (read, not regenerated, so no existing output is rewritten)
    examples = pd.read_csv(N4.EX / "examples_assets.tsv", sep="\t").sort_values("rank").reset_index(drop=True)
    assert tuple(examples.domain) == N4.PICKS
    S.init()
    pairs = pd.read_csv(F7.MID / "pairs_annotated.tsv", sep="\t", low_memory=False)
    fig = S.new_figure(F7.HEIGHT)
    cv = fig.add_axes((0, 0, 1, 1))
    cv.set_xlim(0, S.WIDTH)
    cv.set_ylim(F7.HEIGHT, 0)
    cv.axis("off")
    cv.set_zorder(0)
    src: list[dict] = []

    S.letter(fig, 0.5, 1, "a")
    src += F7.panel_a(cv, 2.0, 9.0)
    S.letter(fig, 92.0, 1, "b")
    src += panel_detectability(fig, 106.0, 9.0, 46.0, 30.0)

    r2 = 58.0
    S.letter(fig, 0.5, r2, "c")
    src.append(F7.panel_d(fig, cv, 0.0, r2 + 10.0, pairs, examples)["stats"] | {"panel": "c"})
    S.letter(fig, 92.0, r2, "d")
    src += panel_waffle(cv, 98.0, r2 + 10.0)

    r3 = 108.0
    S.letter(fig, 0.5, r3, "e")
    q_lane, r_lane = FC.tint(FC.GOLD, 0.6), FC.tint(FC.SKY, 0.5)
    panel_e(fig, r3 + 6.5, examples, q_lane, r_lane)
    F7.panel_e_key(cv, r3 + 1.8, P["query_assigned"], P["reference"])
    src += examples.assign(panel="e", selection="post hoc").to_dict("records")

    S.MS_FIGS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(src).to_csv(S.MS_FIGS / f"{STEM}_source.tsv", sep="\t", index=False)
    return S.save(fig, STEM)


if __name__ == "__main__":
    build()
