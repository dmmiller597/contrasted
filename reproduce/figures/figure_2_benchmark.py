"""Figure 2. Classification accuracy, homology and conformal calibration."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import polars as pl  # noqa: E402
from matplotlib.colors import to_hex  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

from reproduce.plotting import colors as FC  # noqa: E402

from reproduce.figures.panels import common as C  # noqa: E402
from reproduce.figures.panels import benchmark_layout as layout  # noqa: E402

metrics, S = layout.V, layout.S
STEM = "figure_2_benchmark"
P = FC.PAPER

# ---------------------------------------------------------------- a: methods by family
METHOD_ROLE = {
    "ContrasTED": "contrasted",
    "Foldseek (sensitive)": "foldseek",
    "Foldclass": "foldclass",
    "Progres": "progres",
    "HH-suite3": "hhsuite",
    "ProstT5-AA‖3Di": "prostt5",
    "ProtT5": "prott5",
    "TM-Vec (CATH)": "tmvec",
    "ProtTucker": "prottucker",
    "CATHe2": "cathe2",
}
_bar_models = layout.bar_models


def bar_models() -> tuple[list[str], dict]:
    order, _ = _bar_models()  # bars stay in order of overall accuracy
    return order, {m: P[METHOD_ROLE[m]] for m in order}


def shared_key(fig) -> None:
    order, colour = bar_models()
    hs = [Patch(facecolor=colour[m], edgecolor="none") for m in order]
    idx = [j for i in range(5) for j in (i, i + 5)]  # columns fill top to bottom, so rows read left to right
    key = S.axes_mm(fig, 8, 0.5, 170, 9); key.axis("off")
    key.legend([hs[i] for i in idx], [order[i] for i in idx], loc="center", ncol=5, fontsize=S.FS_TICK, frameon=False,
               handlelength=1.2, handletextpad=0.4, columnspacing=1.4, labelspacing=0.35, borderaxespad=0)


layout.bar_models = bar_models

# ---------------------------------------------------------------- b: relationship classes
metrics.F.CLASS_COLOURS.clear()
metrics.F.CLASS_COLOURS.update({"Same superfamily": P["same_superfamily"], "Same fold": P["same_topology"],
                          "Different fold": P["different_topology"]})


# ---------------------------------------------------------------- c, d: series colours read from common at call time
def with_colours(fn, **cols):
    def run(*a, **kw):
        old = {k: getattr(C, k) for k in cols}
        for k, v in cols.items():
            setattr(C, k, v)
        try:
            return fn(*a, **kw)
        finally:
            for k, v in old.items():
                setattr(C, k, v)
    return run


panel_c_auc = with_colours(layout.panel_d, NAVY=P["contrasted"], SKY=P["foldseek"], GREY=FC.GREY_DARK)
panel_d_conformal = with_colours(layout.panel_e, RED=P["unclassified"], NAVY=P["contrasted"], GOLD=FC.GOLD)

ALLOWED_TEXT = {FC.INK, "#ffffff", FC.NAVY, FC.RED_DARK, FC.GOLD_DARK, FC.SKY_DARK, FC.FOREST}


def ink_all_text(fig) -> list[str]:
    """Every text element ink (or a dark series shade); report what was changed."""
    changed = []
    for t in fig.findobj(Text):
        if not t.get_text().strip():
            continue
        c = to_hex(t.get_color())
        if c not in ALLOWED_TEXT:
            changed.append(f"{t.get_text()[:30]!r}: {c} -> ink")
            t.set_color(FC.INK)
    return changed


def build() -> None:
    fig, _ = C.new_fig(layout.HEIGHT)
    res = json.loads((metrics.CF / "final.json").read_text())
    cur = pd.read_csv(metrics.CF / "final_curves.tsv", sep="\t")
    pairs = metrics.F.geometry.relabel_classes(pl.read_csv(metrics.F.PAIRS, separator="\t"))
    stats = json.loads(metrics.F.PAIR_STATS.read_text())
    shared_key(fig)
    layout.panel_a(fig); layout.panel_c(fig, pairs, stats); panel_c_auc(fig); panel_d_conformal(fig, res, cur)
    for x0, x_mm in ((14.0, 5.6), (109.0, 100.5)):
        for a in fig.axes:
            if a.get_ylabel() and abs(a.get_position().x0 * S.WIDTH - x0) < 1.0:
                a.yaxis.set_label_coords(x_mm / S.WIDTH, 0.5, transform=blended_transform_factory(fig.transFigure, a.transAxes))
    print("text recoloured:", ink_all_text(fig))
    for r in layout.SOURCE:
        r["panel"] = layout.LETTERS[r["panel"]]
    issues = C.save(fig, STEM, layout.SOURCE)
    print("audit issues:", len(issues), issues[:5])


if __name__ == "__main__":
    build()
