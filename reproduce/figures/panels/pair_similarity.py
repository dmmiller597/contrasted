"""Pair similarity for the ContrasTED manuscript figures."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import polars as pl  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from reproduce.figures.panels import latent_space_margins as geometry  # noqa: E402
from reproduce.figures.panels import figure_style as S  # noqa: E402

OLD = ROOT / "outputs/analysis/reference_evidence"
ABLATION = ROOT / "outputs/cath_s20/component_ablation.tsv"
QUARTILES = S.OUT / "benchmark_summaries/quartile_accuracy.tsv"
PAIRS = ROOT / "outputs/cath_s20/embedding_quality/figure2_pairs.tsv"
PAIR_STATS = ROOT / "outputs/cath_s20/embedding_quality/figure2_statistics.json"
RULE_CURVE = ROOT / "outputs/cath_s20/homcheck_rule/curve.tsv"
A1_SUMMARY = OLD / "within_fold_homology/a1_summary.json"
H2_DIR = OLD / "benchmark_controls/foldseek_deployed_gate"
RULE_THRESHOLD = 0.25


FROZEN, CATHE2 = "#B5B5B5", "#7A7A7A"
# Relationship classes of panel c (Okabe-Ito: orange / bluish green / reddish purple, distinguishable under the common
# colour-vision deficiencies and apart from navy = ContrasTED and red = not in CATH).
CLASS_COLOURS = {"Same superfamily": S.GOLD, "Same fold": "#009E73", "Different fold": "#CC79A7"}
ABLATION_ROWS = {
    "frozen_aa": ("ProstT5, frozen", FROZEN),
    "frozen_concat": ("ProstT5, frozen", FROZEN),
    "cathe2": ("CATHe2 (softmax)", CATHE2),
    "foldseek": ("Foldseek, default", S.SKY),
    "foldseek_sens": ("Foldseek, sensitive", S.SKY),
    "ccl": ("ContrasTED, CATH only", to_rgba(S.NAVY, 0.65)),
    "ccl_ted_aa": ("ContrasTED", to_rgba(S.NAVY, 0.8)),
    "ccl_ted": ("ContrasTED", S.NAVY),
}


# ------------------------------------------------------------------ panel a


# ------------------------------------------------------------------ panel b

QUARTILE_SERIES = (
    # key, label, colour, line style, line width, marker, face
    ("ccl_ted", "ContrasTED", S.NAVY, "-", 1.6, "o", S.NAVY),
    ("ccl", "ContrasTED-CATH", S.NAVY_LIGHT, "-", 1.1, "o", "white"),
    ("foldseek", "Foldseek", S.SKY, "-", 1.1, "o", S.SKY),
    ("frozen_concat", "ProstT5", S.GREY, (0, (3, 1.5)), 1.0, "s", S.GREY),
    ("cathe2", "CATHe2", S.GREY_DARK, "-", 1.0, "D", S.GREY_DARK),
    ("hhsuite", "HH-suite3", S.GREY_LIGHT, "-", 1.0, "^", S.GREY_LIGHT),
)


# ------------------------------------------------------------------ panel c


def plot_tm(axes: list[plt.Axes], pairs: pl.DataFrame, stats: dict) -> None:
    geometry.LOCKED_THRESHOLD = RULE_THRESHOLD
    geometry.AXIS_LABEL_SIZE = S.FS
    geometry.COLORS.update(CLASS_COLOURS)
    for ax, column, encoder, title in zip(
        axes, ("cosine_baseline", "cosine_trained"), ("frozen", "trained"), ("ProstT5", "ContrasTED"),
        strict=True,
    ):
        rho = stats["correlations"][encoder]["spearman"]
        geometry.plot_response_panel(ax, pairs, column, geometry.TM_SCORE, rho)
        S.apply_style(ax, None)
        ax.set_title(title, fontsize=S.FS, pad=3, loc="left")
        ax.set_xticks([0.0, 0.5, 1.0])
        ax.set_xlabel("Cosine distance", fontsize=S.FS, labelpad=2)
    axes[0].set_ylabel("TM-score", fontsize=S.FS, labelpad=2)
    axes[1].set_ylabel(None)
    axes[1].tick_params(labelleft=False)


# ------------------------------------------------------------------ panel d


# ------------------------------------------------------------------ panel e


# ------------------------------------------------------------------ panel f

F_YMAX = 25.0
