#!/usr/bin/env python3
"""Latent space margins for the ContrasTED manuscript figures."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import gaussian_kde, pearsonr, spearmanr
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from reproduce.plotting.benchmark_style import COLORS as VANGOGH_COLORS, setup

# The stored pair table predates the published vocabulary, so relabel on load:
# every class is named for the deepest CATH level its two domains share, which
# is also what the colours encode.
CLASS_LABELS = {
    "Homologous": "Same superfamily",
    "Same fold": "Same fold",
    "Non-homologous": "Different fold",
}
# VanGogh palette shades closest to the CATH hierarchy colours: gold for H,
# blue for T, green for A and above (a different fold diverges at architecture
# or higher).
COLORS = {
    "Same superfamily": VANGOGH_COLORS[2],
    "Same fold": VANGOGH_COLORS[6],
    "Different fold": VANGOGH_COLORS[4],
}
# Ordered from closest to most distant relationship. Same-fold pairs share a
# CATH topology but not a superfamily, so they are the intermediate case the
# retrieval threshold has to adjudicate and are kept in both panels.
ORDER = ("Same superfamily", "Same fold", "Different fold")
EXTREMES = ("Same superfamily", "Different fold")

# Cosine distance is 1 - cosine similarity, so it runs to 2 in principle. The
# trained encoder pushes different-fold pairs past 1.0 (antipodal embeddings),
# and an axis that stopped at 0.82 clipped 7.8% of the trained pairs out of
# both the view and the KDE grid. The limit has to cover the data.
DISTANCE_LIMITS = (0.0, 1.1)
DISTANCE_TICKS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)

# CATH-val 99% centroid gate for the production S20 head.
# Marked on the artwork so the geometry and the operating point are read
# together rather than a figure apart.
LOCKED_THRESHOLD = 0.24048042
# Highest-density regions drawn in panels a and b. The outer level is the one
# that controls how much of each class's tail is shown; tails are where classes
# overlap, so it is a presentation choice and the caption states it verbatim.
OUTER_CONTOUR_MASS = 0.80
INNER_CONTOUR_MASS = 0.50
# Below this identity a sequence alignment carries little usable signal, so
# detection restricted to these pairs is detection without sequence evidence.
REMOTE_IDENTITY = 0.20

# Held-out centroid decision planes use the same assignment relationship
# colours as panels a and b.  The axes are intentionally shared across the two
# representations so their large vertical displacement is read directly.
DECISION_X_LIMITS = (0.0, 0.92)
DECISION_Y_LIMITS = (0.0, 0.68)
DECISION_X_TICKS = (0.0, 0.2, 0.4, 0.6, 0.8)
DECISION_Y_TICKS = (0.0, 0.2, 0.4, 0.6)
DECISION_ANNOTATION_POSITIONS = {
    "correct": (0.04, 0.94),
    "incorrect": (0.96, 0.08),
}

# One typographic system across the multi-panel figure.  Keeping these values
# centralized prevents individual panels from acquiring subtly different
# titles, axes, annotations or panel letters during later revisions.
# These native sizes compensate for Figure 2's 0.877-linewidth placement. At
# final manuscript scale they match the 9/8 pt axes and ticks used by Figures
# 3 and 4, whose artwork is placed at a different native-to-print scale.
COLUMN_TITLE_SIZE = 11.0
AXIS_LABEL_SIZE = 9.5
TICK_LABEL_SIZE = 8.5
LEGEND_SIZE = 8.5
ANNOTATION_SIZE = 8.0
SUMMARY_TICK_SIZE = 9.2
SUMMARY_VALUE_SIZE = 8.2
PANEL_LABEL_SIZE = 12.0


class ResponseSpec(NamedTuple):
    """A scatter-density row: what goes on y, and over what range.

    Panel b answers "does the distance track structure", panel c "does it
    merely track sequence". Both share the x axis, so they differ only in the
    response column and its scale. ``grid_limits`` covers the full data range
    so the density contours enclose honest probability mass; ``view_limits``
    then crops to where the pairs actually are.
    """

    column: str
    axis_label: str
    view_limits: tuple[float, float]
    grid_limits: tuple[float, float]


TM_SCORE = ResponseSpec("tm_score", "TM-score", (0.0, 1.0), (0.0, 1.0))
# Same-superfamily identity runs the whole range on a representative pool, so
# panel c shares panel b's scale and the two are read off against each other.
SEQUENCE_IDENTITY = ResponseSpec(
    "seq_ident_min", "Sequence identity", (0.0, 1.0), (0.0, 1.0)
)


def topology_code(cath_code: str) -> str:
    return ".".join(cath_code.split(".")[:3])


def assignment_relationship(true_sf: str, predicted_sf: str) -> str:
    """Relationship between a query's label and its assigned centroid.

    This gives the decision planes the same colour semantics as the pairwise
    panels: gold for a correct H-level assignment, blue for an incorrect
    superfamily within the same fold, and green for an incorrect fold.
    """
    if predicted_sf == true_sf:
        return "Same superfamily"
    if topology_code(predicted_sf) == topology_code(true_sf):
        return "Same fold"
    return "Different fold"


def relabel_classes(frame: pl.DataFrame) -> pl.DataFrame:
    """Map the stored homology wording onto the published class names."""
    unknown = set(frame["homology"].unique()) - set(CLASS_LABELS)
    if unknown:
        raise ValueError(f"Unexpected pair classes in source table: {sorted(unknown)}")
    return frame.with_columns(
        pl.col("homology").replace_strict(CLASS_LABELS).alias("homology")
    )


def _topology_blocks(frame: pl.DataFrame) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    topologies = np.asarray(
        [topology_code(code) for code in frame["cath1"].to_list()], dtype=object
    )
    blocks = np.unique(topologies)
    return blocks, {block: np.flatnonzero(topologies == block) for block in blocks}


def topology_block_ci(
    frame: pl.DataFrame,
    column: str,
    *,
    response: str = "tm_score",
    n_resamples: int = 2000,
    seed: int = 42,
) -> tuple[float, float]:
    """Percentile CI after resampling complete cath1 topology blocks."""
    blocks, block_indices = _topology_blocks(frame)
    x = frame[column].to_numpy()
    y = frame[response].to_numpy()
    rng = np.random.default_rng(seed)
    estimates = np.empty(n_resamples, dtype=float)
    for index in range(n_resamples):
        sampled_blocks = rng.choice(blocks, size=len(blocks), replace=True)
        sampled_indices = np.concatenate(
            [block_indices[block] for block in sampled_blocks]
        )
        estimates[index] = float(
            spearmanr(x[sampled_indices], y[sampled_indices]).statistic
        )
    low, high = np.quantile(estimates, [0.025, 0.975])
    return float(low), float(high)


def paired_delta_ci(
    frame: pl.DataFrame,
    *,
    response: str = "tm_score",
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Bootstrap the trained-minus-frozen Spearman difference.

    The two correlations are computed on the same pairs, so their marginal
    intervals overlap even when every resample favours the trained encoder.
    Scoring both columns on each resampled set of topology blocks keeps the
    comparison paired and gives an interval for the difference itself.
    """
    blocks, block_indices = _topology_blocks(frame)
    baseline = frame["cosine_baseline"].to_numpy()
    trained = frame["cosine_trained"].to_numpy()
    observed_response = frame[response].to_numpy()
    rng = np.random.default_rng(seed)
    deltas = np.empty(n_resamples, dtype=float)
    for index in range(n_resamples):
        sampled_blocks = rng.choice(blocks, size=len(blocks), replace=True)
        sampled = np.concatenate([block_indices[block] for block in sampled_blocks])
        y = observed_response[sampled]
        deltas[index] = float(
            spearmanr(trained[sampled], y).statistic
            - spearmanr(baseline[sampled], y).statistic
        )
    low, high = np.quantile(deltas, [0.025, 0.975])
    observed = float(
        spearmanr(trained, observed_response).statistic
        - spearmanr(baseline, observed_response).statistic
    )
    return {
        "delta_spearman": round(observed, 4),
        "delta_ci95": [round(float(low), 4), round(float(high), 4)],
        "fraction_resamples_favouring_trained": round(float(np.mean(deltas < 0)), 4),
    }


def calculate_statistics(frame: pl.DataFrame) -> dict[str, object]:
    displayed = frame.filter(pl.col("homology").is_in(ORDER))
    statistics: dict[str, object] = {
        "source_n_pairs": frame.height,
        "n_pairs": displayed.height,
        "n_topologies": len(
            {topology_code(code) for code in displayed["cath1"].to_list()}
        ),
        "included_groups": list(ORDER),
        "resampling_unit": "CATH topology (T) from cath1",
        "bootstrap_resamples": 2000,
        "bootstrap_seed": 42,
        "correlations": {},
        "separation": {},
    }
    correlations = statistics["correlations"]
    separation = statistics["separation"]
    assert isinstance(correlations, dict)
    assert isinstance(separation, dict)
    for label, column in (
        ("frozen", "cosine_baseline"),
        ("trained", "cosine_trained"),
    ):
        x = displayed[column].to_numpy()
        y = displayed["tm_score"].to_numpy()
        correlations[label] = {
            "spearman": round(float(spearmanr(x, y).statistic), 4),
            "spearman_ci95": [
                round(value, 4) for value in topology_block_ci(displayed, column)
            ],
            "pearson": round(float(pearsonr(x, y).statistic), 4),
        }
        means = {
            group: round(
                float(
                    displayed.filter(pl.col("homology") == group)[column].mean()
                ),
                4,
            )
            for group in ORDER
        }
        means["same_superfamily_to_different_fold_gap"] = round(
            means["Different fold"] - means["Same superfamily"], 4
        )
        medians = {
            group: round(
                float(
                    displayed.filter(pl.col("homology") == group)[column].median()
                ),
                4,
            )
            for group in ORDER
        }
        # Where same-fold pairs sit on the same-superfamily-to-different-fold
        # span, as a fraction: 0 is the same-superfamily median, 1 the
        # different-fold median.
        span = medians["Different fold"] - medians["Same superfamily"]
        means["same_fold_relative_position"] = round(
            (medians["Same fold"] - medians["Same superfamily"]) / span, 3
        )
        means["medians"] = medians
        separation[label] = means
    statistics["paired_difference"] = paired_delta_ci(displayed)
    statistics["within_class_correlations"] = within_class_correlations(displayed)
    statistics["sequence_identity"] = sequence_identity_statistics(displayed)
    statistics["detection"] = detection_statistics(displayed)
    return statistics


def _same_superfamily_labels(frame: pl.DataFrame) -> np.ndarray:
    return (frame["homology"] == ORDER[0]).to_numpy().astype(int)


def detection_statistics(displayed: pl.DataFrame) -> dict[str, object]:
    """How well the distance alone identifies same-superfamily pairs.

    Reported as an area under the ROC curve. Binary positive:negative prevalence
    does not move AUC, but the negative class here is heterogeneous: same-fold
    pairs are harder than different-fold pairs. The pooled value therefore
    remains conditioned on their equal mixture. Separate comparisons are
    retained for the supplementary figure.
    """
    remote = displayed.filter(pl.col(SEQUENCE_IDENTITY.column) < REMOTE_IDENTITY)
    curves: dict[str, object] = {"remote_identity_ceiling": REMOTE_IDENTITY}
    strata = (("all_pairs", displayed), ("below_20_percent_identity", remote))
    for label, subset in strata:
        entry: dict[str, object] = {"n_pairs": subset.height}
        for representation, column in (
            ("frozen", "cosine_baseline"),
            ("trained", "cosine_trained"),
        ):
            entry[representation] = round(
                float(
                    roc_auc_score(
                        _same_superfamily_labels(subset), -subset[column].to_numpy()
                    )
                ),
                4,
            )
        curves[label] = entry

    comparisons: dict[str, object] = {}
    for key, negative_group in (
        ("same_superfamily_vs_same_fold", "Same fold"),
        ("same_superfamily_vs_different_fold", "Different fold"),
    ):
        comparison: dict[str, object] = {}
        for stratum, source in strata:
            subset = source.filter(
                pl.col("homology").is_in(("Same superfamily", negative_group))
            )
            entry: dict[str, object] = {
                "n_pairs": subset.height,
                "negative_group": negative_group,
            }
            for representation, column in (
                ("frozen", "cosine_baseline"),
                ("trained", "cosine_trained"),
            ):
                entry[representation] = round(
                    float(
                        roc_auc_score(
                            _same_superfamily_labels(subset),
                            -subset[column].to_numpy(),
                        )
                    ),
                    4,
                )
            comparison[stratum] = entry
        comparisons[key] = comparison
    curves["comparisons"] = comparisons

    # What the locked operating point does to this sample, class by class.
    curves["at_locked_threshold"] = {
        group: round(
            float(
                (
                    displayed.filter(pl.col("homology") == group)["cosine_trained"]
                    < LOCKED_THRESHOLD
                ).mean()
            ),
            4,
        )
        for group in ORDER
    }
    return curves


def within_class_correlations(displayed: pl.DataFrame) -> dict[str, object]:
    """Correlations computed inside each pair class.

    The pooled correlation is a property of the sampling design as much as of
    the embedding: the three classes are sampled in equal numbers, and shifting
    that mix moves the pooled value substantially because much of it comes from
    the classes occupying different regions rather than from a gradient inside
    any one of them. Conditioning on class removes that contribution and leaves
    the part of the relationship that no choice of class proportions can create.
    """
    correlations: dict[str, object] = {
        "note": (
            "The pooled correlations above are conditioned on the equal-thirds "
            "class design; these per-class values are not."
        )
    }
    def rho(subset: pl.DataFrame, distance: str, response: str) -> float:
        return round(float(spearmanr(subset[distance], subset[response]).statistic), 4)

    for group in ORDER:
        subset = displayed.filter(pl.col("homology") == group)
        correlations[group] = {
            "n_pairs": subset.height,
            "tm_score": {
                "frozen": rho(subset, "cosine_baseline", "tm_score"),
                "trained": rho(subset, "cosine_trained", "tm_score"),
            },
            "sequence_identity": {
                "frozen": rho(subset, "cosine_baseline", SEQUENCE_IDENTITY.column),
                "trained": rho(subset, "cosine_trained", SEQUENCE_IDENTITY.column),
            },
        }
    return correlations


def sequence_identity_statistics(displayed: pl.DataFrame) -> dict[str, object]:
    """Panel c counterpart: the same correlations against sequence identity.

    Reported next to the TM-score correlations to show what the learned
    distance is not doing. A distance that had simply rediscovered sequence
    identity would correlate with it as strongly as it does with TM-score.
    """
    column = SEQUENCE_IDENTITY.column
    by_class = {
        group: displayed.filter(pl.col("homology") == group)[column] for group in ORDER
    }
    correlations: dict[str, object] = {}
    for label, distance in (
        ("frozen", "cosine_baseline"),
        ("trained", "cosine_trained"),
    ):
        x = displayed[distance].to_numpy()
        y = displayed[column].to_numpy()
        correlations[label] = {
            "spearman": round(float(spearmanr(x, y).statistic), 4),
            "spearman_ci95": [
                round(value, 4)
                for value in topology_block_ci(displayed, distance, response=column)
            ],
            "pearson": round(float(pearsonr(x, y).statistic), 4),
        }
    return {
        "column": column,
        "definition": (
            "Smith-Waterman local alignment (BLOSUM62, gap -11/-1); identical "
            "residues divided by the length of the shorter domain"
        ),
        "correlations": correlations,
        "paired_difference": paired_delta_ci(displayed, response=column),
        "medians": {
            group: round(float(by_class[group].median()), 4) for group in ORDER
        },
        "fraction_above_30_percent": {
            group: round(float((by_class[group] > 0.30).mean()), 4)
            for group in ORDER
        },
        "tm_correlation_within_identity_strata": _tm_correlation_by_identity(displayed),
    }


def _tm_correlation_by_identity(displayed: pl.DataFrame) -> dict[str, object]:
    """Panel b's correlation recomputed inside low-identity strata.

    The sampling pool keeps its natural spread of sequence identity rather than
    filtering to remote pairs, because filtering would cap panel c's y axis by
    construction. Conditioning here instead answers the question that filtering
    would have begged: if the distance were really doing sequence matching, the
    structural correlation would collapse once the sequence signal is gone.
    """
    column = SEQUENCE_IDENTITY.column
    strata: dict[str, object] = {}
    for ceiling in (0.15, 0.20, 0.30):
        subset = displayed.filter(pl.col(column) < ceiling)
        tm_score = subset["tm_score"]
        strata[f"below_{int(ceiling * 100)}_percent_identity"] = {
            "n_pairs": subset.height,
            "spearman_frozen": round(
                float(spearmanr(subset["cosine_baseline"], tm_score).statistic), 4
            ),
            "spearman_trained": round(
                float(spearmanr(subset["cosine_trained"], tm_score).statistic), 4
            ),
        }
    return strata


def style_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(width=0.8, length=3.5, labelsize=TICK_LABEL_SIZE)


def kde2d(
    ax: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    color: str,
    grid_limits: tuple[float, float],
) -> None:
    gx = np.linspace(*DISTANCE_LIMITS, 150)
    gy = np.linspace(*grid_limits, 150)
    xx, yy = np.meshgrid(gx, gy)
    # Scott's rule rather than a hand-set factor. The previous 0.38 was wider
    # than Scott (0.32 at n=1000), and checked against the scatter it pushed
    # each contour well past the points it was meant to enclose, overstating
    # how much the classes overlap. Narrower factors track the cloud no better
    # and start breaking it into islands.
    kde = gaussian_kde(np.vstack([x, y]), bw_method="scott")
    zz = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)

    # Highest-density-region thresholds: integrating the KDE on this regular
    # grid makes each contour enclose the stated share of estimated mass.
    density_descending = np.sort(zz.ravel())[::-1]
    cumulative_mass = np.cumsum(density_descending)
    cumulative_mass /= cumulative_mass[-1]

    def density_threshold(mass: float) -> float:
        index = min(
            int(np.searchsorted(cumulative_mass, mass)),
            density_descending.size - 1,
        )
        return float(density_descending[index])

    outer = density_threshold(OUTER_CONTOUR_MASS)
    inner = density_threshold(INNER_CONTOUR_MASS)
    ax.contourf(
        xx,
        yy,
        zz,
        levels=[outer, zz.max() + 1e-9],
        colors=[color],
        alpha=0.13,
    )
    ax.contour(
        xx,
        yy,
        zz,
        levels=[outer, inner],
        colors=[color],
        alpha=0.88,
        linewidths=[0.9, 1.5],
        linestyles=[(0, (3, 2)), "solid"],
    )


def plot_response_panel(
    ax: plt.Axes,
    frame: pl.DataFrame,
    distance_column: str,
    spec: ResponseSpec,
    expected_rho: float,
) -> None:
    """One scatter-density panel: response versus embedding distance."""
    for group in ORDER:
        subset = frame.filter(pl.col("homology") == group)
        kde2d(
            ax,
            subset[distance_column].to_numpy(),
            subset[spec.column].to_numpy(),
            COLORS[group],
            spec.grid_limits,
        )

    rho = float(
        spearmanr(frame[distance_column], frame[spec.column]).statistic
    )
    if not np.isclose(rho, expected_rho, atol=5e-4):
        raise ValueError(
            f"Spearman mismatch for {distance_column} vs {spec.column}: "
            f"{rho} != {expected_rho}"
        )

    ax.axvline(
        LOCKED_THRESHOLD, color="#6E6E6E", linewidth=0.9, linestyle=(0, (1, 2.2))
    )
    ax.set_xlim(*DISTANCE_LIMITS)
    ax.set_xticks(DISTANCE_TICKS)
    ax.set_ylim(*spec.view_limits)
    ax.set_xlabel("Cosine distance", fontsize=AXIS_LABEL_SIZE)
    ax.set_ylabel(spec.axis_label, fontsize=AXIS_LABEL_SIZE)
    style_axis(ax)


# Panels c and d compare representations rather than relationship classes, so
# they use a muted and a saturated shade of the same Van Gogh indigo. Panel e
# compares the same held-out queries before and after training and highlights
# only queries whose correctness changes.
REPRESENTATIONS = (
    ("frozen", "Frozen ProstT5", VANGOGH_COLORS[8]),
    ("trained", "ContrasTED", VANGOGH_COLORS[7]),
)
REFERENCE_INK = VANGOGH_COLORS[0]
RESCUE = COLORS["Same superfamily"]
SIZE_GROUPS = (
    (2, 5, "2\u20134"),
    (5, 20, "5\u201319"),
    (20, 100, "20\u201399"),
    (100, 10**9, r"$\geq$100"),
)


def quartiles(values: np.ndarray) -> tuple[float, float, float]:
    low, median, high = np.quantile(values, [0.25, 0.5, 0.75])
    return float(low), float(median), float(high)


def plot_geometry_change(ax: plt.Axes, geometry: pl.DataFrame) -> None:
    """Panel d: what changes, summarized on the original distance scale."""
    metrics = (
        ("radius_median", "Within-SF\nradius"),
        ("nearest_other_centroid", "Centroid\nseparation"),
    )
    x = np.arange(len(metrics), dtype=float)
    offsets = (-0.10, 0.10)
    for (key, _label, colour), offset in zip(REPRESENTATIONS, offsets, strict=True):
        medians = []
        for position, (column, _) in enumerate(metrics):
            values = geometry[f"{key}_{column}"].to_numpy()
            low, median, high = quartiles(values)
            medians.append(median)
            ax.errorbar(
                position + offset,
                median,
                yerr=[[median - low], [high - median]],
                fmt="o",
                color=colour,
                markersize=5.2,
                capsize=2.4,
                elinewidth=1.5,
                zorder=3,
            )
            ax.text(
                position + offset + (-0.018 if offset < 0 else 0.018),
                high + 0.020,
                f"{median:.3f}",
                ha="right" if offset < 0 else "left",
                va="bottom",
                fontsize=SUMMARY_VALUE_SIZE,
                fontweight="medium",
                color=colour,
                bbox={
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.86,
                    "pad": 0.45,
                },
            )
    ax.set_xticks(x, [label for _, label in metrics])
    ax.set_xlim(-0.35, 1.35)
    ax.set_ylim(0.0, 0.61)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6])
    ax.set_ylabel("Cosine distance", fontsize=AXIS_LABEL_SIZE)
    style_axis(ax)
    ax.tick_params(axis="both", labelsize=SUMMARY_TICK_SIZE)
    for label in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
        label.set_fontweight("medium")


def relative_geometry_by_size(
    geometry: pl.DataFrame, representation: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quartiles of separation / median radius in four size strata."""
    lower, median, upper = [], [], []
    for low, high, _ in SIZE_GROUPS:
        subset = geometry.filter(
            (pl.col("size") >= low)
            & (pl.col("size") < high)
            & (pl.col(f"{representation}_radius_median") > 0)
        )
        ratios = (
            subset[f"{representation}_nearest_other_centroid"].to_numpy()
            / subset[f"{representation}_radius_median"].to_numpy()
        )
        q25, q50, q75 = quartiles(ratios)
        lower.append(q25)
        median.append(q50)
        upper.append(q75)
    return np.asarray(lower), np.asarray(median), np.asarray(upper)


def plot_relative_geometry(ax: plt.Axes, geometry: pl.DataFrame) -> None:
    """Panel e: a scale-free congestion summary over class-size strata."""
    x = np.arange(len(SIZE_GROUPS), dtype=float)
    offsets = (-0.08, 0.08)
    for (key, _, colour), offset in zip(REPRESENTATIONS, offsets, strict=True):
        low, median, high = relative_geometry_by_size(geometry, key)
        ax.errorbar(
            x + offset,
            median,
            yerr=[median - low, high - median],
            fmt="o-",
            color=colour,
            linewidth=1.7,
            markersize=4.5,
            capsize=2.2,
            elinewidth=1.2,
        )
    ax.axhline(1.0, color=REFERENCE_INK, linewidth=0.9, linestyle=(0, (4, 3)))
    ax.text(
        0.03,
        1.15,
        "equal scales",
        fontsize=ANNOTATION_SIZE,
        color=REFERENCE_INK,
        ha="left",
        va="bottom",
    )
    ax.set_yscale("log")
    ax.set_ylim(0.7, 70)
    ax.set_xticks(x, [label for _, _, label in SIZE_GROUPS])
    ax.set_xlabel("Superfamily size (domains)", fontsize=AXIS_LABEL_SIZE)
    ax.set_ylabel("Separation / radius", fontsize=AXIS_LABEL_SIZE)
    style_axis(ax)
    ax.tick_params(axis="x", labelsize=TICK_LABEL_SIZE)
    ax.tick_params(axis="y", labelsize=SUMMARY_TICK_SIZE)
    for label in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
        label.set_fontweight("medium")


def _highest_density_threshold(density: np.ndarray, mass: float) -> float:
    ordered = np.sort(density.ravel())[::-1]
    cumulative = np.cumsum(ordered)
    cumulative /= cumulative[-1]
    index = min(int(np.searchsorted(cumulative, mass)), ordered.size - 1)
    return float(ordered[index])


def plot_decision_density(
    ax: plt.Axes, true_distance: np.ndarray, false_distance: np.ndarray
) -> None:
    """Neutral all-query density so assignment colours retain one meaning."""
    gx = np.linspace(*DECISION_X_LIMITS, 170)
    gy = np.linspace(*DECISION_Y_LIMITS, 140)
    xx, yy = np.meshgrid(gx, gy)
    kde = gaussian_kde(np.vstack([true_distance, false_distance]), bw_method="scott")
    density = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
    outer = _highest_density_threshold(density, OUTER_CONTOUR_MASS)
    inner = _highest_density_threshold(density, INNER_CONTOUR_MASS)
    ax.contourf(
        xx,
        yy,
        density,
        levels=[outer, density.max() + 1e-9],
        colors=["#777777"],
        alpha=0.075,
    )
    ax.contour(
        xx,
        yy,
        density,
        levels=[outer, inner],
        colors=["#707070"],
        linewidths=[0.8, 1.25],
        linestyles=[(0, (3, 2)), "solid"],
        alpha=0.62,
    )


def plot_centroid_decision_plane(
    ax: plt.Axes, margins: pl.DataFrame, representation: str
) -> None:
    """Absolute centroid distances with the exact nearest-centroid boundary."""
    true_distance = margins[f"{representation}_true_distance"].to_numpy()
    false_distance = margins[f"{representation}_false_distance"].to_numpy()
    recorded_correct = margins[f"{representation}_correct"].to_numpy()
    relationships = np.asarray(
        [
            assignment_relationship(true_sf, predicted_sf)
            for true_sf, predicted_sf in zip(
                margins["true_sf"].to_list(),
                margins[f"{representation}_predicted_sf"].to_list(),
                strict=True,
            )
        ],
        dtype=object,
    )
    inferred_correct = relationships == "Same superfamily"
    if not np.array_equal(recorded_correct, inferred_correct):
        raise ValueError(
            f"{representation} correctness disagrees with predicted superfamily"
        )

    plot_decision_density(ax, true_distance, false_distance)
    for relationship in ORDER:
        selected = relationships == relationship
        ax.scatter(
            true_distance[selected],
            false_distance[selected],
            s=8 if relationship == "Same superfamily" else 14,
            color=COLORS[relationship],
            alpha=0.20 if relationship == "Same superfamily" else 0.72,
            linewidths=0,
            zorder=2 if relationship == "Same superfamily" else 4,
        )

    diagonal_end = min(DECISION_X_LIMITS[1], DECISION_Y_LIMITS[1])
    ax.plot(
        [0, diagonal_end],
        [0, diagonal_end],
        color="#686868",
        linewidth=1.0,
        linestyle=(0, (4, 3)),
        zorder=1,
    )
    annotation_box = {
        "facecolor": "white",
        "edgecolor": "none",
        "alpha": 0.80,
        "pad": 0.7,
    }
    n_correct = int(recorded_correct.sum())
    n_incorrect = margins.height - n_correct
    ax.text(
        *DECISION_ANNOTATION_POSITIONS["correct"],
        f"{n_correct}/{margins.height} correct ({100 * recorded_correct.mean():.1f}%)",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=ANNOTATION_SIZE,
        color="#222222",
        bbox=annotation_box,
        zorder=6,
    )
    ax.text(
        *DECISION_ANNOTATION_POSITIONS["incorrect"],
        f"{n_incorrect}/{margins.height} incorrect "
        f"({100 * n_incorrect / margins.height:.1f}%)",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=ANNOTATION_SIZE,
        color="#222222",
        bbox=annotation_box,
        zorder=6,
    )
    ax.set_xlim(*DECISION_X_LIMITS)
    ax.set_ylim(*DECISION_Y_LIMITS)
    ax.set_xticks(DECISION_X_TICKS)
    ax.set_yticks(DECISION_Y_TICKS)
    ax.set_xlabel("True-centroid distance", fontsize=AXIS_LABEL_SIZE)
    style_axis(ax)


def outcome_transition_counts(margins: pl.DataFrame) -> dict[str, int]:
    """Counts in the paired frozen-to-trained correctness transition table."""
    frozen_correct = margins["frozen_correct"].to_numpy()
    trained_correct = margins["trained_correct"].to_numpy()
    return {
        "still_wrong": int((~frozen_correct & ~trained_correct).sum()),
        "rescued": int((~frozen_correct & trained_correct).sum()),
        "lost": int((frozen_correct & ~trained_correct).sum()),
        "still_correct": int((frozen_correct & trained_correct).sum()),
    }


def plot_outcome_transitions(ax: plt.Axes, margins: pl.DataFrame) -> None:
    """Panel f: paired correctness transitions without repeating panel c."""
    counts = outcome_transition_counts(margins)
    rows = (
        (
            1.0,
            "Frozen incorrect",
            counts["still_wrong"],
            "still wrong",
            counts["rescued"],
            "rescued",
            RESCUE,
        ),
        (
            0.0,
            "Frozen correct",
            counts["still_correct"],
            "still correct",
            counts["lost"],
            "lost",
            REFERENCE_INK,
        ),
    )
    stable_colour = "#D9D9D9"
    for y, _row_label, stable, stable_label, changed, changed_label, colour in rows:
        total = stable + changed
        stable_percent = 100 * stable / total
        changed_percent = 100 * changed / total
        ax.barh(
            y,
            stable_percent,
            height=0.40,
            color=stable_colour,
            edgecolor="white",
            linewidth=0.7,
        )
        ax.barh(
            y,
            changed_percent,
            left=stable_percent,
            height=0.40,
            color=colour,
            edgecolor="white",
            linewidth=0.7,
        )
        if stable_percent < 35:
            ax.annotate(
                f"{stable_label.capitalize()}\n{stable} ({stable_percent:.0f}%)",
                xy=(stable_percent / 2, y + 0.20),
                xytext=(stable_percent / 2, y + 0.37),
                ha="center",
                va="center",
                fontsize=SUMMARY_VALUE_SIZE,
                linespacing=0.90,
                color="#4F4F4F",
                arrowprops={
                    "arrowstyle": "-",
                    "color": "#777777",
                    "linewidth": 0.7,
                },
            )
        else:
            ax.text(
                stable_percent / 2,
                y,
                f"{stable_label.capitalize()}\n{stable} ({stable_percent:.0f}%)",
                ha="center",
                va="center",
                fontsize=SUMMARY_VALUE_SIZE,
                linespacing=0.95,
                color="#4F4F4F",
            )
        if changed_percent >= 12:
            ax.text(
                stable_percent + changed_percent / 2,
                y,
                f"{changed_label.capitalize()}\n{changed} ({changed_percent:.0f}%)",
                ha="center",
                va="center",
                fontsize=SUMMARY_VALUE_SIZE,
                linespacing=0.95,
                color="#3E3200",
            )
        else:
            ax.annotate(
                f"{changed_label.capitalize()} {changed} ({changed_percent:.0f}%)",
                xy=(stable_percent + changed_percent / 2, y + 0.10),
                xytext=(97.5, y + 0.39),
                ha="right",
                va="bottom",
                fontsize=SUMMARY_VALUE_SIZE,
                fontweight="medium",
                color=colour,
                arrowprops={
                    "arrowstyle": "-",
                    "color": colour,
                    "linewidth": 0.7,
                },
            )

    frozen_incorrect = counts["still_wrong"] + counts["rescued"]
    frozen_correct = counts["still_correct"] + counts["lost"]
    ax.set_yticks(
        [1.0, 0.0],
        [
            f"Frozen incorrect\nn = {frozen_incorrect}",
            f"Frozen correct\nn = {frozen_correct}",
        ],
    )
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 50, 100])
    ax.set_ylim(-0.45, 1.55)
    ax.set_xlabel("Share of queries (%)", fontsize=AXIS_LABEL_SIZE)
    style_axis(ax)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="x", labelsize=SUMMARY_TICK_SIZE)
    ax.tick_params(axis="y", length=0, labelsize=SUMMARY_VALUE_SIZE, pad=9)


def plot_detection_comparison(
    ax: plt.Axes,
    frame: pl.DataFrame,
    stats: dict[str, object],
    comparison_key: str,
    title: str,
) -> None:
    """One supplementary ROC panel with a homogeneous negative class."""
    detection = stats["detection"]
    comparison = detection["comparisons"][comparison_key]
    negative_group = comparison["all_pairs"]["negative_group"]
    full = frame.filter(
        pl.col("homology").is_in(("Same superfamily", negative_group))
    )
    remote = full.filter(pl.col(SEQUENCE_IDENTITY.column) < REMOTE_IDENTITY)
    remote_auc = comparison["below_20_percent_identity"]["trained"]
    curves = (
        (
            full,
            "cosine_baseline",
            REPRESENTATIONS[0][2],
            "solid",
            f"Frozen ({comparison['all_pairs']['frozen']:.3f})",
        ),
        (
            full,
            "cosine_trained",
            REPRESENTATIONS[1][2],
            "solid",
            f"ContrasTED ({comparison['all_pairs']['trained']:.3f})",
        ),
        (
            remote,
            "cosine_trained",
            REPRESENTATIONS[1][2],
            (0, (3, 2)),
            f"ContrasTED, <20% id ({remote_auc:.3f})",
        ),
    )
    for subset, column, colour, line_style, label in curves:
        false_positive, true_positive, _ = roc_curve(
            _same_superfamily_labels(subset), -subset[column].to_numpy()
        )
        ax.plot(
            false_positive,
            true_positive,
            color=colour,
            linestyle=line_style,
            linewidth=1.8,
            label=label,
        )
    labels = _same_superfamily_labels(full)
    accepted = (full["cosine_trained"] < LOCKED_THRESHOLD).to_numpy()
    ax.plot(
        (accepted & (labels == 0)).sum() / (labels == 0).sum(),
        (accepted & (labels == 1)).sum() / (labels == 1).sum(),
        marker="o",
        markersize=5,
        color=REFERENCE_INK,
        markeredgecolor="white",
        markeredgewidth=0.7,
        zorder=5,
    )
    ax.plot([0, 1], [0, 1], color="#C9C9C9", linewidth=0.8, linestyle=(0, (2, 3)))
    ax.set_xlim(-0.02, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("False positive rate", fontsize=9.5)
    ax.set_ylabel("True positive rate", fontsize=9.5)
    ax.legend(frameon=False, fontsize=7.2, loc="lower right", handlelength=1.6)
    style_axis(ax)


def save_detection_supplement(
    frame: pl.DataFrame, stats: dict[str, object], output_prefix: Path
) -> None:
    """Write Supplementary Figure S4: hard and easy pairwise ROC controls."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.25), constrained_layout=True)
    plot_detection_comparison(
        axes[0],
        frame,
        stats,
        "same_superfamily_vs_same_fold",
        "Same superfamily vs same fold",
    )
    plot_detection_comparison(
        axes[1],
        frame,
        stats,
        "same_superfamily_vs_different_fold",
        "Same superfamily vs different fold",
    )
    for label, axis in zip("ab", axes, strict=True):
        axis.text(
            -0.18,
            1.08,
            label,
            transform=axis.transAxes,
            fontsize=13,
            fontweight="bold",
            va="top",
        )
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_prefix.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output_prefix.with_suffix(".png"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pairs",
        type=Path,
        default=Path("outputs/cath_s20/embedding_quality/figure2_pairs.tsv"),
        help="Pair table from build_figure2_pairs.py.",
    )
    parser.add_argument(
        "--stats",
        type=Path,
        default=Path(
            "outputs/cath_s20/embedding_quality/figure2_statistics.json"
        ),
    )
    parser.add_argument(
        "--output-prefix",
        type=Path,
        default=Path("outputs/figures/latent_space_margins"),
    )
    parser.add_argument(
        "--geometry",
        type=Path,
        default=Path(
            "outputs/cath_s20/embedding_quality/superfamily_geometry.tsv"
        ),
        help="Superfamily table from analyze_superfamily_geometry.py.",
    )
    parser.add_argument(
        "--margins",
        type=Path,
        default=Path(
            "outputs/cath_s20/embedding_quality/heldout_centroid_margins.tsv"
        ),
        help="Held-out query margins from analyze_heldout_centroid_margins.py.",
    )
    parser.add_argument(
        "--supplement-roc-prefix",
        type=Path,
        default=Path(
            "outputs/cath_s20/embedding_quality/plots/figure2_pair_roc"
        ),
        help="Supplementary pairwise-ROC output prefix.",
    )
    parser.add_argument(
        "--refresh-stats",
        action="store_true",
        help="Recompute displayed-group statistics and topology-block intervals.",
    )
    args = parser.parse_args()

    # Use the same font family, TrueType PDF embedding, spine weights, and
    # export defaults as the other manuscript plotting scripts.
    setup()

    frame = relabel_classes(pl.read_csv(args.pairs, separator="\t"))
    if args.refresh_stats:
        stats = calculate_statistics(frame)
        args.stats.write_text(json.dumps(stats, indent=2) + "\n")
    else:
        stats = json.loads(args.stats.read_text())
    if frame.height != stats["source_n_pairs"]:
        raise ValueError(
            f"Source pair count {frame.height} != stats {stats['source_n_pairs']}"
        )
    frame = frame.filter(pl.col("homology").is_in(ORDER))
    if frame.height != stats["n_pairs"]:
        raise ValueError(
            f"Displayed pair count {frame.height} != stats {stats['n_pairs']}"
        )

    geometry = pl.read_csv(args.geometry, separator="\t")
    margins = pl.read_csv(args.margins, separator="\t")
    required_margin_columns = {
        "frozen_margin",
        "trained_margin",
        "frozen_correct",
        "trained_correct",
    }
    missing_margin_columns = required_margin_columns - set(margins.columns)
    if missing_margin_columns:
        raise ValueError(
            f"Margin table is missing columns: {sorted(missing_margin_columns)}"
        )

    # The three paired rows share exact column edges: structure, sequence and
    # the held-out centroid decision plane.  The compact summary row then
    # retains the original three-way comparison.  Separate grids allow the
    # two-column and three-column blocks to stay internally aligned.
    fig = plt.figure(figsize=(7.6, 7.5))
    pair_grid = fig.add_gridspec(
        2,
        2,
        left=0.095,
        right=0.985,
        top=0.915,
        bottom=0.585,
        hspace=0.30,
        wspace=0.15,
    )
    decision_grid = fig.add_gridspec(
        1,
        2,
        left=0.095,
        right=0.985,
        top=0.505,
        bottom=0.340,
        wspace=0.15,
    )
    summary_grid = fig.add_gridspec(
        1, 3, left=0.085, right=0.985, top=0.205, bottom=0.02, wspace=0.46
    )
    axes = np.empty((2, 2), dtype=object)
    for column_index in range(2):
        shared = None
        for row_index in range(2):
            axis = fig.add_subplot(pair_grid[row_index, column_index], sharex=shared)
            shared = shared or axis
            axes[row_index, column_index] = axis
    decision_axes = [
        fig.add_subplot(decision_grid[0, column_index])
        for column_index in range(2)
    ]
    summary_axes = [fig.add_subplot(summary_grid[0, index]) for index in range(3)]

    columns = ("cosine_baseline", "cosine_trained")
    titles = ("Frozen ProstT5", "ContrasTED")
    # Row index -> (response, where its correlations live in the stats file).
    response_rows = (
        (0, TM_SCORE, stats["correlations"]),
        (1, SEQUENCE_IDENTITY, stats["sequence_identity"]["correlations"]),
    )

    for col_idx, (column, title) in enumerate(zip(columns, titles, strict=True)):
        encoder = "frozen" if col_idx == 0 else "trained"
        axes[0, col_idx].set_title(
            title, fontsize=COLUMN_TITLE_SIZE, fontweight="normal", pad=8
        )
        for row_idx, spec, correlations in response_rows:
            plot_response_panel(
                axes[row_idx, col_idx],
                frame,
                column,
                spec,
                correlations[encoder]["spearman"],
            )

    for row_idx in range(2):
        axes[row_idx, 1].set_ylabel(None)
        axes[row_idx, 1].tick_params(labelleft=False)
    for col_idx in range(2):
        axes[0, col_idx].set_xlabel(None)
        axes[0, col_idx].tick_params(labelbottom=False)
    for decision_axis, representation in zip(
        decision_axes, ("frozen", "trained"), strict=True
    ):
        plot_centroid_decision_plane(decision_axis, margins, representation)
    decision_axes[0].set_ylabel("Nearest false centroid", fontsize=AXIS_LABEL_SIZE)
    decision_axes[1].set_ylabel(None)
    decision_axes[1].tick_params(labelleft=False)
    # The three left-column axes come from separate GridSpecs, so Matplotlib's
    # automatic label padding differs with tick-label width. Pin all three
    # labels to one axes-relative coordinate for an exact vertical alignment.
    for axis in (axes[0, 0], axes[1, 0], decision_axes[0]):
        axis.yaxis.set_label_coords(-0.13, 0.5)
    plot_geometry_change(summary_axes[0], geometry)
    plot_relative_geometry(summary_axes[1], geometry)
    plot_outcome_transitions(summary_axes[2], margins)
    for axis in summary_axes[:2]:
        axis.set_box_aspect(1)

    lettered = [axes[0, 0], axes[1, 0], decision_axes[0], *summary_axes]
    # Resolve box-aspect adjustments before placing panel letters in figure
    # coordinates, so c-e share an exact top edge and equal plotting widths.
    fig.canvas.draw()
    for label, axis in zip("abcdef", lettered, strict=True):
        bounds = axis.get_position()
        fig.text(
            bounds.x0,
            bounds.y1 + 0.010,
            label,
            fontsize=PANEL_LABEL_SIZE,
            fontweight="bold",
            ha="left",
            va="bottom",
        )

    pair_legend = [
        Patch(facecolor=COLORS[group], alpha=0.72, label=group) for group in ORDER
    ]
    pair_legend.extend(
        [
            Line2D(
                [0],
                [0],
                color="#707070",
                linewidth=1.25,
                linestyle="solid",
                label="50% density",
            ),
            Line2D(
                [0],
                [0],
                color="#707070",
                linewidth=1.0,
                linestyle=(0, (3, 2)),
                label="80% density",
            ),
        ]
    )
    fig.legend(
        handles=pair_legend,
        loc="upper center",
        bbox_to_anchor=(0.535, 0.995),
        ncol=5,
        frameon=False,
        fontsize=8.0,
        handlelength=1.25,
        handletextpad=0.45,
        columnspacing=1.15,
    )
    representation_legend = [
        Line2D(
            [0],
            [0],
            color=colour,
            marker="o",
            linewidth=1.4,
            markersize=5.0,
            label=label,
        )
        for _, label, colour in REPRESENTATIONS
    ]
    summary_left = summary_axes[0].get_position().x0
    summary_right = summary_axes[1].get_position().x1
    fig.legend(
        handles=representation_legend,
        loc="lower center",
        bbox_to_anchor=((summary_left + summary_right) / 2, 0.241),
        ncol=2,
        frameon=False,
        fontsize=SUMMARY_VALUE_SIZE,
        handlelength=1.1,
        handletextpad=0.35,
        columnspacing=1.25,
        borderaxespad=0.0,
    )

    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output_prefix.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(args.output_prefix.with_suffix(".png"), dpi=600, bbox_inches="tight")
    plt.close(fig)
    save_detection_supplement(frame, stats, args.supplement_roc_prefix)


if __name__ == "__main__":
    main()
