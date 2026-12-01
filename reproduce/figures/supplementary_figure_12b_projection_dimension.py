#!/usr/bin/env python
"""Supplementary Fig. 12b: S20 1-NN accuracy against embedding output dimension.

Reads the seed-level sweep (outputs/output_dim_sweep_s20/accuracy_vs_output_dim.tsv,
written by reproduce/pipelines/run_s20_output_dim_sweep.py) and plots the mean and
s.d. over seeds for each split in the table.
"""
from __future__ import annotations

import argparse
import logging
import shutil
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from reproduce.plotting.benchmark_style import C, COLORS, FIGSIZE, save_figure, setup, standardize_plot

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

SPLIT_STYLE = {
    "S20": {"color": C["contrasted"], "label": "S20"},
    "S40": {"color": COLORS[0], "label": "S40"},
}


@dataclass(frozen=True)
class DimStats:
    mean: float
    sd: float


def _aggregate(
    rows: list[tuple[str, int, float]],
) -> dict[str, dict[int, DimStats]]:
    grouped: dict[tuple[str, int], list[float]] = {}
    for split, dim, acc in rows:
        grouped.setdefault((split, dim), []).append(acc)
    by_split: dict[str, dict[int, DimStats]] = {}
    for (split, dim), values in grouped.items():
        mean = statistics.fmean(values)
        sd = statistics.stdev(values) if len(values) > 1 else 0.0
        by_split.setdefault(split, {})[dim] = DimStats(mean, sd)
    return by_split


def _load_accuracies(input_path: Path) -> dict[str, dict[int, DimStats]]:
    """Return mapping split -> {output_dim: mean/sd accuracy}."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Output-dimension sweep table not found: {input_path}")

    import polars as pl

    df = pl.read_csv(input_path, separator="\t")
    logger.info("Loaded %d rows from %s", len(df), input_path)
    if "status" in df.columns:
        df = df.filter(pl.col("status") == "ok")
    acc_col = "test_1nn" if "test_1nn" in df.columns else "accuracy"
    if acc_col not in df.columns:
        raise ValueError(f"{input_path} has no accuracy column")
    split_col = "split" if "split" in df.columns else None
    rows = [
        (
            str(row[split_col]) if split_col else "S20",
            int(row["output_dim"]),
            float(row[acc_col]),
        )
        for row in df.iter_rows(named=True)
    ]
    return _aggregate(rows)


def plot_accuracy_vs_output_dim(
    output_path: Path,
    *,
    by_split: dict[str, dict[int, DimStats]],
) -> None:
    """Create line plot of accuracy vs embedding output dimension."""
    setup()
    series = by_split

    fig, ax = plt.subplots(figsize=FIGSIZE["panel_single"], facecolor="white")
    all_lo: list[float] = []
    all_hi: list[float] = []

    for split, values in sorted(series.items()):
        dims = sorted(values.keys())
        ys = [100.0 * values[d].mean for d in dims]
        yerr = [100.0 * values[d].sd for d in dims]
        all_lo.extend(y - e for y, e in zip(ys, yerr, strict=True))
        all_hi.extend(y + e for y, e in zip(ys, yerr, strict=True))
        style = SPLIT_STYLE.get(
            split,
            {"color": C["contrasted"], "label": split},
        )
        ax.errorbar(
            dims,
            ys,
            yerr=yerr if any(yerr) else None,
            color=style["color"],
            linewidth=2.0,
            marker="o",
            markersize=4.5,
            capsize=2.5,
            elinewidth=1.0,
            label=style["label"],
            zorder=3,
        )

    standardize_plot(
        ax,
        xlabel="Embedding output dimension",
        ylabel="Test 1-NN H accuracy (%)",
        grid=True,
        grid_axis="y",
    )
    all_dims = sorted({d for values in series.values() for d in values})
    ax.set_xscale("log")
    ax.set_xticks(all_dims)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([str(d) for d in all_dims])
    if all_lo:
        y_min = min(all_lo)
        y_max = max(all_hi)
        pad = max(1.0, 0.08 * (y_max - y_min + 1e-6))
        ax.set_ylim(y_min - pad, y_max + pad)
    else:
        ax.set_ylim(70.0, 85.0)
    ax.legend(frameon=False, loc="lower right")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, output_path, formats=("pdf", "png"))
    logger.info("Saved plot to %s", output_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot k-NN accuracy vs output dimension from training sweep",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project_root / "outputs/figures/supplementary_figure_12b_projection_dimension",
        help="Output path (without extension)",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=project_root / "outputs/output_dim_sweep_s20/accuracy_vs_output_dim.tsv",
        help="TSV with columns output_dim,accuracy [,split]",
    )
    parser.add_argument(
        "--also-copy",
        type=Path,
        nargs="*",
        default=[],
    )
    args = parser.parse_args()

    by_split = _load_accuracies(args.input)
    plot_accuracy_vs_output_dim(args.output, by_split=by_split)
    for dest in args.also_copy:
        dest.mkdir(parents=True, exist_ok=True)
        for ext in ("png", "pdf"):
            src = args.output.with_suffix(f".{ext}")
            if src.exists():
                shutil.copy2(src, dest / f"accuracy_vs_output_dim.{ext}")
                logger.info("Copied -> %s", dest / f"accuracy_vs_output_dim.{ext}")


if __name__ == "__main__":
    main()
