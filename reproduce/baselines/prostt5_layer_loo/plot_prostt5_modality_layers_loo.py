#!/usr/bin/env python
"""Plot ProstT5 AA / 3Di / concat encoder-layer LOO curves for one NR split."""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

project_root = Path(__file__).resolve().parents[3]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from reproduce.plotting.benchmark_style import (  # noqa: E402
    C,
    COLORS,
    FIGSIZE,
    TEXT_SIZES,
    save_figure,
    setup,
    standardize_plot,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

RESULTS = project_root / "reproduce" / "baselines" / "results" / "prostt5_layer_loo"
DEFAULT_METRICS = RESULTS / "modality"
DEFAULT_OUT = project_root / "outputs/figures"

SERIES = (
    ("aa", "ProstT5-AA", C["prostt5"], 2.1, 4),
    ("3di", "ProstT5-3Di", COLORS[6], 1.8, 3),
    ("concat", "ProstT5-AA||3Di", C["contrasted"], 2.0, 5),
)


def load_h_micro(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Empty metrics file: {path}")
    layers = np.asarray([int(float(row["layer"])) for row in rows], dtype=int)
    h_micro = 100.0 * np.asarray([float(row["H_micro"]) for row in rows])
    return layers, h_micro


def plot_split(split: str, metrics_dir: Path, output_stem: Path) -> Path:
    setup()
    fig, ax = plt.subplots(
        figsize=FIGSIZE["panel_half_width_wide"],
        facecolor="white",
        layout="constrained",
    )

    max_layer = 1
    peaks: list[str] = []
    for key, label, color, lw, z in SERIES:
        path = metrics_dir / f"{key}_layer_loo_metrics.csv"
        if not path.exists():
            # allow nested S20/eval layout
            path = metrics_dir / split / "eval" / f"{key}_layer_loo_metrics.csv"
        layers, h = load_h_micro(path)
        max_layer = max(max_layer, int(layers.max()))
        ax.plot(layers, h, color=color, linewidth=lw, label=label, zorder=z)
        i = int(np.argmax(h))
        peaks.append(
            f"{label}: L{int(layers[i])}={h[i]:.1f}% "
            f"(last={h[-1]:.1f}%)"
        )

    standardize_plot(
        ax,
        xlabel="Encoder layer",
        ylabel=f"H-level LOO 1-NN accuracy (%), {split}",
        grid=True,
        grid_axis="y",
    )
    ax.set_xlim(0.5, max_layer + 0.5)
    ax.set_xticks(list(range(1, max_layer + 1, 2)) if max_layer <= 24 else [1, 10, 20, 30])
    if max_layer <= 24:
        ax.set_xticks([1, 4, 8, 12, 16, 20, 24])
    ax.set_ylim(0.0, 100.0)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.legend(
        loc="lower right",
        fontsize=TEXT_SIZES["legend"],
        frameon=False,
        handlelength=1.8,
    )

    output_stem.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, output_stem, formats=("pdf", "png"))
    plt.close(fig)
    logger.info("%s — %s", split, "; ".join(peaks))
    logger.info("Wrote %s.{pdf,png}", output_stem)
    return output_stem


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", default="S20", choices=["S20", "S40"])
    p.add_argument(
        "--metrics-dir",
        type=Path,
        default=DEFAULT_METRICS,
        help="Directory with {aa,3di,concat}_layer_loo_metrics.csv "
        "(or <split>/eval/…)",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output path stem (default: the corresponding Supplementary Figure 12 panel in outputs/figures)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    panel = {"S20": "12c", "S40": "12d"}[args.split]
    stem = args.output or (
        DEFAULT_OUT / f"supplementary_figure_{panel}_{args.split.lower()}_modality_layers"
    )
    plot_split(args.split, args.metrics_dir, stem)


if __name__ == "__main__":
    main()
