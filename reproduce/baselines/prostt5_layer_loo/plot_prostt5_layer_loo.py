#!/usr/bin/env python
"""Plot ProstT5 vs ESMC encoder-layer LOO homology (pooled S40+S20).

Supplementary figure: domain-weighted mean of S40 and S20 leave-one-out
H-level 1-NN accuracy versus encoder layer for ProstT5 and Biohub ESMC
(300M / 600M / 6B). Each series stops at that model's final layer.

Uses the shared VanGogh2 / Tufte publication style.
"""

from __future__ import annotations

import argparse
import csv
import logging
import shutil
import sys
from dataclasses import dataclass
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

DEFAULT_OUT = project_root / "benchmarks" / "prostt5_layer_loo" / "results"
ESMC_DIR = project_root / "reports" / "esmc_layer_loo"
PROST_DIR = project_root / "reports" / "prostt5_layer_loo"

# Domain counts after c123 + drop H-singletons (same protocol for all models).
N_S40 = 30_480
N_S20 = 11_057

# Rise-capture earliest layer on ProstT5 pooled H-micro (τ=0.98 → L12).
PROSTT5_EARLY_LAYER = 12
RISE_CAPTURE_TAU = 0.98


@dataclass(frozen=True)
class ModelSeries:
    name: str
    color: str
    s40_csv: Path
    s20_csv: Path
    linewidth: float = 1.8
    markersize: float = 3.0
    zorder: int = 3


MODELS: tuple[ModelSeries, ...] = (
    ModelSeries(
        name="ProstT5 (24L)",
        color=C["prostt5"],
        s40_csv=PROST_DIR / "S40_layer_loo_metrics.csv",
        s20_csv=PROST_DIR / "S20_layer_loo_metrics.csv",
        linewidth=2.1,
        markersize=3.4,
        zorder=4,
    ),
    ModelSeries(
        name="ESMC-300M (30L)",
        color=COLORS[6],
        s40_csv=ESMC_DIR / "ESMC300M_S40_layer_loo_metrics.csv",
        s20_csv=ESMC_DIR / "ESMC300M_S20_layer_loo_metrics.csv",
    ),
    ModelSeries(
        name="ESMC-600M (36L)",
        color=COLORS[4],
        s40_csv=ESMC_DIR / "ESMC600M_S40_layer_loo_metrics.csv",
        s20_csv=ESMC_DIR / "ESMC600M_S20_layer_loo_metrics.csv",
    ),
    ModelSeries(
        name="ESMC-6B (80L)",
        color=C["contrasted"],
        s40_csv=ESMC_DIR / "6B" / "S40_metrics.csv",
        s20_csv=ESMC_DIR / "6B" / "S20_metrics.csv",
        linewidth=2.0,
        markersize=2.6,
        zorder=5,
    ),
)


def load_h_micro(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return (layers, H_micro_percent) from a layer-LOO metrics CSV."""
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Empty metrics file: {path}")
    layers = np.asarray(
        [
            int(float(row["layer"])) if "layer" in row else i + 1
            for i, row in enumerate(rows)
        ],
        dtype=int,
    )
    h_micro = 100.0 * np.asarray([float(row["H_micro"]) for row in rows])
    return layers, h_micro


def pooled_h_micro(
    s40: tuple[np.ndarray, np.ndarray],
    s20: tuple[np.ndarray, np.ndarray],
    *,
    n40: int = N_S40,
    n20: int = N_S20,
) -> tuple[np.ndarray, np.ndarray]:
    """Domain-weighted mean of S40 and S20 H-micro curves (aligned by layer)."""
    layers40, h40 = s40
    layers20, h20 = s20
    n = min(len(layers40), len(layers20))
    if not np.array_equal(layers40[:n], layers20[:n]):
        raise ValueError("S40/S20 layer indices do not align")
    pooled = (n40 * h40[:n] + n20 * h20[:n]) / (n40 + n20)
    return layers40[:n], pooled


def rise_capture_earliest(
    layers: np.ndarray,
    acc: np.ndarray,
    tau: float,
) -> tuple[int, float, float]:
    """Earliest layer whose accuracy captures ≥τ of the total rise to the peak."""
    a0 = float(acc[0])
    a_star = float(acc.max())
    denom = a_star - a0
    if denom <= 0:
        i = int(np.argmax(acc))
        return int(layers[i]), float(acc[i]), 1.0
    for layer, a in zip(layers, acc, strict=True):
        capture = (float(a) - a0) / denom
        if capture >= tau:
            return int(layer), float(a), capture
    i = int(np.argmax(acc))
    return int(layers[i]), float(acc[i]), 1.0


def robust_rise_capture(
    layers: np.ndarray,
    h40: np.ndarray,
    h20: np.ndarray,
    tau: float,
) -> tuple[int, float, float, float]:
    """Earliest layer with Capture≥τ on both S40 and S20 H-micro curves."""
    for i, layer in enumerate(layers):
        c40 = (float(h40[i]) - float(h40[0])) / (float(h40.max()) - float(h40[0]))
        c20 = (float(h20[i]) - float(h20[0])) / (float(h20.max()) - float(h20[0]))
        if min(c40, c20) >= tau:
            pooled = (N_S40 * float(h40[i]) + N_S20 * float(h20[i])) / (N_S40 + N_S20)
            return int(layer), pooled, c40, c20
    i = int(np.argmax(0.5 * (h40 + h20)))
    pooled = (N_S40 * float(h40[i]) + N_S20 * float(h20[i])) / (N_S40 + N_S20)
    return int(layers[i]), pooled, 1.0, 1.0


def plot_layer_loo(
    output_stem: Path,
    models: tuple[ModelSeries, ...] = MODELS,
) -> Path:
    """Single-panel SI figure: pooled S40+S20 LOO curves across PLM scales."""
    setup()

    series: list[tuple[ModelSeries, np.ndarray, np.ndarray]] = []
    prost_raw: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    for model in models:
        for path in (model.s40_csv, model.s20_csv):
            if not path.exists():
                raise FileNotFoundError(path)
        s40 = load_h_micro(model.s40_csv)
        s20 = load_h_micro(model.s20_csv)
        layers, pooled = pooled_h_micro(s40, s20)
        series.append((model, layers, pooled))
        if model.name.startswith("ProstT5"):
            prost_raw = (layers, s40[1], s20[1])

    if prost_raw is None:
        raise RuntimeError("ProstT5 series missing")
    layers_p, h40, h20 = prost_raw
    early_L, early_acc, c40, c20 = robust_rise_capture(
        layers_p, h40, h20, RISE_CAPTURE_TAU
    )
    if early_L != PROSTT5_EARLY_LAYER:
        logger.warning(
            "Robust rise-capture τ=%.2f returned L%d (expected L%d)",
            RISE_CAPTURE_TAU,
            early_L,
            PROSTT5_EARLY_LAYER,
        )

    max_layer = max(int(layers.max()) for _, layers, _ in series)

    fig, ax = plt.subplots(
        figsize=FIGSIZE["panel_half_width_wide"],
        facecolor="white",
        layout="constrained",
    )

    for model, layers, h_micro in series:
        ax.plot(
            layers,
            h_micro,
            color=model.color,
            linewidth=model.linewidth,
            label=model.name,
            zorder=model.zorder,
        )

    ax.axvline(
        early_L,
        color=C["prostt5"],
        linestyle=":",
        linewidth=1.0,
        alpha=0.75,
        zorder=2,
    )
    ax.scatter(
        [early_L],
        [early_acc],
        s=48,
        marker="*",
        color=C["prostt5"],
        edgecolors="white",
        linewidths=0.4,
        zorder=6,
        label=f"ProstT5 rise-capture L{early_L} (τ={RISE_CAPTURE_TAU:g})",
    )

    standardize_plot(
        ax,
        xlabel="Encoder layer",
        ylabel="H-level LOO 1-NN accuracy (%)",
        grid=True,
        grid_axis="y",
    )
    ax.set_xlim(0.5, max_layer + 0.5)
    ax.set_xticks([1, 10, 20, 30, 40, 50, 60, 70, 80])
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

    bits = []
    for model, layers, h in series:
        i = int(np.argmax(h))
        bits.append(
            f"{model.name}: L{int(layers[i])}={h[i]:.1f}% "
            f"(last L{int(layers[-1])}={h[-1]:.1f}%)"
        )
    logger.info("Pooled S40+S20 winners — %s", "; ".join(bits))
    logger.info(
        "ProstT5 robust rise-capture τ=%.2f → L%d (pooled=%.1f%%, "
        "capture S40=%.3f S20=%.3f)",
        RISE_CAPTURE_TAU,
        early_L,
        early_acc,
        c40,
        c20,
    )
    logger.info("Wrote %s.{pdf,png}", output_stem)
    return output_stem


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUT / "prostt5_layer_loo",
        help="Output path stem (no extension); writes PDF and PNG",
    )
    p.add_argument(
        "--also-copy",
        type=Path,
        nargs="*",
        default=[project_root / "_contrasted-manuscript" / "figures"],
        help="Extra directories that receive copies of the PNG/PDF",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    stem = plot_layer_loo(args.output)
    for dest_dir in args.also_copy:
        dest_dir.mkdir(parents=True, exist_ok=True)
        for ext in ("png", "pdf"):
            src = stem.with_suffix(f".{ext}")
            if src.exists():
                target = dest_dir / f"prostt5_layer_loo.{ext}"
                shutil.copy2(src, target)
                logger.info("Copied %s -> %s", src.name, target)


if __name__ == "__main__":
    main()
